import argparse
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, regexp_replace, lower, trim, window
from pyspark.sql.types import StructType, StructField, StringType


def build_spark(app_name: str):
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:9000")
        .getOrCreate()
    )


def parse_args():
    p = argparse.ArgumentParser(description="Spark Structured Streaming from Kafka for movie reviews")
    p.add_argument("--kafka_bootstrap", default="kafka:29092", help="Kafka bootstrap servers")
    p.add_argument("--topic", default="movie-reviews", help="Kafka topic")
    p.add_argument("--model_dir", default="hdfs://namenode:9000/models/sentiment_lr", help="Spark ML model directory in HDFS")
    p.add_argument("--output", default="hdfs://namenode:9000/outputs/review_aggregates", help="HDFS output path for aggregates")
    p.add_argument("--checkpoint", default="hdfs://namenode:9000/checkpoints/reviews", help="HDFS checkpoint directory")
    return p.parse_args()


def main():
    args = parse_args()
    spark = build_spark("spark-stream-movie-reviews")

    # Read from Kafka
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", args.kafka_bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", "earliest")
        .load()
    )

    # Kafka payload is JSON: {"review": "..."}
    schema = StructType([StructField("review", StringType(), True)])
    values = raw.selectExpr("CAST(value AS STRING) as json")
    parsed = values.select(from_json(col("json"), schema).alias("data")).select("data.*")

    # Clean text
    cleaned = (
        parsed.na.drop()
              .withColumn("review", regexp_replace(col("review"), "<.*?>", ""))
              .withColumn("review", regexp_replace(col("review"), "[^A-Za-z\\s]", " "))
              .withColumn("review", lower(trim(col("review"))))
    )

    # Load model pipeline and score
    from pyspark.ml.pipeline import PipelineModel
    model = PipelineModel.load(args.model_dir)
    scored = model.transform(cleaned)

    # Prediction 1.0 -> positive, 0.0 -> negative
    from pyspark.sql.functions import when
    labeled = scored.withColumn("pred_label", when(col("prediction") == 1.0, "positive").otherwise("negative"))

    # Aggregate counts over tumbling window
    agg = (
        labeled.withWatermark("timestamp", "10 minutes") if "timestamp" in labeled.columns else labeled
    )
    # Add a fake timestamp if none exists (Kafka source has timestamp column if selected). Re-read with it.
    if "timestamp" not in raw.columns:
        from pyspark.sql.functions import current_timestamp
        labeled = labeled.withColumn("timestamp", current_timestamp())

    counts = (
        labeled.groupBy(window(col("timestamp"), "5 minutes"), col("pred_label"))
               .count()
    )

    query = (
        counts.writeStream
              .outputMode("update")
              .format("parquet")
              .option("path", args.output)
              .option("checkpointLocation", args.checkpoint)
              .start()
    )

    console = (
        labeled.select("pred_label")
               .groupBy("pred_label").count()
               .writeStream.outputMode("complete").format("console").start()
    )

    query.awaitTermination()
    console.awaitTermination()


if __name__ == "__main__":
    main()
