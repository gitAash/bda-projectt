import sys
import argparse
from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_replace, col, lower, trim
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression


def build_spark(app_name: str):
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:9000")
        .getOrCreate()
    )


def parse_args():
    p = argparse.ArgumentParser(description="Train Spark ML sentiment model on IMDB dataset from HDFS")
    p.add_argument("--input", default="hdfs://namenode:9000/data/imdb/IMDB_Dataset.csv", help="Input CSV in HDFS")
    p.add_argument("--model_dir", default="hdfs://namenode:9000/models/sentiment_lr", help="Output model directory in HDFS")
    return p.parse_args()


def main():
    args = parse_args()
    spark = build_spark("spark-train-movie-sentiment")

    # Read CSV (IMDB Dataset has columns: review,sentiment)
    df = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("escape", '"')
        .csv(args.input)
        .select("review", "sentiment")
        .na.drop()
    )

    # Basic HTML tag removal and cleanup
    cleaned = (
        df.withColumn("review", regexp_replace(col("review"), "<.*?>", ""))
          .withColumn("review", regexp_replace(col("review"), "[^A-Za-z\s]", " "))
          .withColumn("review", lower(trim(col("review"))))
    )

    # Pipeline: tokenize -> stopwords -> TF -> IDF -> LR
    tokenizer = RegexTokenizer(inputCol="review", outputCol="tokens", pattern="\\s+", minTokenLength=2)
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")
    hashing_tf = HashingTF(inputCol="filtered", outputCol="rawFeatures", numFeatures=5000)
    idf = IDF(inputCol="rawFeatures", outputCol="features")
    lr = LogisticRegression(featuresCol="features", labelCol="label")

    # Map label to numeric
    from pyspark.sql.functions import when
    labeled = cleaned.withColumn("label", when(col("sentiment") == "positive", 1.0).otherwise(0.0))

    pipeline = Pipeline(stages=[tokenizer, remover, hashing_tf, idf, lr])
    model = pipeline.fit(labeled)

    # Save model to HDFS
    model.write().overwrite().save(args.model_dir)

    print(f"Saved model to {args.model_dir}")
    spark.stop()


if __name__ == "__main__":
    main()
