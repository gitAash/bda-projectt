# Movie Review System - Hadoop/Spark Runbook

## Stack (via Docker Compose)
- HDFS (NameNode, DataNode)
- Spark (Master, Worker)
- Kafka + ZooKeeper

## Start the stack
```
docker compose up -d
```

HDFS UI: http://localhost:9870
Spark UI: http://localhost:8080
Kafka: localhost:9092 (external), kafka:29092 (in-cluster)

## Prepare HDFS paths and ingest data
```
# Shell into NameNode
docker exec -it namenode bash -lc '
  hdfs dfs -mkdir -p /data/imdb && \
  hdfs dfs -mkdir -p /models/sentiment_lr && \
  hdfs dfs -mkdir -p /outputs/review_aggregates && \
  hdfs dfs -mkdir -p /checkpoints/reviews
'

# Put IMDB dataset (from host) into HDFS
# Uses a temporary copy into the container
docker cp "IMDB Dataset.csv" namenode:/tmp/IMDB_Dataset.csv
docker exec -it namenode bash -lc 'hdfs dfs -put -f /tmp/IMDB_Dataset.csv /data/imdb/'
```

## Train Spark ML model
```
# Submit from Spark master container
docker cp spark_train.py spark-master:/tmp/spark_train.py

docker exec -it spark-master bash -lc '
  /opt/bitnami/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    /tmp/spark_train.py \
    --input hdfs://namenode:9000/data/imdb/IMDB_Dataset.csv \
    --model_dir hdfs://namenode:9000/models/sentiment_lr
'
```

## Stream from Kafka with Spark
```
# Ensure your existing producer publishes to localhost:9092
python producer.py

# Submit streaming job
docker cp spark_stream.py spark-master:/tmp/spark_stream.py

docker exec -it spark-master bash -lc '
  /opt/bitnami/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --conf spark.sql.shuffle.partitions=2 \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1 \
    /tmp/spark_stream.py \
    --kafka_bootstrap kafka:29092 \
    --topic movie-reviews \
    --model_dir hdfs://namenode:9000/models/sentiment_lr \
    --output hdfs://namenode:9000/outputs/review_aggregates \
    --checkpoint hdfs://namenode:9000/checkpoints/reviews
'
```

## Notes
- If you prefer to keep your current consumer, leave it running; Spark streaming can run in parallel and write aggregates to HDFS.
- For Windows, use Docker Desktop. No winutils or WSL required with this setup.
- Python dependencies for local tools are in `requirements-hadoop.txt`.
