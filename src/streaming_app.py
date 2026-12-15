import os
import json
import time
import shutil
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator
from src.spark_session import get_spark
from src.train_regression import DATA
from src.congestion import to_level, REG_MODEL, THRESHOLDS

IN_DIR = "data/stream_in"
OUT_DIR = "data/stream_out/predictions"
CKPT = "checkpoints"
PROGRESS = "reports/stream_progress.csv"
SURGE = 1000
IDLE_STOP_S = 20


def build_stream(spark, model, t):
    schema = spark.read.parquet(DATA).schema
    raw = (spark.readStream.schema(schema)
                .option("header", True)
                .option("maxFilesPerTrigger", 1)
                .csv(IN_DIR))
    return (model.transform(raw)
            .withColumn("prediction", F.round("prediction"))
            .withColumn("error", F.col("traffic_volume") - F.col("prediction"))
            .withColumn("actual_level", to_level("traffic_volume", t))
            .withColumn("predicted_level", to_level("prediction", t))
            .withColumn("alert", F.when(F.col("error") > SURGE, "UNEXPECTED SURGE")
                                  .when(F.col("error") < -SURGE, "UNEXPECTED DROP"))
            .select("date_time", "hour", "is_weekend", "is_holiday", "weather_main",
                    "traffic_volume", "prediction", "error",
                    "actual_level", "predicted_level", "alert"))


def monitor(main_query, queries):
    batches, last_data, started = {}, time.time(), False
    try:
        while True:
            time.sleep(5)
            for p in main_query.recentProgress:
                if p["numInputRows"] > 0 and p["batchId"] not in batches:
                    b = {"batch": p["batchId"],
                         "rows": p["numInputRows"],
                         "input_rows_per_s": round(p.get("inputRowsPerSecond") or 0, 1),
                         "processed_rows_per_s": round(p.get("processedRowsPerSecond") or 0, 1),
                         "duration_ms": p["durationMs"].get("triggerExecution")}
                    batches[p["batchId"]] = b
                    last_data, started = time.time(), True
                    print(f"[monitor] batch {b['batch']}: {b['rows']} rows | "
                          f"{b['processed_rows_per_s']} rows/s | {b['duration_ms']} ms")
            if started and time.time() - last_data > IDLE_STOP_S:
                print("\nNo new data - stopping queries.")
                break
    except KeyboardInterrupt:
        print("\nInterrupted - stopping queries.")
    for q in queries:
        q.stop()
    return list(batches.values())


def evaluate(spark):
    pred = spark.read.parquet(OUT_DIR)
    print(f"\n=== Evaluation on {pred.count()} streamed hours ===")
    for m in ["rmse", "mae", "r2"]:
        v = RegressionEvaluator(labelCol="traffic_volume", predictionCol="prediction",
                                metricName=m).evaluate(pred)
        print(f"  volume {m}: {v:.3f}")
    for m in ["accuracy", "f1"]:
        v = MulticlassClassificationEvaluator(labelCol="actual_level", predictionCol="predicted_level",
                                              metricName=m).evaluate(pred)
        print(f"  level {m}: {v:.3f}")
    pred.groupBy("alert").count().show()
    pred.filter(F.col("alert").isNotNull()).orderBy(F.desc(F.abs("error"))) \
        .select("date_time", "is_holiday", "traffic_volume", "prediction", "error", "alert").show(10)


def main():
    for p in [IN_DIR, "data/stream_out", CKPT]:
        shutil.rmtree(p, ignore_errors=True)
    os.makedirs(IN_DIR)

    spark = get_spark("traffic-streaming", shuffle_partitions=4)
    model = PipelineModel.load(REG_MODEL)
    with open(THRESHOLDS) as f:
        t = json.load(f)["thresholds"]
    scored = build_stream(spark, model, t)

    q_pred = (scored.writeStream.queryName("predictions")
              .format("parquet").option("path", OUT_DIR)
              .option("checkpointLocation", f"{CKPT}/predictions")
              .outputMode("append").trigger(processingTime="2 seconds").start())

    q_alerts = (scored.filter(F.col("alert").isNotNull())
                .select("date_time", "weather_main", "traffic_volume", "prediction", "error", "alert")
                .writeStream.queryName("alerts")
                .format("console").option("truncate", False)
                .option("checkpointLocation", f"{CKPT}/alerts")
                .outputMode("append").start())

    daily = (scored.withWatermark("date_time", "1 day")
             .groupBy(F.window("date_time", "1 day"))
             .agg(F.count("*").alias("hours"),
                  F.round(F.avg("traffic_volume")).alias("avg_actual"),
                  F.round(F.avg("prediction")).alias("avg_predicted"),
                  F.round(F.avg(F.abs("error"))).alias("mae"),
                  F.sum((F.col("actual_level") == len(t)).cast("int")).alias("high_hours")))

    q_daily = (daily.select(F.date_format("window.start", "yyyy-MM-dd").alias("day"),
                            "hours", "avg_actual", "avg_predicted", "mae", "high_hours")
               .writeStream.queryName("daily")
               .format("console")
               .option("checkpointLocation", f"{CKPT}/daily")
               .outputMode("update").start())

    print(f"Streaming started - waiting for files in {IN_DIR}")
    print("Spark UI: http://localhost:4040 (Structured Streaming tab)\n")

    progress = monitor(q_pred, [q_pred, q_alerts, q_daily])
    pd.DataFrame(progress).to_csv(PROGRESS, index=False)
    print(f"Monitoring saved to {PROGRESS}")

    evaluate(spark)
    spark.stop()


if __name__ == "__main__":
    main()