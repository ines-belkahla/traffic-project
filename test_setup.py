import os, time, shutil
from src.spark_session import get_spark
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor

spark = get_spark("test")

df = spark.read.csv("data/raw/Metro_Interstate_Traffic_Volume.csv", header=True, inferSchema=True)
print("Rows:", df.count())
df = df.withColumn("hour", F.hour("date_time"))

vec = VectorAssembler(inputCols=["temp", "hour", "clouds_all"], outputCol="features")
model = RandomForestRegressor(featuresCol="features", labelCol="traffic_volume", numTrees=5).fit(vec.transform(df))
print("MLlib OK")

df.limit(100).write.mode("overwrite").parquet("tmp_test/parquet")
model.write().overwrite().save("tmp_test/model")
print("Disk write OK")

os.makedirs("tmp_test/stream_in", exist_ok=True)
df.limit(100).toPandas().to_csv("tmp_test/stream_in/batch1.csv", index=False)
stream = spark.readStream.schema(df.schema).option("header", True).csv("tmp_test/stream_in")
q = (stream.groupBy("weather_main").count().writeStream
     .outputMode("complete").format("console")
     .option("checkpointLocation", "tmp_test/checkpoint").start())
time.sleep(10)
print("Streaming OK:", q.lastProgress is not None)
q.stop()

spark.stop()
shutil.rmtree("tmp_test", ignore_errors=True)
print("ALL GOOD")