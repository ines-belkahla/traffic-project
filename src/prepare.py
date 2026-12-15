from pyspark.sql import functions as F
from src.spark_session import get_spark

RAW = "data/raw/Metro_Interstate_Traffic_Volume.csv"
OUT = "data/processed/traffic_clean.parquet"


def log(step, df):
    print(f"{step:<35} {df.count():>6} rows")


def main():
    spark = get_spark("traffic-prepare")
    df = spark.read.csv(RAW, header=True, inferSchema=True)
    log("Raw", df)

    df = df.dropDuplicates(["date_time"])
    log("After removing duplicate hours", df)

    df = df.filter((F.col("temp") > 0) & (F.col("rain_1h") < 100) & (F.col("traffic_volume") > 0))
    log("After removing outliers", df)

    holiday_dates = (df.filter(F.col("holiday") != "None")
                       .select(F.to_date("date_time").alias("date"))
                       .distinct()
                       .withColumn("is_holiday", F.lit(1)))

    df = (df.withColumn("date", F.to_date("date_time"))
            .join(F.broadcast(holiday_dates), "date", "left")
            .fillna(0, ["is_holiday"]))

    df = (df.withColumn("weather_main",
                        F.when(F.col("weather_main").isin("Squall", "Smoke"), "Other")
                         .otherwise(F.col("weather_main")))
            .withColumn("temp_c", F.round(F.col("temp") - 273.15, 2))
            .withColumn("is_snow", (F.col("snow_1h") > 0).cast("int"))
            .withColumn("hour", F.hour("date_time"))
            .withColumn("dow", F.dayofweek("date_time"))
            .withColumn("month", F.month("date_time"))
            .withColumn("year", F.year("date_time"))
            .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int")))

    df = df.select("date_time", "hour", "dow", "month", "year", "is_weekend", "is_holiday",
                   "temp_c", "rain_1h", "is_snow", "clouds_all", "weather_main", "traffic_volume")

    df = df.orderBy("date_time")
    df.coalesce(1).write.mode("overwrite").parquet(OUT)
    log("Saved", df)

    df.show(5)
    df.groupBy("is_holiday").count().show()
    df.groupBy("weather_main").count().orderBy(F.desc("count")).show()

    spark.stop()


if __name__ == "__main__":
    main()