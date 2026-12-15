import time
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from src.spark_session import get_spark

DATA = "data/processed/traffic_clean.parquet"
MODEL_DIR = "models/regression_best"
RESULTS = "reports/regression_results.csv"
TRAIN_END = "2017-07-01"
TEST_END = "2018-07-01"
NUM_FEATURES = ["hour", "dow", "month", "is_weekend", "is_holiday",
                "temp_c", "rain_1h", "is_snow", "clouds_all"]
LABEL = "traffic_volume"


def build_pipeline(model):
    indexer = StringIndexer(inputCol="weather_main", outputCol="weather_idx", handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=["weather_idx"], outputCols=["weather_vec"])
    assembler = VectorAssembler(inputCols=NUM_FEATURES + ["weather_vec"], outputCol="features")
    return Pipeline(stages=[indexer, encoder, assembler, model])


def feature_importances(pipeline_model, predictions, top=10):
    attrs = predictions.schema["features"].metadata["ml_attr"]["attrs"]
    names = {a["idx"]: a["name"] for group in attrs.values() for a in group}
    imp = pipeline_model.stages[-1].featureImportances.toArray()
    ranked = sorted(((names[i], round(float(v), 3)) for i, v in enumerate(imp)), key=lambda x: -x[1])
    return ranked[:top]


def main():
    spark = get_spark("traffic-regression")
    df = spark.read.parquet(DATA)

    train = df.filter(F.col("date_time") < TRAIN_END).cache()
    test = df.filter((F.col("date_time") >= TRAIN_END) & (F.col("date_time") < TEST_END)).cache()
    print(f"Train: {train.count()} rows | Test: {test.count()} rows")

    models = {
        "LinearRegression": LinearRegression(featuresCol="features", labelCol=LABEL),
        "RandomForest": RandomForestRegressor(featuresCol="features", labelCol=LABEL,
                                              numTrees=50, maxDepth=10, seed=42),
        "GBT": GBTRegressor(featuresCol="features", labelCol=LABEL,
                            maxIter=50, maxDepth=6, seed=42),
    }
    evaluators = {m: RegressionEvaluator(labelCol=LABEL, predictionCol="prediction", metricName=m)
                  for m in ["rmse", "mae", "r2"]}

    results, fitted, preds = [], {}, {}
    for name, model in models.items():
        start = time.time()
        pm = build_pipeline(model).fit(train)
        duration = round(time.time() - start, 1)
        pred = pm.transform(test).cache()
        row = {"model": name, **{m: round(e.evaluate(pred), 3) for m, e in evaluators.items()},
               "train_time_s": duration}
        print(row)
        results.append(row)
        fitted[name], preds[name] = pm, pred

    res = pd.DataFrame(results).sort_values("rmse")
    print("\n", res.to_string(index=False))
    res.to_csv(RESULTS, index=False)

    best = res.iloc[0]["model"]
    fitted[best].write().overwrite().save(MODEL_DIR)
    print(f"\nBest model: {best} -> saved to {MODEL_DIR}")

    if hasattr(fitted[best].stages[-1], "featureImportances"):
        print("\nTop features:")
        for name, value in feature_importances(fitted[best], preds[best]):
            print(f"  {name:<25} {value}")

    preds[best].select("date_time", LABEL, F.round("prediction").alias("prediction")) \
        .orderBy("date_time").show(10)

    input("\nSpark UI: http://localhost:4040  -> press Enter to stop Spark...")
    spark.stop()


if __name__ == "__main__":
    main()