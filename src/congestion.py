import json
import time
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from src.spark_session import get_spark
from src.train_regression import build_pipeline, DATA, TRAIN_END, TEST_END

REG_MODEL = "models/regression_best"
CLF_MODEL = "models/congestion_best"
THRESHOLDS = "models/congestion_thresholds.json"
RESULTS = "reports/congestion_results.csv"
LEVELS = ["Low", "Moderate", "High"]


def to_level(col, t):
    expr = F.lit(len(t))
    for i in reversed(range(len(t))):
        expr = F.when(F.col(col) < t[i], i).otherwise(expr)
    return expr.cast("double")


def evaluate(pred, prediction_col):
    out = {}
    for m in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]:
        ev = MulticlassClassificationEvaluator(labelCol="level", predictionCol=prediction_col, metricName=m)
        out[m] = round(ev.evaluate(pred), 3)
    return out


def confusion(pred, prediction_col):
    cm = (pred.groupBy("level").pivot(prediction_col, [float(i) for i in range(len(LEVELS))]).count()
              .fillna(0).orderBy("level").toPandas())
    cm["level"] = cm["level"].map(lambda i: LEVELS[int(i)])
    cm.columns = ["actual \\ predicted"] + LEVELS
    return cm.to_string(index=False)


def main():
    spark = get_spark("traffic-congestion")
    df = spark.read.parquet(DATA)
    train = df.filter(F.col("date_time") < TRAIN_END)
    test = df.filter((F.col("date_time") >= TRAIN_END) & (F.col("date_time") < TEST_END))

    t = train.approxQuantile("traffic_volume", [1/3, 2/3], 0.0)
    print("Thresholds (vehicles/hour):", dict(zip(["Low/Moderate", "Moderate/High"], t)))
    with open(THRESHOLDS, "w") as f:
        json.dump({"thresholds": t, "levels": LEVELS}, f)

    train = train.withColumn("level", to_level("traffic_volume", t)).cache()
    test = test.withColumn("level", to_level("traffic_volume", t)).cache()
    print("\nTest distribution:")
    test.groupBy("level").count().orderBy("level").show()

    results, fitted, preds = [], {}, {}

    classifiers = {
        "LogisticRegression": LogisticRegression(featuresCol="features", labelCol="level", maxIter=100),
        "RandomForestClassifier": RandomForestClassifier(featuresCol="features", labelCol="level",
                                                         numTrees=50, maxDepth=10, seed=42),
    }
    for name, clf in classifiers.items():
        start = time.time()
        pm = build_pipeline(clf).fit(train)
        duration = round(time.time() - start, 1)
        pred = pm.transform(test).cache()
        row = {"approach": "A. classification", "model": name, **evaluate(pred, "prediction"),
               "train_time_s": duration}
        print(row)
        results.append(row)
        fitted[name], preds[name] = pm, pred

    reg = PipelineModel.load(REG_MODEL)
    reg_pred = reg.transform(test).withColumn("pred_level", to_level("prediction", t)).cache()
    row = {"approach": "B. regression + thresholds", "model": "GBT (step 3)",
           **evaluate(reg_pred, "pred_level"), "train_time_s": None}
    print(row)
    results.append(row)

    res = pd.DataFrame(results).sort_values("f1", ascending=False)
    print("\n", res.to_string(index=False))
    res.to_csv(RESULTS, index=False)

    best_clf = max(classifiers, key=lambda n: next(r["f1"] for r in results if r["model"] == n))
    fitted[best_clf].write().overwrite().save(CLF_MODEL)
    print(f"\nBest classifier: {best_clf} -> saved to {CLF_MODEL}")

    print(f"\nConfusion matrix - {best_clf}:")
    print(confusion(preds[best_clf], "prediction"))
    print("\nConfusion matrix - GBT + thresholds:")
    print(confusion(reg_pred, "pred_level"))

    print("\nShare of 'High' hours by hour of day (test, weekdays):")
    (test.filter("is_weekend = 0").groupBy("hour")
         .agg(F.round(F.avg((F.col("level") == 2).cast("int")) * 100, 1).alias("high_%"))
         .orderBy("hour").show(24))

    spark.stop()


if __name__ == "__main__":
    main()