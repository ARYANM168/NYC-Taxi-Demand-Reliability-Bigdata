"""Train Spark MLlib models and log the experiment to MLflow."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import SparkSession, functions as F


def make_spark() -> SparkSession:
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("NYCTaxiTrainModels")
        .master("local[*]")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def categorical_pipeline(categorical: list[str], numeric: list[str], estimator):
    indexed = [f"{name}_idx" for name in categorical]
    encoded = [f"{name}_ohe" for name in categorical]
    indexers = [StringIndexer(inputCol=name, outputCol=idx, handleInvalid="keep") for name, idx in zip(categorical, indexed)]
    encoder = OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep")
    assembler = VectorAssembler(inputCols=encoded + numeric, outputCol="features", handleInvalid="keep")
    return Pipeline(stages=indexers + [encoder, assembler, estimator])


def train_demand(spark: SparkSession, processed: Path, model_dir: Path, metrics_dir: Path) -> dict:
    data = spark.read.parquet(str(processed / "demand_features"))
    categorical = ["pickup_zone", "hour_of_day", "day_of_week", "month", "is_weekend"]
    for column in categorical:
        data = data.withColumn(column, F.col(column).cast("string"))
    train, test = data.randomSplit([0.8, 0.2], seed=42)
    estimator = RandomForestRegressor(labelCol="demand_count", predictionCol="prediction", numTrees=40, maxDepth=12, seed=42)
    pipeline = categorical_pipeline(categorical, [], estimator)
    fitted = pipeline.fit(train)
    predictions = fitted.transform(test)
    rmse = RegressionEvaluator(labelCol="demand_count", predictionCol="prediction", metricName="rmse").evaluate(predictions)
    mae = RegressionEvaluator(labelCol="demand_count", predictionCol="prediction", metricName="mae").evaluate(predictions)
    r2 = RegressionEvaluator(labelCol="demand_count", predictionCol="prediction", metricName="r2").evaluate(predictions)
    model_path = model_dir / "demand_model"
    fitted.write().overwrite().save(str(model_path))
    result = {"model": "demand_regression", "rmse": float(rmse), "mae": float(mae), "r2": float(r2), "train_rows": train.count(), "test_rows": test.count()}
    (metrics_dir / "demand_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train_duration_risk(spark: SparkSession, processed: Path, model_dir: Path, metrics_dir: Path) -> dict:
    data = spark.read.parquet(str(processed / "trip_features"))
    numeric_defaults = {
    "passenger_count": 1.0,
    "trip_distance": 0.0,
    "fare_amount": 0.0,
    }

    for name, default in numeric_defaults.items():
        data = data.withColumn(
            name,
            F.coalesce(
                F.nanvl(F.col(name).cast("double"), F.lit(default)),
                F.lit(default),
            ),
        )
    categorical = ["pickup_zone", "dropoff_zone", "hour_of_day", "day_of_week", "month", "is_weekend"]
    numeric = ["passenger_count", "trip_distance", "fare_amount"]
    for column in categorical:
        data = data.withColumn(column, F.col(column).cast("string"))
    data = data.withColumn("label", F.col("is_long_trip").cast("double"))
    train, test = data.randomSplit([0.8, 0.2], seed=42)
    estimator = RandomForestClassifier(labelCol="label", predictionCol="prediction", probabilityCol="probability", numTrees=40, maxDepth=12, seed=42)
    pipeline = categorical_pipeline(categorical, numeric, estimator)
    fitted = pipeline.fit(train)
    predictions = fitted.transform(test)
    accuracy = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy").evaluate(predictions)
    auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(predictions)
    model_path = model_dir / "duration_risk_model"
    fitted.write().overwrite().save(str(model_path))
    result = {"model": "duration_risk_classification", "accuracy": float(accuracy), "auc": float(auc), "train_rows": train.count(), "test_rows": test.count()}
    (metrics_dir / "duration_risk_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--models", default="artifacts/models")
    parser.add_argument("--metrics", default="artifacts/metrics")
    args = parser.parse_args()

    processed = Path(args.processed)
    model_dir = Path(args.models)
    metrics_dir = Path(args.metrics)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("NYC-Taxi-End-to-End-Demo")

    spark = make_spark()
    try:
        with mlflow.start_run(run_name="spark-mllib-two-model-pipeline") as run:
            demand_metrics = train_demand(spark, processed, model_dir, metrics_dir)
            duration_metrics = train_duration_risk(spark, processed, model_dir, metrics_dir)
            mlflow.log_params({"engine": "Apache Spark MLlib", "classifier": "RandomForestClassifier", "regressor": "RandomForestRegressor", "seed": 42})
            mlflow.log_metrics({
                "demand_rmse": demand_metrics["rmse"],
                "demand_mae": demand_metrics["mae"],
                "demand_r2": demand_metrics["r2"],
                "duration_accuracy": duration_metrics["accuracy"],
                "duration_auc": duration_metrics["auc"],
            })
            mlflow.log_artifacts(str(metrics_dir), artifact_path="metrics")
            manifest = {"run_id": run.info.run_id, "experiment": "NYC-Taxi-End-to-End-Demo", "demand": demand_metrics, "duration_risk": duration_metrics}
            (metrics_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(json.dumps(manifest, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

