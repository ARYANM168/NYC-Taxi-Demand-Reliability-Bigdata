"""Normalize TLC files and create Spark model tables."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F


def make_spark() -> SparkSession:
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("NYCTaxiPreprocess")
        .master("local[*]")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def read_files(spark: SparkSession, input_dir: Path) -> list[DataFrame]:
    frames: list[DataFrame] = []

    for path in sorted(input_dir.rglob("*.parquet")):
        frames.append(spark.read.parquet(str(path)))

    for path in sorted(input_dir.rglob("*.csv")):
        frames.append(
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(str(path))
        )

    if not frames:
        raise FileNotFoundError(f"No .csv or .parquet files found under {input_dir}")

    return frames


def normalize(frame: DataFrame) -> DataFrame:
    columns = set(frame.columns)

    pickup_column = "tpep_pickup_datetime" if "tpep_pickup_datetime" in columns else "pickup_datetime"
    dropoff_column = "tpep_dropoff_datetime" if "tpep_dropoff_datetime" in columns else "dropoff_datetime"
    distance_column = "trip_distance" if "trip_distance" in columns else "trip_miles"

    if pickup_column not in columns or dropoff_column not in columns:
        raise ValueError(f"Could not identify pickup/dropoff columns. Found: {sorted(columns)}")
    if "PULocationID" not in columns or "DOLocationID" not in columns:
        raise ValueError("TLC input must contain PULocationID and DOLocationID")

    def optional_numeric(name: str, default: float = 0.0):
        return F.col(name).cast("double") if name in columns else F.lit(default).cast("double")

    if distance_column not in columns:
        distance_expr = F.lit(0.0).cast("double")
    else:
        distance_expr = F.col(distance_column).cast("double")

    if "fare_amount" in columns:
        fare_expr = F.col("fare_amount").cast("double")
    elif "base_passenger_fare" in columns:
        fare_expr = F.col("base_passenger_fare").cast("double")
    else:
        fare_expr = F.lit(0.0).cast("double")

    return (
        frame.select(
            F.to_timestamp(F.col(pickup_column)).alias("pickup_ts"),
            F.to_timestamp(F.col(dropoff_column)).alias("dropoff_ts"),
            F.col("PULocationID").cast("int").alias("pickup_zone"),
            F.col("DOLocationID").cast("int").alias("dropoff_zone"),
            optional_numeric("passenger_count", 1.0).alias("passenger_count"),
            distance_expr.alias("trip_distance"),
            fare_expr.alias("fare_amount"),
        )
        .withColumn(
            "trip_duration_min",
            (F.col("dropoff_ts").cast("long") - F.col("pickup_ts").cast("long")) / F.lit(60.0),
        )
        .filter(
            (F.col("pickup_ts").isNotNull())
            & (F.col("dropoff_ts").isNotNull())
            & (F.col("pickup_zone").isNotNull())
            & (F.col("dropoff_zone").isNotNull())
            & (F.col("trip_duration_min").between(1, 180))
            & (F.col("trip_distance").between(0.1, 100))
            & (F.col("fare_amount").between(0, 500))
        )
    )


def add_features(frame: DataFrame) -> DataFrame:
    # Spark dayofweek returns 1 for Sunday and 7 for Saturday.
    return (
        frame.withColumn("pickup_hour", F.date_trunc("hour", F.col("pickup_ts")))
        .withColumn("hour_of_day", F.hour("pickup_ts").cast("int"))
        .withColumn("day_of_week", F.dayofweek("pickup_ts").cast("int"))
        .withColumn("month", F.month("pickup_ts").cast("int"))
        .withColumn("is_weekend", F.when(F.dayofweek("pickup_ts").isin([1, 7]), 1).otherwise(0).cast("int"))
        .withColumn("is_long_trip", F.when(F.col("trip_duration_min") >= 30, 1).otherwise(0).cast("int"))
    )


def write_tables(frame: DataFrame, output_dir: Path) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    trip_features = frame.select(
        "pickup_zone",
        "dropoff_zone",
        "hour_of_day",
        "day_of_week",
        "month",
        "is_weekend",
        "passenger_count",
        "trip_distance",
        "fare_amount",
        "trip_duration_min",
        "is_long_trip",
    )

    # Aggregate over repeated calendar patterns instead of asking a model to
    # predict the random count in one individual historical hour. This creates
    # the API target: expected average hourly demand for a zone/time pattern.
    demand_features = (
        frame.groupBy("pickup_zone", "hour_of_day", "day_of_week", "month", "is_weekend")
        .agg(
            F.count(F.lit(1)).cast("double").alias("trip_count"),
            F.countDistinct("pickup_hour").cast("double").alias("observed_hours"),
        )
        .withColumn("demand_count", F.col("trip_count") / F.col("observed_hours"))
        .drop("trip_count", "observed_hours")
        .orderBy("pickup_zone", "hour_of_day", "day_of_week")
    )

    trip_features.write.mode("overwrite").parquet(str(output_dir / "trip_features"))
    demand_features.write.mode("overwrite").parquet(str(output_dir / "demand_features"))

    # Small CSV summaries make the dashboard fast and independent of Spark.
    demand_features.groupBy("hour_of_day").agg(F.avg("demand_count").alias("average_demand")).orderBy("hour_of_day").toPandas().to_csv(
        output_dir / "hourly_demand_summary.csv", index=False
    )
    demand_features.groupBy("pickup_zone").agg(F.avg("demand_count").alias("average_demand")).orderBy(F.desc("average_demand")).toPandas().to_csv(
        output_dir / "zone_demand_summary.csv", index=False
    )

    return {
        "trip_feature_rows": trip_features.count(),
        "demand_feature_rows": demand_features.count(),
        "demand_zone_count": demand_features.select("pickup_zone").distinct().count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    spark = make_spark()
    try:
        frames = read_files(spark, input_dir)
        normalized = [normalize(frame) for frame in frames]
        combined = normalized[0]
        for frame in normalized[1:]:
            combined = combined.unionByName(frame)
        features = add_features(combined).cache()
        source_count = combined.count()
        clean_count = features.count()
        counts = write_tables(features, output_dir)
        metadata = {
            "source_rows_before_cleaning": source_count,
            "clean_rows_after_cleaning": clean_count,
            "source_files": len(list(input_dir.rglob("*.parquet"))) + len(list(input_dir.rglob("*.csv"))),
            **counts,
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(json.dumps(metadata, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

