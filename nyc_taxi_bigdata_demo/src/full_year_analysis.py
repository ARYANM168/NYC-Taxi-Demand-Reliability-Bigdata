"""Create full-year summaries for the presentation from processed TLC trips."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def make_spark() -> SparkSession:
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("NYCTaxiFullYearPresentationAnalysis")
        .master("local[*]")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def write_small(frame, path: Path) -> None:
    frame.toPandas().to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lookup", default="")
    args = parser.parse_args()

    processed = Path(args.processed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    spark = make_spark()
    try:
        trips = spark.read.parquet(str(processed / "trip_features")).select(
            "pickup_zone",
            "hour_of_day",
            "trip_distance",
            "trip_duration_min",
            "is_long_trip",
        )

        source_rows = trips.count()

        hourly = (
            trips.groupBy("hour_of_day")
            .agg(
                F.count(F.lit(1)).alias("trip_count"),
                F.expr("percentile_approx(trip_duration_min, 0.5, 1000)").alias("median_duration_min"),
            )
            .orderBy("hour_of_day")
        )
        write_small(hourly, output / "hourly_full_year.csv")

        risk = (
            trips.withColumn(
                "distance_bin",
                F.when(F.col("trip_distance") < 1, "0-1")
                .when(F.col("trip_distance") < 3, "1-3")
                .when(F.col("trip_distance") < 5, "3-5")
                .when(F.col("trip_distance") < 10, "5-10")
                .when(F.col("trip_distance") < 20, "10-20")
                .otherwise("20+"),
            )
            .withColumn(
                "rush_period",
                F.when(F.col("hour_of_day").isin([7, 8, 9, 16, 17, 18, 19]), "Rush")
                .otherwise("Non-rush"),
            )
            .groupBy("distance_bin", "rush_period")
            .agg(
                F.count(F.lit(1)).alias("trip_count"),
                F.avg("is_long_trip").alias("long_trip_rate"),
            )
        )
        write_small(risk, output / "risk_full_year.csv")

        zones = (
            trips.groupBy("pickup_zone")
            .agg(
                F.count(F.lit(1)).alias("trip_count"),
                F.expr("percentile_approx(trip_duration_min, 0.5, 1000)").alias("median_duration_min"),
            )
        )

        lookup_path = Path(args.lookup) if args.lookup else None
        if lookup_path and lookup_path.exists():
            lookup = (
                spark.read.option("header", True)
                .option("inferSchema", True)
                .csv(str(lookup_path))
                .select(
                    F.col("LocationID").cast("int").alias("pickup_zone"),
                    F.col("Zone").alias("zone_name"),
                )
            )
            zones = zones.join(F.broadcast(lookup), on="pickup_zone", how="left")
        else:
            zones = zones.withColumn("zone_name", F.col("pickup_zone").cast("string"))

        top_zones = zones.orderBy(F.desc("trip_count")).limit(10)
        write_small(top_zones, output / "zone_full_year_top10.csv")

        metadata = {
            "source_rows": source_rows,
            "source_period": "2023 Yellow Taxi",
            "outputs": [
                "hourly_full_year.csv",
                "risk_full_year.csv",
                "zone_full_year_top10.csv",
            ],
        }
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(json.dumps(metadata, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
