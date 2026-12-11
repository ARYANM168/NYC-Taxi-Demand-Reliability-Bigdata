"""Generate a small TLC-shaped dataset for a fast local classroom demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01 00:00:00")
    # Make the demo demand pattern learnable: commute and evening hours have
    # higher probability than overnight hours, and some zones are more popular.
    hour_weights = np.array(
        [0.45, 0.35, 0.30, 0.30, 0.45, 0.75, 1.20, 2.10, 2.55, 1.70, 1.35, 1.45,
         1.60, 1.55, 1.40, 1.55, 2.10, 2.80, 3.10, 2.75, 2.05, 1.45, 0.95, 0.65]
    )
    hour_probabilities = hour_weights / hour_weights.sum()
    hours = rng.choice(np.arange(24), size=rows, p=hour_probabilities)
    days = rng.integers(0, 31, size=rows)
    minute_of_hour = rng.integers(0, 60, size=rows)
    minutes = days * 24 * 60 + hours * 60 + minute_of_hour
    pickup = start + pd.to_timedelta(minutes, unit="m")
    hours = pickup.hour.to_numpy()

    zone_weights = np.linspace(2.4, 0.7, 30)
    zone_probabilities = zone_weights / zone_weights.sum()
    zones = rng.choice(np.arange(1, 31), size=rows, p=zone_probabilities)
    dropoff_zones = np.clip(zones + rng.integers(-8, 9, size=rows), 1, 30)
    passenger_count = rng.choice([1, 1, 1, 2, 2, 3, 4], size=rows)
    distance = np.round(np.clip(rng.gamma(shape=2.3, scale=2.2, size=rows), 0.5, 28), 2)

    rush_hour = np.isin(hours, [7, 8, 9, 16, 17, 18, 19]).astype(float)
    duration = (
        5.5
        + distance * 2.25
        + rush_hour * rng.uniform(3, 14, size=rows)
        + rng.normal(0, 3.5, size=rows)
    )
    duration = np.round(np.clip(duration, 2.0, 95.0), 2)
    dropoff = pickup + pd.to_timedelta(duration, unit="m")
    fare = np.round(np.clip(3.5 + distance * 2.7 + duration * 0.22 + rng.normal(0, 1.5, rows), 3.5, 160), 2)
    tip = np.round(np.clip(fare * rng.uniform(0, 0.25, size=rows), 0, 35), 2)

    return pd.DataFrame(
        {
            "VendorID": rng.choice([1, 2, 6], size=rows),
            "tpep_pickup_datetime": pickup,
            "tpep_dropoff_datetime": dropoff,
            "passenger_count": passenger_count,
            "trip_distance": distance,
            "RatecodeID": rng.choice([1, 1, 1, 2, 5], size=rows),
            "store_and_fwd_flag": rng.choice(["N", "N", "N", "Y"], size=rows),
            "PULocationID": zones,
            "DOLocationID": dropoff_zones,
            "payment_type": rng.choice([1, 1, 1, 2], size=rows),
            "fare_amount": fare,
            "tip_amount": tip,
            "total_amount": np.round(fare + tip + 2.5, 2),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/raw/yellow_tripdata_demo.csv")
    args = parser.parse_args()

    if args.rows <= 0:
        raise ValueError("--rows must be positive")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate(args.rows, args.seed)
    frame.to_csv(output, index=False)
    print(f"Created {len(frame):,} demo trips at {output}")
    print(f"File size: {output.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()

