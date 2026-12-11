"""Download official monthly NYC TLC Parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path

import requests


BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
TYPE_PREFIXES = {
    "yellow": "yellow_tripdata",
    "green": "green_tripdata",
    "fhv": "fhv_tripdata",
    "fhvhv": "fhvhv_tripdata",
}


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Skipping existing file: {destination}")
        return

    print(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=120) as response:
        if response.status_code == 404:
            print(f"Not available: {url}")
            return
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        received = 0
        with destination.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                output.write(chunk)
                received += len(chunk)
                if total:
                    percent = received * 100 / total
                    print(f"\r  {percent:5.1f}%", end="", flush=True)
        print()
    print(f"Saved {destination} ({destination.stat().st_size / 1024 / 1024:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2023])
    parser.add_argument("--months", nargs="+", type=int, default=list(range(1, 13)))
    parser.add_argument("--types", nargs="+", choices=sorted(TYPE_PREFIXES), default=["yellow", "fhvhv"])
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()

    for year in args.years:
        for month in args.months:
            month_text = f"{month:02d}"
            for data_type in args.types:
                filename = f"{TYPE_PREFIXES[data_type]}_{year}-{month_text}.parquet"
                url = f"{BASE_URL}/{filename}"
                download(url, Path(args.output) / filename)


if __name__ == "__main__":
    main()

