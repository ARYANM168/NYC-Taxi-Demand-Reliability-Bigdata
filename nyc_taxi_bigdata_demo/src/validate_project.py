"""Check that the files needed for the live demo exist."""

from pathlib import Path


REQUIRED = [
    Path("data/processed/trip_features"),
    Path("data/processed/demand_features"),
    Path("data/processed/hourly_demand_summary.csv"),
    Path("artifacts/models/demand_model"),
    Path("artifacts/models/duration_risk_model"),
    Path("artifacts/metrics/demand_metrics.json"),
    Path("artifacts/metrics/duration_risk_metrics.json"),
]


def main() -> None:
    missing = [str(path) for path in REQUIRED if not path.exists()]
    if missing:
        print("Project is not ready. Missing:")
        for path in missing:
            print(f" - {path}")
        raise SystemExit(1)
    print("Project is ready for the API and dashboard demo.")
    print("Start: uvicorn api.main:app --reload --port 8000")
    print("Then: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()

