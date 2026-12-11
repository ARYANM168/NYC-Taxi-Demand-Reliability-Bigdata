"""FastAPI service for the saved Spark MLlib pipelines."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession


ROOT = Path(__file__).resolve().parents[1]
DEMAND_MODEL_PATH = Path(os.getenv("DEMAND_MODEL_PATH", ROOT / "artifacts/models/demand_model"))
DURATION_MODEL_PATH = Path(os.getenv("DURATION_MODEL_PATH", ROOT / "artifacts/models/duration_risk_model"))


def make_spark() -> SparkSession:
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName("NYCTaxiPredictionAPI")
        .master("local[*]")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )


app = FastAPI(title="NYC Taxi Big Data Prediction API", version="1.0.0")
spark: SparkSession | None = None
demand_model = None
duration_model = None


class PredictionRequest(BaseModel):
    pickup_zone: int = Field(default=10, ge=1, le=300)
    dropoff_zone: int = Field(default=20, ge=1, le=300)
    pickup_datetime: datetime = Field(default=datetime(2024, 1, 15, 8, 0))
    passenger_count: float = Field(default=1, ge=1, le=8)
    trip_distance: float = Field(default=4.5, gt=0, le=100)
    fare_amount: float = Field(default=18, ge=0, le=500)


@app.on_event("startup")
def load_models() -> None:
    global spark, demand_model, duration_model
    if not DEMAND_MODEL_PATH.exists() or not DURATION_MODEL_PATH.exists():
        raise RuntimeError("Saved models are missing. Run the preprocessing and training commands first.")
    spark = make_spark()
    demand_model = PipelineModel.load(str(DEMAND_MODEL_PATH))
    duration_model = PipelineModel.load(str(DURATION_MODEL_PATH))


@app.on_event("shutdown")
def stop_spark() -> None:
    global spark
    if spark is not None:
        spark.stop()
        spark = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "demand_model_loaded": demand_model is not None, "duration_model_loaded": duration_model is not None}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    if spark is None or demand_model is None or duration_model is None:
        raise HTTPException(status_code=503, detail="Models are not loaded")

    dt = request.pickup_datetime
    demand_row = {
        "pickup_zone": str(request.pickup_zone),
        "hour_of_day": str(dt.hour),
        "day_of_week": str((dt.weekday() + 1) % 7 + 1),
        "month": str(dt.month),
        "is_weekend": str(1 if dt.weekday() >= 5 else 0),
    }
    trip_row = {
        **demand_row,
        "dropoff_zone": str(request.dropoff_zone),
        "passenger_count": float(request.passenger_count),
        "trip_distance": float(request.trip_distance),
        "fare_amount": float(request.fare_amount),
    }

    demand_prediction = float(demand_model.transform(spark.createDataFrame([demand_row])).select("prediction").first()[0])
    duration_result = duration_model.transform(spark.createDataFrame([trip_row])).select("prediction", "probability").first()
    long_probability = float(duration_result[1][1])
    long_prediction = int(duration_result[0])

    return {
        "pickup_zone": request.pickup_zone,
        "dropoff_zone": request.dropoff_zone,
        "pickup_datetime": dt.isoformat(),
        "predicted_hourly_demand": round(max(demand_prediction, 0.0), 2),
        "long_trip_probability": round(long_probability, 4),
        "long_trip_prediction": long_prediction,
        "long_trip_label": "High risk" if long_prediction == 1 else "Normal risk",
    }

