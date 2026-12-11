"""Streamlit frontend for the NYC Taxi prediction API."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("TAXI_API_URL", "http://127.0.0.1:8000")
PROCESSED = Path(os.getenv("TAXI_PROCESSED_PATH", ROOT / "data/processed"))

st.set_page_config(page_title="NYC Taxi Intelligence", page_icon="🚕", layout="wide")
st.title("🚕 NYC Taxi Demand and Trip Reliability")
st.caption("Spark MLlib predictions served through FastAPI")

with st.sidebar:
    st.header("Trip inputs")
    pickup_zone = st.number_input("Pickup zone", min_value=1, max_value=300, value=10, step=1)
    dropoff_zone = st.number_input("Drop-off zone", min_value=1, max_value=300, value=20, step=1)
    pickup_date = st.date_input("Pickup date", value=datetime(2024, 1, 15).date())
    pickup_time = st.time_input("Pickup time", value=datetime(2024, 1, 15, 8, 0).time())
    passenger_count = st.slider("Passengers", min_value=1, max_value=8, value=1)
    trip_distance = st.slider("Trip distance (miles)", min_value=0.5, max_value=30.0, value=4.5, step=0.5)
    fare_amount = st.slider("Estimated fare ($)", min_value=3.5, max_value=150.0, value=18.0, step=0.5)
    predict_button = st.button("Predict trip and demand", type="primary", use_container_width=True)

if predict_button:
    payload = {
        "pickup_zone": pickup_zone,
        "dropoff_zone": dropoff_zone,
        "pickup_datetime": datetime.combine(pickup_date, pickup_time).isoformat(),
        "passenger_count": passenger_count,
        "trip_distance": trip_distance,
        "fare_amount": fare_amount,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()
        st.session_state["result"] = result
    except requests.RequestException as exc:
        st.error(f"Could not reach FastAPI at {API_URL}. Start the API first. Details: {exc}")

result = st.session_state.get("result")
if result:
    st.subheader("Live prediction")
    first, second, third = st.columns(3)
    first.metric("Predicted hourly demand", result["predicted_hourly_demand"])
    second.metric("Long-trip probability", f"{result['long_trip_probability']:.1%}")
    third.metric("Reliability classification", result["long_trip_label"])
    st.json(result)
else:
    st.info("Choose trip inputs and click Predict trip and demand.")

st.subheader("Spark-produced demand summaries")
hourly_path = PROCESSED / "hourly_demand_summary.csv"
zone_path = PROCESSED / "zone_demand_summary.csv"
if hourly_path.exists() and zone_path.exists():
    hourly = pd.read_csv(hourly_path)
    zones = pd.read_csv(zone_path).head(15)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.line(hourly, x="hour_of_day", y="average_demand", markers=True, title="Average demand by hour"), use_container_width=True)
    with right:
        st.plotly_chart(px.bar(zones, x="pickup_zone", y="average_demand", title="Top pickup zones by average demand"), use_container_width=True)
else:
    st.warning("Charts are unavailable until Spark preprocessing has finished.")

st.caption("Demo note: the included synthetic data is for quick testing. The final report should document the official TLC Parquet run.")

