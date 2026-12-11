# Presentation and live-demo guide

## Suggested slide order

### Slide 1 — Team introduction

Introduce each member and list one meaningful responsibility for each person.

### Slide 2 — Problem statement

Explain that NYC taxi demand varies by location and time, while some trips take unusually long. The system predicts hourly demand and long-trip risk to support transportation planning.

### Slide 3 — Dataset

Show the NYC TLC source page, the Yellow Taxi and HVFHV Parquet files, the date range, row count, and measured data size. Mention that synthetic data is used only for a quick local demo.

### Slide 4 — Architecture

Use `architecture.mmd` to create the diagram. Explain the flow from TLC data to Spark, MLlib, MLflow, FastAPI, and Streamlit.

### Slide 5 — Database/schema

Explain these logical tables:

- `trips`: raw pickup/drop-off and trip attributes;
- `zones`: pickup and drop-off zone information;
- `trip_features`: model-ready trip rows;
- `demand_features`: average hourly demand by zone and calendar pattern;
- `predictions`: API outputs.

### Slide 6 — Implementation

Show the three commands:

```text
python src/generate_sample_data.py --rows 80000
python src/spark_preprocess.py --input data/raw --output data/processed
python src/train_models.py
```

Explain that Spark normalizes both Yellow Taxi and HVFHV schemas and writes Parquet feature tables. Spark MLlib trains a Random Forest regressor for demand and a Random Forest classifier for long-trip risk. MLflow stores parameters and metrics.

### Slide 7 — Live demo

1. Start the FastAPI service.
2. Open `http://127.0.0.1:8000/docs` and show the `/health` endpoint.
3. Open the Streamlit dashboard.
4. Enter a pickup zone, drop-off zone, time, distance, and fare.
5. Click **Predict trip and demand**.
6. Point out hourly demand, long-trip probability, classification, and the charts.
7. Change the pickup time from a non-rush hour to a rush hour and run the prediction again.

### Slide 8 — Conclusion and future work

Summarize the main result, the use of distributed processing, the model metrics, and the working deployment. Future work can include real-time Kafka streaming, live traffic data, weather joins, cloud deployment, and more advanced time-series models.

## Short demo script

Say:

> We are now testing the deployed prediction pipeline. The dashboard sends the user inputs to FastAPI. FastAPI loads the Spark MLlib pipelines saved during training and returns two outputs: expected pickup-zone demand for the selected hour and the probability that the trip will be unusually long. The charts below were generated from Spark's processed output tables. When we change the time to a rush hour, the demand and reliability estimate can change, showing how the model responds to time and trip context.

## Questions the professor may ask

### Why use Spark?

The official TLC collection contains millions of trip rows and multiple years of Parquet files. Spark supports distributed reading, cleaning, aggregation, and feature engineering.

### Why is the demo data synthetic?

The synthetic data allows the complete API and dashboard to run quickly on a laptop. The real TLC download command and the same pipeline are included for the final large-scale run.

### What is MLflow doing?

MLflow records the experiment name, model types, random seed, evaluation metrics, and metric artifacts so the training run can be reproduced and compared.

### What does the demand model predict?

It predicts the number of trips expected in a pickup zone during a given hour.

### What does the long-trip model predict?

It classifies a trip as high risk when the expected trip duration is at least 30 minutes, based on the project label definition.

