# NYC Taxi Demand and Trip Reliability

An end-to-end big-data and machine-learning project built with Apache Spark, Spark MLlib, MLflow, FastAPI, and Streamlit.

The system analyzes official New York City Taxi and Limousine Commission (TLC) Yellow Taxi Trip Record data and answers two operational questions:

1. How much pickup demand should a zone expect at a particular hour?
2. How likely is a trip to last at least 30 minutes?

The project includes data collection, distributed-style preprocessing, feature engineering, model training, experiment tracking, API deployment, and an interactive dashboard.

## Project results

The final analysis uses all twelve months of 2023 Yellow Taxi data:

| Measure | Result |
|---|---:|
| Raw trip records | 38,310,226 |
| Retained records | 37,013,708 |
| Retention rate | 96.62% |
| Pickup zones | 263 |
| Source files | 12 monthly Parquet files |
| Compressed download size | Approximately 0.59 GB |

### Models

| Model | Purpose | Main result |
|---|---|---:|
| Random Forest Regressor | Predict expected hourly pickup demand | R² = 0.5733, MAE = 27.87, RMSE = 41.46 |
| Random Forest Classifier | Predict whether a trip lasts at least 30 minutes | Accuracy = 93.8%, AUC = 0.9714 |

The 30-minute label is a project-defined travel-time reliability threshold. It is not an accident, safety, or passenger-danger prediction.

## Key findings

- Total pickup volume peaks at approximately 18:00.
- Median trip duration peaks earlier, at approximately 15:00.
- Rush-hour effects become stronger as trip distance increases.
- High-volume pickup zones are not automatically slow. JFK Airport and Upper East Side South have similar trip volumes but very different median durations.

## System architecture

```text
Official TLC Parquet files
            |
            v
Apache Spark preprocessing
(cleaning, filtering, feature engineering)
            |
            v
Parquet feature tables
            |
            v
Spark MLlib Random Forest models
            |
            +-------------------> MLflow experiment tracking
            |
            v
FastAPI prediction service
            |
            v
Streamlit dashboard
```

Spark runs locally for reproducibility during the demonstration, but the same Spark code can be moved to a multi-node cluster.

## Repository structure

```text
nyc_taxi_bigdata_demo/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # Downloaded TLC files; not committed to GitHub
│   └── processed/            # Spark-generated feature tables
├── artifacts/
│   ├── models/               # Saved Spark ML PipelineModel artifacts
│   └── metrics/              # JSON evaluation metrics and model manifest
├── mlruns/                   # Local MLflow tracking directory
├── src/
│   ├── download_tlc_data.py  # Downloads official monthly Parquet files
│   ├── generate_sample_data.py
│   ├── spark_preprocess.py   # Cleans and transforms data with Spark
│   ├── train_models.py       # Trains both Spark MLlib models
│   ├── full_year_analysis.py # Creates full-year summary outputs
│   └── validate_project.py   # Checks required artifacts
├── api/
│   └── main.py               # FastAPI service
├── dashboard/
│   └── app.py                # Streamlit user interface
├── scripts/
│   ├── run_demo.ps1
│   └── run_demo.sh
└── docs/
    ├── architecture.mmd
    └── presentation_and_demo_guide.md
```

## Requirements

- Python 3.10 or 3.11
- Java 17
- Git
- Enough disk space for the downloaded TLC files and Spark outputs

The Python dependencies are pinned in `requirements.txt`.

## Installation

### Windows PowerShell

```powershell
cd "C:\path\to\nyc_taxi_bigdata_demo"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-17.0.20.101-hotspot"
$env:SPARK_LOCAL_IP = "127.0.0.1"
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Linux/macOS

```bash
cd /path/to/nyc_taxi_bigdata_demo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export SPARK_LOCAL_IP=127.0.0.1
```

## Download the official dataset

The source is the official [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). The repository does not include the large raw dataset. Use the downloader to retrieve the 2023 Yellow Taxi files:

```powershell
python src/download_tlc_data.py --years 2023 --types yellow --output data/raw
```

The command creates twelve monthly Parquet files in `data/raw/`.

## Run the full real-data pipeline

Run these commands from the project root after downloading the data:

```powershell
python src/spark_preprocess.py --input data/raw --output data/processed
python src/train_models.py
python src/full_year_analysis.py
python src/validate_project.py
```

The preprocessing stage creates Spark Parquet tables for trip-level features and aggregated demand. The training stage saves both models under `artifacts/models/`, writes metrics under `artifacts/metrics/`, and logs the run to MLflow.

## Fast classroom prototype

For a quick local test without downloading the real dataset:

```powershell
python src/generate_sample_data.py --rows 80000
python src/spark_preprocess.py --input data/raw --output data/processed
python src/train_models.py
python src/validate_project.py
```

Prototype metrics will not match the full-year 2023 results because the prototype uses generated data.

## Start the deployed application

Open two additional terminals in the project directory.

### Terminal 1: FastAPI

```powershell
.\.venv\Scripts\Activate.ps1
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-17.0.20.101-hotspot"
$env:SPARK_LOCAL_IP = "127.0.0.1"
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open the interactive API documentation at:

<http://127.0.0.1:8000/docs>

Available endpoints include:

- `GET /health` — confirms that the service and models are loaded.
- `POST /predict` — returns demand and long-trip predictions.
- `GET /docs` — opens the FastAPI Swagger interface.

### Terminal 2: Streamlit

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

The dashboard normally opens at <http://localhost:8501>. Users can enter a pickup zone, drop-off zone, time, passenger count, distance, and fare, then view:

- predicted hourly demand;
- long-trip probability;
- long-trip classification;
- historical demand charts.

## View MLflow experiment tracking

Open a third terminal:

```powershell
.\.venv\Scripts\Activate.ps1
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open <http://127.0.0.1:5000> to view the experiment `NYC-Taxi-End-to-End-Demo`, including parameters, metrics, and artifacts.

## Data quality rules

The Spark pipeline removes records with:

- missing pickup or drop-off timestamps;
- missing pickup or drop-off zone IDs;
- trip durations outside 1–180 minutes;
- trip distances outside 0.1–100 miles;
- fares outside $0–$500.

The cleaning rules removed 1,296,518 records from the 2023 source and retained 96.62% of the input.

## Reproducibility and source control

- Python dependencies are pinned in `requirements.txt`.
- Spark models use fixed random seed 42.
- MLflow records model parameters, metrics, and artifacts.
- The raw dataset is downloaded from a public official source instead of being committed to GitHub.
- Generated data, processed tables, model artifacts, and MLflow outputs should be excluded from Git when they are large.

## Limitations and future work

- The analysis covers 2023 only and does not establish a multi-year trend.
- The baseline uses a random train/test split; time-based validation would better simulate future forecasting.
- Weather, traffic, holidays, special events, and road closures are not included.
- The current demonstration runs Spark locally.
- Future work includes adding streaming updates with Kafka or Spark Streaming, probability calibration, time-based validation, Docker packaging, and external weather or event data.

## References

1. [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
2. [NYC Taxi Zone Lookup Table](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
3. [Apache Spark MLlib Classification and Regression](https://spark.apache.org/docs/latest/ml-classification-regression.html)
4. [MLflow Tracking Documentation](https://mlflow.org/docs/latest/tracking/)
5. [FastAPI Documentation](https://fastapi.tiangolo.com/)
6. [Streamlit Documentation](https://docs.streamlit.io/get-started)
