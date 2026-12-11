# NYC Taxi Big Data Project

This repository is a complete local demonstration of an end-to-end big-data and machine-learning system using NYC taxi-trip data.

The project contains:

1. Synthetic data generation for a fast classroom demo.
2. A downloader for the official NYC TLC Parquet files.
3. Apache Spark cleaning, normalization, aggregation, and feature engineering.
4. Two Spark MLlib models:
   - expected hourly pickup-zone demand regression;
   - unusually-long-trip classification.
5. MLflow experiment tracking.
6. A FastAPI prediction service.
7. A Streamlit dashboard with live predictions and charts.

## 1. Project structure

```text
nyc_taxi_bigdata_demo/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                 # downloaded or generated input data
│   └── processed/           # Spark output tables
├── artifacts/
│   ├── models/              # saved Spark ML pipelines
│   └── metrics/             # evaluation metrics and metadata
├── mlruns/                  # local MLflow tracking directory
├── src/
│   ├── generate_sample_data.py
│   ├── download_tlc_data.py
│   ├── spark_preprocess.py
│   ├── train_models.py
│   └── validate_project.py
├── api/
│   └── main.py
├── dashboard/
│   └── app.py
├── scripts/
│   ├── run_demo.ps1
│   └── run_demo.sh
└── docs/
    ├── architecture.mmd
    └── presentation_and_demo_guide.md
```

## 2. Software requirements

Install the following before running the project:

- Python 3.10 or 3.11
- Java 8, 11, or 17
- Apache Spark is installed automatically through `pyspark` in `requirements.txt`
- Git, if the project is placed in GitHub

On Windows, verify Java with:

```powershell
java -version
```

If Java is installed but `JAVA_HOME` is missing, set it for the current PowerShell window. Change the path to match your computer:

```powershell
$env:JAVA_HOME = "C:\Program Files\Java\jdk-17"
$env:SPARK_LOCAL_IP = "127.0.0.1"
```

## 3. Install the project

Open PowerShell in the project folder:

```powershell
cd "C:\path\to\nyc_taxi_bigdata_demo"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the same PowerShell window and then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Linux/macOS:

```bash
cd /path/to/nyc_taxi_bigdata_demo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export SPARK_LOCAL_IP=127.0.0.1
```

## 4. Fast classroom demo

The fastest route is to use the included synthetic generator. The generated columns follow the official Yellow Taxi schema, so the exact same Spark pipeline works for the demo and for TLC files.

### Windows PowerShell

```powershell
cd "C:\path\to\nyc_taxi_bigdata_demo"
.\.venv\Scripts\Activate.ps1
$env:JAVA_HOME = "C:\Program Files\Java\jdk-17"
$env:SPARK_LOCAL_IP = "127.0.0.1"

python src/generate_sample_data.py --rows 80000
python src/spark_preprocess.py --input data/raw --output data/processed
python src/train_models.py
python src/validate_project.py
```

### Linux/macOS

```bash
source .venv/bin/activate
export SPARK_LOCAL_IP=127.0.0.1
python src/generate_sample_data.py --rows 80000
python src/spark_preprocess.py --input data/raw --output data/processed
python src/train_models.py
python src/validate_project.py
```

The three main commands do the following:

| Command | Purpose |
|---|---|
| `generate_sample_data.py` | Creates TLC-shaped demo trips |
| `spark_preprocess.py` | Uses Spark to clean and create model tables |
| `train_models.py` | Trains, evaluates, saves, and tracks both models |

## 5. Start the live demo

After training has completed, open two additional terminals in the same project directory.

### Terminal 1: FastAPI

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
$env:JAVA_HOME = "C:\Program Files\Java\jdk-17"
$env:SPARK_LOCAL_IP = "127.0.0.1"
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Linux/macOS:

```bash
source .venv/bin/activate
export SPARK_LOCAL_IP=127.0.0.1
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Check the API in a browser:

```text
http://127.0.0.1:8000/docs
```

The `/docs` page is also useful during the presentation because it visibly demonstrates the deployed API.

### Terminal 2: Streamlit dashboard

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

Linux/macOS:

```bash
source .venv/bin/activate
streamlit run dashboard/app.py
```

Streamlit normally opens:

```text
http://localhost:8501
```

In the dashboard, select a pickup zone, drop-off zone, date/time, trip distance, passenger count, and fare. Click **Predict trip and demand**. The app calls FastAPI and displays:

- expected demand for the pickup zone and hour;
- probability of an unusually long trip;
- long-trip classification;
- demand charts from the Spark-produced summary table.

## 6. View MLflow

Open a third terminal:

```powershell
.\.venv\Scripts\Activate.ps1
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open:

```text
http://127.0.0.1:5000
```

The MLflow page shows the experiment name, model parameters, RMSE/MAE/R² for demand, and accuracy/AUC for long-trip classification.

## 7. Download the real NYC TLC data

The official source is:

```text
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
```

The downloader uses the official CloudFront Parquet URL pattern. Start with one year to test the pipeline:

```powershell
python src/download_tlc_data.py --years 2023 --types yellow fhvhv
```

For the project-scale collection, download 2022–2024:

```powershell
python src/download_tlc_data.py --years 2022 2023 2024 --types yellow fhvhv
```

This can require substantial disk space and time. After downloading, run the same preprocessing and training commands:

```powershell
python src/spark_preprocess.py --input data/raw --output data/processed
python src/train_models.py
```

Do not commit the raw Parquet files to GitHub. Add them to `.gitignore` and document the download command in the README.

## 8. Useful presentation evidence

Capture these screenshots or live views:

1. Spark console showing the input and output record counts.
2. `data/processed/metadata.json` showing the processed rows and source files.
3. MLflow experiment page showing metrics and parameters.
4. FastAPI `/docs` page showing the prediction endpoint.
5. Streamlit dashboard showing a live prediction and charts.
6. GitHub repository showing commits, branches, issues, and pull requests.

## 9. Important limitation for the demo

The generated data is only for testing the complete pipeline quickly. The final report should use the downloaded official TLC Parquet files for the large-scale dataset evidence and report the actual file size, row count, date range, and processing time.

