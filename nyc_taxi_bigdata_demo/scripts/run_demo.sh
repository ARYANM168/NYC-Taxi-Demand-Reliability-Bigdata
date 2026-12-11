#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"

echo "[1/4] Generating demo data..."
python src/generate_sample_data.py --rows 80000
echo "[2/4] Running Spark preprocessing..."
python src/spark_preprocess.py --input data/raw --output data/processed
echo "[3/4] Training Spark MLlib models and logging MLflow..."
python src/train_models.py
echo "[4/4] Validating artifacts..."
python src/validate_project.py
echo "Demo preparation complete."
echo "Start API: uvicorn api.main:app --reload --host 127.0.0.1 --port 8000"
echo "Start UI:  streamlit run dashboard/app.py"

