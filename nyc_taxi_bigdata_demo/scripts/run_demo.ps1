$ErrorActionPreference = "Stop"

$project = Split-Path -Parent $PSScriptRoot
Set-Location $project

if (-not $env:SPARK_LOCAL_IP) { $env:SPARK_LOCAL_IP = "127.0.0.1" }

Write-Host "[1/4] Generating demo data..."
python src/generate_sample_data.py --rows 80000

Write-Host "[2/4] Running Spark preprocessing..."
python src/spark_preprocess.py --input data/raw --output data/processed

Write-Host "[3/4] Training Spark MLlib models and logging MLflow..."
python src/train_models.py

Write-Host "[4/4] Validating artifacts..."
python src/validate_project.py

Write-Host ""
Write-Host "Demo preparation complete. Open two new terminals and run:"
Write-Host "  uvicorn api.main:app --reload --host 127.0.0.1 --port 8000"
Write-Host "  streamlit run dashboard/app.py"

