
# MLflow Guide

## Install & Run MLflow UI
```
pip install mlflow
mlflow ui --backend-store-uri mlruns --port 5000
```
Open http://localhost:5000 to view experiments.

## Train with MLflow logging
```
python source_code/train_mlflow.py
```
This will:
- Train Linear, RandomForest, GradientBoosting
- Log metrics (RMSE, MAE, R²) and parameters to `mlruns/`
- Save model artifacts to `models/`
- Update `models/best_model.txt`

## Notes
- Tracking URI is configured to a local folder: `mlruns/` in the project root.
- You can change the tracking store (e.g., a remote server) by editing `train_mlflow.py`.
