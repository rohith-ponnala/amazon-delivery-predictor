
# source_code/train_mlflow.py — trains models and logs to MLflow
import json
from pathlib import Path
from math import radians, cos, sin, asin, sqrt
from inspect import signature

import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import mlflow
import mlflow.sklearn

BASE = Path(__file__).resolve().parents[1]
DATA_FILE = BASE / "data" / "amazon_delivery.csv"
MODELS_DIR = BASE / "models"
PROCESSED_DIR = BASE / "processed_data"
MLRUNS_DIR = BASE / "mlruns"  # local tracking folder
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Delivery_Time"
NUMERIC_FEATURES = ["Agent_Age", "Agent_Rating", "distance_km", "order_hour"]
CATEGORICAL_FEATURES = ["Weather", "Traffic", "Vehicle", "Area", "Category"]
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_TRAIN_ROWS = 20000

def haversine(lat1, lon1, lat2, lon2):
    if any(pd.isnull(x) for x in [lat1, lon1, lat2, lon2]):
        return np.nan
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return 6371 * c

def build_ohe():
    params = signature(OneHotEncoder.__init__).parameters
    if "sparse_output" in params:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def rmse_metric(y_true, y_pred):
    if "squared" in signature(mean_squared_error).parameters:
        return mean_squared_error(y_true, y_pred, squared=False)
    return mean_squared_error(y_true, y_pred) ** 0.5

# Load & engineer
df = pd.read_csv(DATA_FILE).drop_duplicates()
df = df.dropna(subset=[TARGET]).copy()

coord = ["Store_Latitude","Store_Longitude","Drop_Latitude","Drop_Longitude"]
if all(c in df.columns for c in coord):
    df["distance_km"] = df.apply(lambda r: haversine(r["Store_Latitude"], r["Store_Longitude"],
                                                     r["Drop_Latitude"], r["Drop_Longitude"]), axis=1)
else:
    df["distance_km"] = np.nan

try:
    df["order_datetime"] = pd.to_datetime(
        df.get("Order_Date", "").astype(str) + " " + df.get("Order_Time","").astype(str), errors="coerce"
    )
except Exception:
    df["order_datetime"] = pd.to_datetime(df.get("Order_Date"), errors="coerce")
df["order_hour"] = df["order_datetime"].dt.hour
df["order_dayofweek"] = df["order_datetime"].dt.dayofweek

# Save processed copy of columns used
proc_cols = [c for c in NUMERIC_FEATURES if c in df.columns] +             [c for c in CATEGORICAL_FEATURES if c in df.columns] + [TARGET]
df[proc_cols].to_csv(PROCESSED_DIR / "processed_dataset.csv", index=False)

numeric_feats = [c for c in NUMERIC_FEATURES if c in df.columns]
categorical_feats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
data = df[numeric_feats + categorical_feats + [TARGET]].copy()

if MAX_TRAIN_ROWS is not None and len(data) > MAX_TRAIN_ROWS:
    data = data.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE)

X = data.drop(columns=[TARGET])
y = data[TARGET].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

num_tr = Pipeline([("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())])
cat_tr = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", build_ohe())])
pre = ColumnTransformer([("num", num_tr, numeric_feats), ("cat", cat_tr, categorical_feats)], remainder="drop")

candidates = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
}

# Configure MLflow to log to local folder
mlflow.set_tracking_uri("file:" + str(MLRUNS_DIR))
mlflow.set_experiment("delivery_time_prediction")

metrics = {}
best_name, best_rmse, best_path = None, float("inf"), None

for name, est in candidates.items():
    with mlflow.start_run(run_name=name):
        pipe = Pipeline([("preprocessor", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = rmse_metric(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        metrics[name] = {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}

        # Log metrics
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # Log params (best-effort)
        try:
            params = est.get_params()
            for k, v in params.items():
                try:
                    mlflow.log_param(k, v)
                except Exception:
                    pass
        except Exception:
            pass

        # Save model artifact
        out = MODELS_DIR / f"{name}_model.joblib"
        joblib.dump(pipe, out)
        mlflow.log_artifact(str(out))

        if rmse < best_rmse:
            best_rmse, best_name, best_path = rmse, name, out

# Save summary
pd.DataFrame(metrics).T.reset_index().rename(columns={"index":"model"}).to_csv(MODELS_DIR / "model_results.csv", index=False)
(Path(MODELS_DIR) / "best_model.txt").write_text(str(best_path))

print(json.dumps({"best_model": best_name, "rmse": best_rmse, "mlruns_dir": str(MLRUNS_DIR)}, indent=2))
print("Training complete with MLflow. Artifacts saved to:", MODELS_DIR)
