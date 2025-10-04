
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from math import radians, sin, cos, asin, sqrt
from pathlib import Path

st.set_page_config(page_title="Amazon Delivery Time Predictor", layout="wide")

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "models"
BEST_FILE = MODELS_DIR / "best_model.txt"
MODEL_RESULTS = MODELS_DIR / "model_results.csv"
DATA_FILE = BASE / "data" / "amazon_delivery.csv"

# --------- helpers ---------
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon/2) ** 2
    c = 2 * asin(sqrt(a))
    return 6371 * c

@st.cache_resource
def load_model():
    if not BEST_FILE.exists():
        st.error("No model found. Run training first: `python source_code/train_mlflow.py` or `python source_code/train.py`.")
        st.stop()
    model_path = BEST_FILE.read_text().strip()
    pipe = joblib.load(model_path)
    return pipe, model_path

def compute_distance_km(df):
    # if distance_km exists, keep it; else compute from coords when available
    if "distance_km" not in df.columns and all(c in df.columns for c in ["Store_Latitude","Store_Longitude","Drop_Latitude","Drop_Longitude"]):
        df = df.copy()
        df["distance_km"] = df.apply(lambda r: haversine(r["Store_Latitude"], r["Store_Longitude"], r["Drop_Latitude"], r["Drop_Longitude"]), axis=1)
    return df

def ensure_order_hour(df):
    if "order_hour" not in df.columns:
        if "Order_Time" in df.columns:
            try:
                t = pd.to_datetime(df["Order_Time"].astype(str), errors="coerce")
                df["order_hour"] = t.dt.hour
            except Exception:
                df["order_hour"] = 12
        else:
            df["order_hour"] = 12
    return df

def get_feature_names_from_preprocessor(preprocessor):
    # Build transformed feature names for ColumnTransformer with OHE
    names = []
    try:
        for name, trans, cols in preprocessor.transformers_:
            if name == "remainder" and trans == "drop":
                continue
            if hasattr(trans, "get_feature_names_out"):
                try:
                    sub_names = trans.get_feature_names_out(cols)
                except TypeError:
                    sub_names = trans.get_feature_names_out()
                names.extend(list(sub_names))
            else:
                # pipeline or composed
                if hasattr(trans, "named_steps") and "ohe" in trans.named_steps:
                    ohe = trans.named_steps["ohe"]
                    try:
                        ohe_names = ohe.get_feature_names_out(cols)
                    except Exception:
                        ohe_names = [f"{c}_{i}" for c in cols for i in range(1)]
                    names.extend(list(ohe_names))
                else:
                    # numeric pipeline without name expansion
                    if isinstance(cols, (list, tuple)):
                        names.extend(list(cols))
                    else:
                        names.append(cols)
        return names
    except Exception:
        return names

def feature_importance_df(pipe):
    try:
        model = pipe.named_steps["model"]
        pre = pipe.named_steps["preprocessor"]
        feature_names = get_feature_names_from_preprocessor(pre)
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            # align lengths
            if len(feature_names) != len(importances):
                feature_names = [f"f{i}" for i in range(len(importances))]
            df_imp = pd.DataFrame({"feature": feature_names, "importance": importances})
            df_imp = df_imp.sort_values("importance", ascending=False).head(20)
            return df_imp
        return None
    except Exception:
        return None

def sample_input():
    return dict(
        Agent_Age=30, Agent_Rating=4.5,
        Store_Latitude=12.9716, Store_Longitude=77.5946,  # BLR
        Drop_Latitude=12.9352, Drop_Longitude=77.6245,    # Koramangala
        order_hour=14, Weather="Sunny", Traffic="Medium", Vehicle="Bike", Area="Urban", Category="Grocery"
    )

# --------- UI ---------
st.title("Amazon Delivery Time Predictor")
st.caption("Enhanced UI • Single & Batch prediction • Model info • Feature importance • Mini-map")

pipe, model_path = load_model()

tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📦 Batch Prediction (CSV)", "📈 Model Info"])

with tab1:
    colA, colB = st.columns([1,1])
    with colA:
        st.subheader("Order details")
        use_sample = st.checkbox("Use sample inputs", value=True)
        s = sample_input() if use_sample else {}

        agent_age = st.number_input("Agent Age", 18, 80, int(s.get("Agent_Age", 30)))
        agent_rating = st.number_input("Agent Rating", 1.0, 5.0, float(s.get("Agent_Rating", 4.5)), 0.1)

        st.markdown("**Locations (lat/long)**")
        store_lat = st.number_input("Store Latitude", value=float(s.get("Store_Latitude", 0.0)), format="%.6f")
        store_lon = st.number_input("Store Longitude", value=float(s.get("Store_Longitude", 0.0)), format="%.6f")
        drop_lat = st.number_input("Drop Latitude", value=float(s.get("Drop_Latitude", 0.0)), format="%.6f")
        drop_lon = st.number_input("Drop Longitude", value=float(s.get("Drop_Longitude", 0.0)), format="%.6f")

        order_hour = st.slider("Order hour (0-23)", 0, 23, int(s.get("order_hour", 12)))
        weather = st.selectbox("Weather", ["Sunny","Rainy","Cloudy","Storm"], index=0)
        traffic = st.selectbox("Traffic", ["Low","Medium","High"], index=1)
        vehicle = st.selectbox("Vehicle", ["Bike","Car","Van"], index=0)
        area = st.selectbox("Area", ["Urban","Metropolitan","Rural"], index=0)
        category = st.selectbox("Category", ["Grocery","Electronics","Clothing","Other"], index=0)

        if st.button("Predict"):
            distance_km = haversine(store_lat, store_lon, drop_lat, drop_lon)
            X = pd.DataFrame([{
                "Agent_Age": agent_age,
                "Agent_Rating": agent_rating,
                "distance_km": distance_km,
                "order_hour": order_hour,
                "Weather": weather,
                "Traffic": traffic,
                "Vehicle": vehicle,
                "Area": area,
                "Category": category,
            }])
            y = pipe.predict(X)[0]
            st.success(f"Predicted delivery time: **{y:.2f} hours**")

    with colB:
        st.subheader("Mini-map (Store vs Drop)")
        map_df = pd.DataFrame([
            {"lat": store_lat, "lon": store_lon, "type": "Store"},
            {"lat": drop_lat, "lon": drop_lon, "type": "Drop"}
        ])
        try:
            st.map(map_df.rename(columns={"lon":"longitude","lat":"latitude"}), size=100)
        except Exception:
            st.info("Map display not available in this environment.")
        st.caption("Zoom & pan in the map.")

with tab2:
    st.subheader("Batch Prediction")
    st.write("Upload a CSV. If it contains lat/long columns, distance will be computed automatically. Otherwise include `distance_km` and `order_hour`.")
    template = pd.DataFrame([{
        "Agent_Age": 30,
        "Agent_Rating": 4.5,
        "Store_Latitude": 12.9716,
        "Store_Longitude": 77.5946,
        "Drop_Latitude": 12.9352,
        "Drop_Longitude": 77.6245,
        "order_hour": 14,
        "Weather": "Sunny",
        "Traffic": "Medium",
        "Vehicle": "Bike",
        "Area": "Urban",
        "Category": "Grocery"
    }])
    st.download_button("Download CSV Template", data=template.to_csv(index=False).encode("utf-8"), file_name="batch_template.csv", mime="text/csv")

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        df = compute_distance_km(df)
        df = ensure_order_hour(df)
        # Keep only expected columns; others will be ignored by pipeline
        needed = ["Agent_Age","Agent_Rating","distance_km","order_hour","Weather","Traffic","Vehicle","Area","Category"]
        missing = [c for c in ["distance_km","order_hour"] if c not in df.columns]
        if missing:
            st.error(f"Missing engineered columns even after processing: {missing}")
        else:
            preds = pipe.predict(df[needed])
            out = df.copy()
            out["predicted_delivery_time"] = preds
            st.success(f"Predicted {len(out)} rows.")
            st.dataframe(out.head(20))
            st.download_button("Download Predictions CSV", data=out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")

with tab3:
    st.subheader("Model Info")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Loaded model path:**")
        st.code(str(model_path))
        if MODEL_RESULTS.exists():
            try:
                res = pd.read_csv(MODEL_RESULTS)
                st.write("**Model comparison (lower RMSE is better):**")
                st.dataframe(res)
            except Exception as e:
                st.warning(f"Could not read model_results.csv: {e}")
        else:
            st.info("Train once to generate model metrics.")

    with c2:
        st.write("**Top Feature Importances** (if supported)")
        imp = feature_importance_df(pipe)
        if imp is not None and len(imp):
            st.bar_chart(imp.set_index("feature"))
        else:
            st.info("Feature importances not available for this model. Try RandomForest/GBR.")

st.markdown("---")
st.caption("Tip: Train with `python source_code/train_mlflow.py` to log experiments in MLflow, then run `mlflow ui --backend-store-uri mlruns --port 5000`.")
