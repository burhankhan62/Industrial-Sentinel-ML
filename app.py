from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from industrial_sentinel.pipeline import RAW_FEATURES, load_artifact, make_features

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "models" / "best_model.joblib"
METRICS = ROOT / "results" / "model_metrics.json"

@st.cache_resource
def load_model(model_path, modified_time):
    # Use the file's modified time as a cache key so retraining refreshes the model.
    return load_artifact(model_path)


st.set_page_config(page_title="Industrial Sentinel ML", layout="wide")
st.title("Industrial Sentinel ML")
st.caption("Predictive maintenance demo · Remaining Useful Life in operating cycles · NASA C-MAPSS FD001")

if not ARTIFACT.exists():
    st.warning("The trained model is missing. Run `python train_model.py` from the project folder first.")
    st.stop()

artifact = load_model(ARTIFACT, ARTIFACT.stat().st_mtime_ns)
model = artifact["model"]
metadata = artifact["metadata"]

with st.sidebar:
    st.header("Model information")
    st.write(f"**Selected model:** {metadata.get('selected_model', 'Unknown')}")
    st.write(f"**Training data:** {metadata.get('dataset', 'Unknown')}")
    st.write("**Input:** cycle, 3 operating settings, 21 sensor readings")
    st.caption("Predictions are estimates from the FD001 benchmark, not operational guarantees.")

if METRICS.exists():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    test_metrics = metrics.get("official_test", {})
    st.subheader("Official test performance")
    cols = st.columns(3)
    metric_labels = ["MAE (cycles)", "RMSE (cycles)", "R²"]
    metric_keys = ["mae", "rmse", "r2"]
    metric_formats = [".2f", ".2f", ".3f"]

    for index in range(len(cols)):
        value = test_metrics.get(metric_keys[index])
        if value is None:
            display_value = "—"
        else:
            display_value = format(value, metric_formats[index])
        cols[index].metric(metric_labels[index], display_value)

st.divider()
tab_history, tab_single = st.tabs(["Upload engine history", "Enter one reading"])

with tab_history:
    st.write("Upload a CSV with one or more engine histories. Each row needs `cycle`, `setting_1`–`setting_3`, and `sensor_1`–`sensor_21`. `engine_id` is optional for a single engine. The app predicts the latest row for each engine.")
    template_columns = ["engine_id"]
    template_columns.extend(RAW_FEATURES)
    template = pd.DataFrame(columns=template_columns)
    st.download_button("Download CSV template", template.to_csv(index=False), "sensor_input_template.csv", "text/csv")
    uploaded = st.file_uploader("Choose a sensor history CSV", type=["csv"], key="history")
    if uploaded is not None:
        try:
            source = pd.read_csv(uploaded)
            if "engine_id" not in source.columns:
                source["engine_id"] = 1
            if source.empty:
                raise ValueError("The uploaded CSV has no data rows.")
            engineered = make_features(source)
            row_order = source.assign(input_row=range(len(source)))
            latest_indices = row_order.groupby("engine_id")["input_row"].idxmax()
            # Report the newest uploaded reading for each engine.
            latest = source.loc[latest_indices].copy().reset_index(drop=True)
            latest_features = engineered.iloc[latest_indices.to_numpy()].reset_index(drop=True)
            predictions = model.predict(latest_features)
            output = latest[["engine_id", "cycle"]].copy()
            # RUL cannot be negative; clip only the displayed estimates.
            output["predicted_RUL_cycles"] = predictions.clip(0).round(1)
            st.dataframe(
                output,
                hide_index=True,
                alt="Predicted remaining useful life for each uploaded engine",
            )
            history_plot = source[["engine_id", "cycle"]].copy()
            history_plot["predicted_RUL_cycles"] = model.predict(engineered).clip(0)
            st.line_chart(
                history_plot,
                x="cycle",
                y="predicted_RUL_cycles",
                color="engine_id",
                alt="Predicted remaining useful life across each engine's history",
            )
            st.download_button("Download predictions", output.to_csv(index=False), "rul_predictions.csv", "text/csv")
        except Exception as exc:
            st.error(f"Could not process this file: {exc}")

with tab_single:
    st.write("For a quick estimate, enter the current cycle and sensor readings.")
    with st.form("single_reading"):
        cycle = st.number_input("Current cycle", min_value=1, value=1, step=1)
        settings = st.columns(3)
        setting_values = []
        for index in range(3):
            value = settings[index].number_input(
                f"setting_{index + 1}", value=0.0, format="%.6f"
            )
            setting_values.append(value)
        sensor_values = []
        for start in range(0, 21, 3):
            cols = st.columns(3)
            for offset in range(3):
                idx = start + offset
                if idx < 21:
                    sensor_values.append(cols[offset].number_input(f"sensor_{idx+1}", value=0.0, format="%.6f"))
        submitted = st.form_submit_button("Estimate remaining useful life", type="primary")
    if submitted:
        row = {"engine_id": 1, "cycle": cycle}
        for index in range(len(setting_values)):
            row[f"setting_{index + 1}"] = setting_values[index]
        for index in range(len(sensor_values)):
            row[f"sensor_{index + 1}"] = sensor_values[index]
        prediction = max(0.0, float(model.predict(make_features(pd.DataFrame([row])))[0]))
        st.metric("Estimated remaining useful life", f"{prediction:.1f} cycles")
        if prediction < 20:
            st.error("Low estimated RUL: prioritize inspection and maintenance planning.")
        elif prediction < 50:
            st.warning("Reduced estimated RUL: monitor the engine and plan maintenance.")
        else:
            st.success("The estimate is above the demo's 50-cycle attention threshold.")
