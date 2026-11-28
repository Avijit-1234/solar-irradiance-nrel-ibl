import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Virtual Solar Irradiance Sensor", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"


@st.cache_data
def load_artifacts():
    merged = pd.read_csv(PROC / "virtual_sensor_merged.csv", parse_dates=["timestamp"])
    clean_rep = json.loads((PROC / "cleaning_report.json").read_text(encoding="utf-8"))
    eda_stats = json.loads((PROC / "eda_stats.json").read_text(encoding="utf-8"))
    metrics = json.loads((MODELS / "model_metrics.json").read_text(encoding="utf-8"))
    return merged, clean_rep, eda_stats, metrics


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "solar_rf_model.joblib")


merged, clean_rep, eda_stats, metrics = load_artifacts()
bundle = load_model()
rf_model, feature_cols = bundle["model"], bundle["features"]

st.title("Virtual Solar Irradiance Sensor & PV Analytics")
st.caption("EC105203EC (DAP) | Group: 12, 14, 15, 98 | NREL NSRDB (Berkeley, 2004) + Intel Berkeley WSN")

t1, t2, t3, t4 = st.tabs(
    ["Data Pipeline", "EDA & WSN Map", "Model Performance", "Live Simulator"]
)

# --- TAB 1: DATA PIPELINE ---
with t1:
    wsn, mrg = clean_rep["wsn"], clean_rep["merge"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw WSN Packets", f"{wsn['wsn_raw_rows']:,}")
    c2.metric("Clean WSN Packets", f"{wsn['wsn_clean_rows']:,}")
    c3.metric("Faults Removed", f"{wsn['wsn_removed_pct']}%", f"-{wsn['wsn_removed_rows']:,}")
    c4.metric("Merged 30-Min Rows", f"{mrg['final_merged_rows']:,}")

    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("WSN Fault Breakdown")
        fault_df = pd.DataFrame(
            [{"Category": k.replace("_", " ").title(), "Packets": v} for k, v in wsn["fault_breakdown"].items()]
        )
        st.dataframe(fault_df, hide_index=True)
        st.caption(f"Merged window: {mrg['final_date_range']} ({mrg['interpolated_short_gaps']} short gaps interpolated).")
    with right:
        st.subheader("Low-Voltage ADC Saturation Proof")
        st.image(str(OUT / "fault_voltage_vs_temp.png"))

    st.subheader("Merged Dataset Preview")
    cols = ["timestamp", "GHI", "DNI", "DHI", "pv_power_kw", "wsn_light_mean", "wsn_temp", "wsn_humidity", "wsn_voltage"]
    st.dataframe(merged[cols].head(30), hide_index=True)

# --- TAB 2: EDA & WSN MAP ---
with t2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak NREL GHI", f"{eda_stats['max_ghi_wm2']} W/m²")
    c2.metric("Daytime Mean GHI", f"{eda_stats['daytime_mean_ghi_wm2']} W/m²")
    c3.metric("Peak PV Power (10 m²)", f"{eda_stats['peak_pv_power_kw']} kW")
    c4.metric("Avg Daily Energy", f"{eda_stats['avg_daily_energy_kwh']} kWh/day")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("24-Hour Diurnal Alignment")
        st.image(str(OUT / "diurnal_irradiance_curve.png"))
        st.subheader("Correlation Heatmap")
        st.image(str(OUT / "eda_correlation_heatmap.png"))
    with col_b:
        st.subheader("54-Node WSN Spatial Topology")
        st.image(str(OUT / "wsn_spatial_topology.png"))
        st.subheader("SciPy Correlations with GHI")
        corr_df = pd.DataFrame(
            [
                {"Feature": k, "Pearson r": v["pearson_r"], "Spearman rho": v["spearman_rho"], "p-value": f"{v['pearson_p']:.1e}"}
                for k, v in eda_stats["correlations_with_ghi"].items()
            ]
        )
        st.dataframe(corr_df, hide_index=True)

# --- TAB 3: MODEL PERFORMANCE ---
with t3:
    lr, rf = metrics["linear_regression"], metrics["random_forest"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Random Forest R²", f"{rf['r2']:.4f}", f"+{rf['r2'] - lr['r2']:.4f} vs Linear")
    c2.metric("Random Forest MAE", f"{rf['mae_wm2']} W/m²", f"-{lr['mae_wm2'] - rf['mae_wm2']:.2f}", delta_color="inverse")
    c3.metric("Random Forest RMSE", f"{rf['rmse_wm2']} W/m²", f"-{lr['rmse_wm2'] - rf['rmse_wm2']:.2f}", delta_color="inverse")
    c4.metric("Train / Test Rows", f"{metrics['train_samples']} / {metrics['test_samples']}")

    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        st.subheader("Actual vs. Predicted GHI (Test Set)")
        st.image(str(OUT / "actual_vs_predicted_ghi.png"))
    with col_b:
        st.subheader("Feature Importance")
        st.image(str(OUT / "feature_importance.png"))

# --- TAB 4: LIVE SIMULATOR ---
with t4:
    left, right = st.columns([1, 1.2])
    with left:
        st.subheader("Simulated WSN & PV Inputs")
        light = st.slider("WSN Mean Light (Lux)", 0.0, 1200.0, 480.0, 10.0)
        temp = st.slider("WSN Temperature (°C)", 14.0, 35.0, 22.5, 0.5)
        hum = st.slider("WSN Humidity (%)", 15.0, 75.0, 38.0, 1.0)
        hour = st.slider("Local Time of Day (Hour)", 0.0, 23.5, 12.5, 0.5)
        volt = st.slider("Node Battery Voltage (V)", 1.80, 3.00, 2.70, 0.05)
        area = st.slider("PV Panel Area (m²)", 2.0, 50.0, 10.0, 1.0)
        eff = st.slider("Panel Efficiency (%)", 10.0, 25.0, 19.0, 0.5)

    X = pd.DataFrame(
        [[light, temp, hum, np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)]],
        columns=feature_cols,
    )
    ghi = float(np.clip(rf_model.predict(X)[0], 0.0, None))
    t_cell = temp + ((45.0 - 20.0) / 800.0) * ghi
    pv_kw = max(0.0, area * (eff / 100.0) * ghi * (1.0 - 0.004 * (t_cell - 25.0)) / 1000.0)

    with right:
        st.subheader("Virtual Sensor Output")
        if volt >= 2.40:
            st.success(f"Sensor Status: Healthy (Voltage = {volt:.2f}V >= 2.40V)")
        else:
            st.error(f"Hardware Fault Alert: Low Battery ({volt:.2f}V < 2.40V) — ADC drift risk.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted GHI", f"{ghi:.1f} W/m²")
        m2.metric("Estimated PV Output", f"{pv_kw:.3f} kW")
        m3.metric("PV Cell Temp", f"{t_cell:.1f} °C")

        st.write(f"Irradiance Intensity ({ghi:.0f} / 1000 W/m²)")
        st.progress(min(int(ghi / 10), 100))
        st.caption("Hardware-agnostic pipeline: live CSV telemetry from a Raspberry Pi Pico maps onto these exact inputs.")