import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend so script saves PNGs without pausing
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 400
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ==============================================================================
# 1. PATHS & SOLAR PV ARRAY CONSTANTS (DEFAULT ROOFTOP SYSTEM)
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"
OUT_DIR = ROOT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MERGED_PATH = PROC_DIR / "virtual_sensor_merged.csv"
MOTE_SUMMARY_PATH = PROC_DIR / "mote_summary.csv"
RAW_SAMPLE_PATH = PROC_DIR / "wsn_raw_sample.csv"
EDA_STATS_OUT = PROC_DIR / "eda_stats.json"

# Standard 10 m^2 rooftop PV array parameters (also configurable in Streamlit UI)
PANEL_AREA_M2 = 10.0          # Total panel area (m^2)
PANEL_EFFICIENCY = 0.19       # 19% nominal silicon PV efficiency
TEMP_COEFF_BETA = 0.004       # -0.4% efficiency drop per °C above 25°C
NOCT_C = 45.0                 # Nominal Operating Cell Temperature (°C)


def compute_solar_pv_physics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate PV cell temperature and theoretical electrical power output (kW)."""
    df = df.copy()
    # Cell temperature rises above ambient air temperature under sunlight
    df["pv_cell_temp_c"] = df["nrel_temp"] + ((NOCT_C - 20.0) / 800.0) * df["GHI"]

    # Temperature derating factor
    temp_factor = 1.0 - TEMP_COEFF_BETA * (df["pv_cell_temp_c"] - 25.0)

    # Power output in kW: P = (A * eta * GHI * temp_factor) / 1000
    df["pv_power_kw"] = (
        PANEL_AREA_M2 * PANEL_EFFICIENCY * df["GHI"] * temp_factor / 1000.0
    ).clip(lower=0.0)

    # Energy generated per 30-min (0.5 hr) interval in kWh
    df["pv_energy_kwh"] = df["pv_power_kw"] * 0.5
    return df


def run_scipy_statistics(df: pd.DataFrame) -> dict:
    """Compute Pearson & Spearman correlations against NREL GHI using SciPy."""
    features = [
        "wsn_light_mean",
        "wsn_light_max",
        "wsn_light_p90",
        "wsn_temp",
        "wsn_humidity",
        "nrel_temp",
        "nrel_humidity",
        "solar_zenith_angle",
    ]
    corr_results = {}
    for col in features:
        r_pearson, p_pearson = stats.pearsonr(df[col], df["GHI"])
        r_spearman, p_spearman = stats.spearmanr(df[col], df["GHI"])
        corr_results[col] = {
            "pearson_r": round(float(r_pearson), 4),
            "pearson_p": float(f"{p_pearson:.2e}"),
            "spearman_rho": round(float(r_spearman), 4),
            "spearman_p": float(f"{p_spearman:.2e}"),
        }

    summary = {
        "total_intervals": int(len(df)),
        "mean_ghi_wm2": round(float(df["GHI"].mean()), 2),
        "max_ghi_wm2": round(float(df["GHI"].max()), 2),
        "daytime_mean_ghi_wm2": round(float(df.loc[df["GHI"] > 0, "GHI"].mean()), 2),
        "peak_pv_power_kw": round(float(df["pv_power_kw"].max()), 3),
        "total_pv_energy_kwh": round(float(df["pv_energy_kwh"].sum()), 2),
        "avg_daily_energy_kwh": round(
            float(df["pv_energy_kwh"].sum() / (len(df) / 48.0)), 2
        ),
        "correlations_with_ghi": corr_results,
    }
    return summary


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = [
        "GHI",
        "DNI",
        "DHI",
        "pv_power_kw",
        "solar_zenith_angle",
        "nrel_temp",
        "nrel_humidity",
        "wsn_light_mean",
        "wsn_light_max",
        "wsn_temp",
        "wsn_humidity",
    ]
    corr = df[cols].corr()

    plt.figure(figsize=(11, 8.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        square=True,
    )
    plt.title(
        "Correlation Heatmap: NREL Solar Ground Truth vs. Berkeley WSN Telemetry",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_correlation_heatmap.png", dpi=400)
    plt.close()


def plot_diurnal_curve(df: pd.DataFrame) -> None:
    diurnal = (
        df.groupby("hour")
        .agg(
            GHI=("GHI", "mean"),
            wsn_light_mean=("wsn_light_mean", "mean"),
            wsn_light_max=("wsn_light_max", "mean"),
            pv_power_kw=("pv_power_kw", "mean"),
        )
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(11, 5.5))

    # Left axis: NREL GHI
    ax1.fill_between(
        diurnal["hour"], diurnal["GHI"], color="#f4a261", alpha=0.25
    )
    l1 = ax1.plot(
        diurnal["hour"],
        diurnal["GHI"],
        color="#e76f51",
        linewidth=2.5,
        label="NREL GHI (W/m²)",
    )
    ax1.set_xlabel("Hour of Day (Local Berkeley PST)", fontsize=11)
    ax1.set_ylabel("Solar Irradiance GHI (W/m²)", color="#e76f51", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#e76f51")
    ax1.set_xticks(range(0, 25, 2))
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Right axis: WSN Light (Lux)
    ax2 = ax1.twinx()
    l2 = ax2.plot(
        diurnal["hour"],
        diurnal["wsn_light_mean"],
        color="#2a9d8f",
        linewidth=2.2,
        linestyle="--",
        label="WSN Mean Light (Lux)",
    )
    l3 = ax2.plot(
        diurnal["hour"],
        diurnal["wsn_light_max"],
        color="#264653",
        linewidth=1.8,
        linestyle=":",
        label="WSN Max Light Across Motes (Lux)",
    )
    ax2.set_ylabel("WSN Light Intensity (Lux)", color="#264653", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#264653")

    # Combined legend
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True)

    plt.title(
        "Average 24-Hour Diurnal Cycle: Outdoor Solar Irradiance vs. Indoor WSN Light",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "diurnal_irradiance_curve.png", dpi=400)
    plt.close()


def plot_wsn_spatial_topology(mote_df: pd.DataFrame) -> None:
    valid_motes = mote_df.dropna(subset=["mean_light"]).copy()

    plt.figure(figsize=(11, 6.5))
    scatter = plt.scatter(
        valid_motes["x"],
        valid_motes["y"],
        c=valid_motes["mean_light"],
        s=np.clip(valid_motes["valid_readings"] / 150.0, 60, 450),
        cmap="YlOrRd",
        edgecolors="black",
        linewidth=0.8,
        alpha=0.9,
    )

    for _, row in valid_motes.iterrows():
        plt.annotate(
            str(int(row["moteid"])),
            (row["x"], row["y"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    cbar = plt.colorbar(scatter)
    cbar.set_label("Mean Light Intensity (Lux)", fontsize=10)
    plt.xlabel("Lab X Coordinate (meters)", fontsize=11)
    plt.ylabel("Lab Y Coordinate (meters)", fontsize=11)
    plt.title(
        "Intel Berkeley WSN Spatial Topology (54 Sensor Nodes)\n"
        "Color = Mean Light (Lux) | Bubble Size = Valid Packet Count",
        fontsize=12,
        fontweight="bold",
    )
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "wsn_spatial_topology.png", dpi=400)
    plt.close()


def plot_fault_comparison(raw_sample: pd.DataFrame) -> None:
    clean_sample = raw_sample[
        raw_sample["voltage"].between(2.4, 3.5)
        & raw_sample["temperature"].between(0.0, 50.0)
        & raw_sample["humidity"].between(0.0, 100.0)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Before Cleaning
    axes[0].scatter(
        raw_sample["voltage"],
        raw_sample["temperature"],
        alpha=0.35,
        s=15,
        color="#d62828",
    )
    axes[0].axvline(2.4, color="black", linestyle="--", label="2.4V Cutoff")
    axes[0].set_title("BEFORE Cleaning (Raw WSN Sample)", fontweight="bold")
    axes[0].set_xlabel("Battery Voltage (V)")
    axes[0].set_ylabel("Reported Temperature (°C)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # After Cleaning
    axes[1].scatter(
        clean_sample["voltage"],
        clean_sample["temperature"],
        alpha=0.35,
        s=15,
        color="#2a9d8f",
    )
    axes[1].set_title("AFTER Cleaning (Healthy Voltage >= 2.4V)", fontweight="bold")
    axes[1].set_xlabel("Battery Voltage (V)")
    axes[1].set_ylabel("Reported Temperature (°C)")
    axes[1].set_ylim(10, 40)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(
        "Hardware Fault Analysis: Low-Voltage ADC Saturation Anomaly (~122°C Spikes)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fault_voltage_vs_temp.png", dpi=400, bbox_inches="tight")
    plt.close()


def main():
    print("[1/4] Loading merged virtual sensor dataset...")
    df = pd.read_csv(MERGED_PATH, parse_dates=["timestamp"])
    mote_df = pd.read_csv(MOTE_SUMMARY_PATH)
    raw_sample = pd.read_csv(RAW_SAMPLE_PATH)

    print("[2/4] Computing Solar PV Physics (Cell Temp, Power kW, Energy kWh)...")
    df = compute_solar_pv_physics(df)
    df.to_csv(MERGED_PATH, index=False)  # Save enriched columns back to processed CSV

    print("[3/4] Running SciPy correlation & summary statistics...")
    eda_stats = run_scipy_statistics(df)
    with open(EDA_STATS_OUT, "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2)

    print("[4/4] Generating 4 high-resolution plots in outputs/...")
    plot_correlation_heatmap(df)
    plot_diurnal_curve(df)
    plot_wsn_spatial_topology(mote_df)
    plot_fault_comparison(raw_sample)

    print("\n" + "=" * 60)
    print("EDA & SOLAR PHYSICS ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Peak Solar Irradiance (GHI):  {eda_stats['max_ghi_wm2']} W/m²")
    print(f"Daytime Mean GHI:             {eda_stats['daytime_mean_ghi_wm2']} W/m²")
    print(f"Peak Rooftop PV Power (10m²): {eda_stats['peak_pv_power_kw']} kW")
    print(f"Avg Daily PV Energy Output:   {eda_stats['avg_daily_energy_kwh']} kWh/day")
    print("\nSciPy Correlations with NREL GHI:")
    for feat, vals in eda_stats["correlations_with_ghi"].items():
        print(
            f"  - {feat:<20} Pearson r = {vals['pearson_r']:+.4f} "
            f"(p={vals['pearson_p']:.1e}) | Spearman rho = {vals['spearman_rho']:+.4f}"
        )
    print("\nGenerated Plots in outputs/:")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()