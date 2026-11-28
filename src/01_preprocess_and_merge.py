import json
from pathlib import Path
import numpy as np
import pandas as pd

# ==============================================================================
# 1. PATH CONFIGURATION
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

NREL_PATH = RAW_DIR / "nrel_2004.csv"
WSN_PATH = RAW_DIR / "berkeley_wsn.txt"
LOCS_PATH = RAW_DIR / "mote_locs.txt"

MERGED_OUT = PROC_DIR / "virtual_sensor_merged.csv"
MOTE_SUMMARY_OUT = PROC_DIR / "mote_summary.csv"
RAW_SAMPLE_OUT = PROC_DIR / "wsn_raw_sample.csv"
REPORT_OUT = PROC_DIR / "cleaning_report.json"


def load_and_clean_nrel(path: Path) -> tuple[pd.DataFrame, dict]:
    print("[1/4] Loading NREL solar dataset...")
    # Skip first 2 site metadata rows; headers are on row 3
    df = pd.read_csv(path, skiprows=2)
    raw_rows = len(df)

    # Build local PST datetime index
    df["timestamp"] = pd.to_datetime(
        df[["Year", "Month", "Day", "Hour", "Minute"]]
    )

    # Standardize column names so they don't collide with WSN columns
    df = df.rename(
        columns={
            "Temperature": "nrel_temp",
            "Relative Humidity": "nrel_humidity",
            "Wind Speed": "wind_speed",
            "Solar Zenith Angle": "solar_zenith_angle",
        }
    )

    keep_cols = [
        "timestamp",
        "GHI",
        "DNI",
        "DHI",
        "nrel_temp",
        "nrel_humidity",
        "wind_speed",
        "solar_zenith_angle",
    ]
    df = df[keep_cols].copy()

    # Validate physical bounds
    for col in ["GHI", "DNI", "DHI"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)

    df = df.dropna().sort_values("timestamp").reset_index(drop=True)

    stats = {
        "nrel_raw_rows_full_year": int(raw_rows),
        "nrel_clean_rows_full_year": int(len(df)),
    }
    return df, stats


def load_and_clean_wsn(path: Path, locs_path: Path) -> tuple[pd.DataFrame, dict]:
    print("[2/4] Loading Intel Berkeley WSN dataset (~150 MB, ~5-15 sec)...")
    cols = [
        "date",
        "time",
        "epoch",
        "moteid",
        "temperature",
        "humidity",
        "light",
        "voltage",
    ]
    df = pd.read_csv(
        path,
        sep=r"\s+",
        names=cols,
        on_bad_lines="skip",
        low_memory=False,
    )
    raw_rows = len(df)

    # Ensure numeric types
    num_cols = ["epoch", "moteid", "temperature", "humidity", "light", "voltage"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Save a small raw sample (5,000 rows) BEFORE filtering for Before/After plots
    sample_df = df[["temperature", "humidity", "light", "voltage"]].dropna()
    if len(sample_df) > 5000:
        sample_df = sample_df.sample(n=5000, random_state=42)
    sample_df.to_csv(RAW_SAMPLE_OUT, index=False)

    # Parse timestamps (handles variable fractional seconds)
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="mixed",
        errors="coerce",
    )

    # Track specific fault categories for the viva cleaning report
    missing_any = df[["timestamp"] + num_cols].isna().any(axis=1)
    bad_mote = ~df["moteid"].between(1, 54)
    low_voltage = ~df["voltage"].between(2.4, 3.5)
    bad_temp = ~df["temperature"].between(0.0, 50.0)
    bad_humidity = ~df["humidity"].between(0.0, 100.0)
    bad_light = df["light"] < 0

    valid_mask = ~(
        missing_any | bad_mote | low_voltage | bad_temp | bad_humidity | bad_light
    )
    clean_df = df.loc[valid_mask].copy()
    clean_df["moteid"] = clean_df["moteid"].astype(int)

    # Sort chronologically (fixes out-of-order raw logs)
    clean_df = clean_df.sort_values("timestamp").reset_index(drop=True)

    # Save per-mote spatial summary merged with mote_locs.txt
    locs = pd.read_csv(locs_path, sep=r"\s+", names=["moteid", "x", "y"])
    mote_stats = (
        clean_df.groupby("moteid")
        .agg(
            mean_temp=("temperature", "mean"),
            mean_humidity=("humidity", "mean"),
            mean_light=("light", "mean"),
            max_light=("light", "max"),
            mean_voltage=("voltage", "mean"),
            valid_readings=("epoch", "count"),
        )
        .reset_index()
    )
    mote_summary = pd.merge(locs, mote_stats, on="moteid", how="left")
    mote_summary.to_csv(MOTE_SUMMARY_OUT, index=False)

    # Resample 31-second telemetry to 30-minute intervals to match NREL
    print("[3/4] Resampling clean WSN data from 31-sec to 30-min intervals...")
    wsn_30min = (
        clean_df.set_index("timestamp")
        .resample("30min")
        .agg(
            wsn_temp=("temperature", "mean"),
            wsn_humidity=("humidity", "mean"),
            wsn_light_mean=("light", "mean"),
            wsn_light_max=("light", "max"),
            wsn_light_p90=("light", lambda s: np.percentile(s, 90) if len(s) else np.nan),
            wsn_voltage=("voltage", "mean"),
            active_motes=("moteid", "nunique"),
            packet_count=("epoch", "count"),
        )
        .reset_index()
    )

    stats = {
        "wsn_raw_rows": int(raw_rows),
        "wsn_clean_rows": int(len(clean_df)),
        "wsn_removed_rows": int(raw_rows - len(clean_df)),
        "wsn_removed_pct": round(100.0 * (raw_rows - len(clean_df)) / raw_rows, 2),
        "fault_breakdown": {
            "missing_or_corrupt_fields": int(missing_any.sum()),
            "invalid_moteid_outside_1_54": int(bad_mote.sum()),
            "low_or_abnormal_voltage": int(low_voltage.sum()),
            "extreme_temp_outside_0_50C": int(bad_temp.sum()),
            "invalid_humidity_outside_0_100": int(bad_humidity.sum()),
            "negative_light": int(bad_light.sum()),
        },
        "wsn_start": str(clean_df["timestamp"].min()),
        "wsn_end": str(clean_df["timestamp"].max()),
        "wsn_30min_buckets": int(len(wsn_30min)),
    }
    return wsn_30min, stats


def merge_virtual_sensor(
    nrel_df: pd.DataFrame, wsn_30min: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    print("[4/4] Performing Left Join (NREL + WSN) and handling minor gaps...")
    start_ts = wsn_30min["timestamp"].min()
    end_ts = wsn_30min["timestamp"].max()

    # Slice NREL to the exact overlapping 2004 Berkeley window
    nrel_window = nrel_df[
        (nrel_df["timestamp"] >= start_ts) & (nrel_df["timestamp"] <= end_ts)
    ].copy()

    # LEFT JOIN: NREL (Left) + WSN (Right) on 30-min timestamp
    merged = pd.merge(nrel_window, wsn_30min, on="timestamp", how="left")

    wsn_cols = [
        "wsn_temp",
        "wsn_humidity",
        "wsn_light_mean",
        "wsn_light_max",
        "wsn_light_p90",
        "wsn_voltage",
        "active_motes",
        "packet_count",
    ]

    missing_before_interp = int(merged["wsn_light_mean"].isna().sum())

    # Interpolate short gaps (up to 4 intervals = 2 hours)
    merged = merged.set_index("timestamp")
    merged[wsn_cols] = merged[wsn_cols].interpolate(method="time", limit=4)
    merged = merged.reset_index()

    missing_after_interp = int(merged["wsn_light_mean"].isna().sum())
    interpolated_rows = missing_before_interp - missing_after_interp

    # Drop remaining unrecoverable multi-hour/day sensor outages
    merged = merged.dropna(subset=["wsn_light_mean", "wsn_temp", "wsn_humidity"]).copy()

    # Add convenient calendar/time columns for EDA & ML
    merged["hour"] = merged["timestamp"].dt.hour + merged["timestamp"].dt.minute / 60.0
    merged["day_of_year"] = merged["timestamp"].dt.dayofyear
    merged["is_daytime"] = (merged["solar_zenith_angle"] < 90.0).astype(int)

    merged.to_csv(MERGED_OUT, index=False)

    stats = {
        "nrel_window_rows": int(len(nrel_window)),
        "missing_wsn_intervals_before_interp": missing_before_interp,
        "interpolated_short_gaps": int(interpolated_rows),
        "dropped_long_outage_intervals": missing_after_interp,
        "final_merged_rows": int(len(merged)),
        "final_date_range": f"{merged['timestamp'].min()} to {merged['timestamp'].max()}",
    }
    return merged, stats


def main():
    nrel_df, nrel_stats = load_and_clean_nrel(NREL_PATH)
    wsn_30min, wsn_stats = load_and_clean_wsn(WSN_PATH, LOCS_PATH)
    merged_df, merge_stats = merge_virtual_sensor(nrel_df, wsn_30min)

    report = {
        "nrel": nrel_stats,
        "wsn": wsn_stats,
        "merge": merge_stats,
    }
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("VIRTUAL SENSOR PREPROCESSING & MERGE COMPLETE")
    print("=" * 60)
    print(f"WSN Raw Rows:        {wsn_stats['wsn_raw_rows']:,}")
    print(f"WSN Clean Rows:      {wsn_stats['wsn_clean_rows']:,}")
    print(f"WSN Faults Removed:  {wsn_stats['wsn_removed_rows']:,} ({wsn_stats['wsn_removed_pct']}%)")
    print(f"NREL Window Rows:    {merge_stats['nrel_window_rows']:,}")
    print(f"Interpolated Gaps:   {merge_stats['interpolated_short_gaps']:,}")
    print(f"Final Merged Rows:   {merge_stats['final_merged_rows']:,}")
    print(f"Date Range:          {merge_stats['final_date_range']}")
    print("\nSaved files:")
    print(f"  - {MERGED_OUT}")
    print(f"  - {MOTE_SUMMARY_OUT}")
    print(f"  - {RAW_SAMPLE_OUT}")
    print(f"  - {REPORT_OUT}")
    print("\nFirst 5 rows of merged dataset (key columns):")
    preview_cols = [
        "timestamp",
        "GHI",
        "nrel_temp",
        "wsn_light_mean",
        "wsn_light_max",
        "wsn_temp",
        "wsn_voltage",
        "active_motes",
    ]
    print(merged_df[preview_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()