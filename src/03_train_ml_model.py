import json
from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 400
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. PATHS & FEATURE CONFIGURATION
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUT_DIR = ROOT_DIR / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MERGED_PATH = PROC_DIR / "virtual_sensor_merged.csv"
MODEL_OUT = MODELS_DIR / "solar_rf_model.joblib"
METRICS_OUT = MODELS_DIR / "model_metrics.json"
TEST_PREDS_OUT = PROC_DIR / "test_predictions.csv"

FEATURE_COLS = [
    "wsn_light_mean",
    "wsn_temp",
    "wsn_humidity",
    "hour_sin",
    "hour_cos",
]
TARGET_COL = "GHI"


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode 24-hour clock cyclically so 23:30 is adjacent to 00:00."""
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    return df


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute standard regression metrics with non-negative physical clamping."""
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    return {
        "r2": round(float(r2_score(y_true, y_pred_clipped)), 4),
        "mae_wm2": round(float(mean_absolute_error(y_true, y_pred_clipped)), 2),
        "rmse_wm2": round(float(root_mean_squared_error(y_true, y_pred_clipped)), 2),
    }


def plot_actual_vs_predicted(
    y_test: np.ndarray,
    pred_lr: np.ndarray,
    pred_rf: np.ndarray,
    m_lr: dict,
    m_rf: dict,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)
    max_val = max(float(y_test.max()), float(pred_rf.max())) * 1.05

    # Panel 1: Linear Regression
    axes[0].scatter(y_test, np.clip(pred_lr, 0, None), alpha=0.55, s=25, color="#457b9d")
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
    axes[0].set_title(
        f"Linear Regression (Baseline)\nR² = {m_lr['r2']} | MAE = {m_lr['mae_wm2']} W/m²",
        fontweight="bold",
    )
    axes[0].set_xlabel("Actual NREL GHI (W/m²)")
    axes[0].set_ylabel("Predicted Virtual Sensor GHI (W/m²)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Random Forest Regressor
    axes[1].scatter(y_test, np.clip(pred_rf, 0, None), alpha=0.55, s=25, color="#2a9d8f")
    axes[1].plot([0, max_val], [0, max_val], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
    axes[1].set_title(
        f"Random Forest Regressor (Virtual Sensor)\nR² = {m_rf['r2']} | MAE = {m_rf['mae_wm2']} W/m²",
        fontweight="bold",
    )
    axes[1].set_xlabel("Actual NREL GHI (W/m²)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(
        "Virtual Solar Sensor Calibration: Actual NREL vs. Predicted GHI (Test Set)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "actual_vs_predicted_ghi.png", dpi=400, bbox_inches="tight")
    plt.close()


def plot_feature_importance(model: RandomForestRegressor, feature_names: list[str]) -> None:
    importances = model.feature_importances_
    order = np.argsort(importances)

    label_map = {
        "wsn_light_mean": "WSN Mean Light (Lux)",
        "wsn_temp": "WSN Indoor Temp (°C)",
        "wsn_humidity": "WSN Indoor Humidity (%)",
        "hour_sin": "Time of Day (sin)",
        "hour_cos": "Time of Day (cos)",
    }
    labels = [label_map.get(feature_names[i], feature_names[i]) for i in order]

    plt.figure(figsize=(8.5, 4.8))
    bars = plt.barh(labels, importances[order], color="#e76f51", edgecolor="black", alpha=0.88)
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9.5)

    plt.xlim(0, max(importances) * 1.18)
    plt.xlabel("Relative Feature Importance (Gini Reduction)")
    plt.title("Random Forest Feature Importance for Virtual Solar Sensing", fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_importance.png", dpi=400)
    plt.close()


def main():
    print("[1/4] Loading merged dataset and engineering cyclical time features...")
    df = pd.read_csv(MERGED_PATH, parse_dates=["timestamp"])
    df = add_cyclical_time_features(df)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.20, random_state=42
    )

    print(f"[2/4] Training models on {len(X_train)} rows (testing on {len(X_test)} rows)...")

    # Model 1: Scaled Linear Regression Baseline
    lr_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    lr_model.fit(X_train, y_train)
    pred_lr = np.clip(lr_model.predict(X_test), 0.0, None)
    metrics_lr = evaluate_predictions(y_test, pred_lr)

    # Model 2: Random Forest Regressor (Non-Linear Virtual Sensor)
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    pred_rf = np.clip(rf_model.predict(X_test), 0.0, None)
    metrics_rf = evaluate_predictions(y_test, pred_rf)

    print("[3/4] Saving trained model, metrics, and test predictions...")
    model_bundle = {
        "model": rf_model,
        "features": FEATURE_COLS,
        "target": TARGET_COL,
    }
    joblib.dump(model_bundle, MODEL_OUT)

    metrics_payload = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "features": FEATURE_COLS,
        "linear_regression": metrics_lr,
        "random_forest": metrics_rf,
        "feature_importance": {
            feat: round(float(imp), 4)
            for feat, imp in zip(FEATURE_COLS, rf_model.feature_importances_)
        },
    }
    with open(METRICS_OUT, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    test_df = df.loc[idx_test, ["timestamp", "hour", "GHI", "wsn_light_mean", "wsn_temp", "wsn_humidity"]].copy()
    test_df["pred_ghi_lr"] = np.round(pred_lr, 2)
    test_df["pred_ghi_rf"] = np.round(pred_rf, 2)
    test_df = test_df.sort_values("timestamp")
    test_df.to_csv(TEST_PREDS_OUT, index=False)

    print("[4/4] Generating evaluation plots in outputs/...")
    plot_actual_vs_predicted(y_test, pred_lr, pred_rf, metrics_lr, metrics_rf)
    plot_feature_importance(rf_model, FEATURE_COLS)

    print("\n" + "=" * 60)
    print("VIRTUAL SENSOR ML TRAINING & EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Linear Regression -> R²: {metrics_lr['r2']:.4f} | MAE: {metrics_lr['mae_wm2']} W/m² | RMSE: {metrics_lr['rmse_wm2']} W/m²")
    print(f"Random Forest     -> R²: {metrics_rf['r2']:.4f} | MAE: {metrics_rf['mae_wm2']} W/m² | RMSE: {metrics_rf['rmse_wm2']} W/m²")
    print("\nFeature Importances (Random Forest):")
    for feat, imp in sorted(metrics_payload["feature_importance"].items(), key=lambda x: x[1], reverse=True):
        print(f"  - {feat:<18} {imp:.4f}")
    print(f"\nSaved Model:   {MODEL_OUT}")
    print(f"Saved Metrics: {METRICS_OUT}")


if __name__ == "__main__":
    main()