import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
)
from src.utils import logger
from src.config import REPORTS_DIR

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("viridis")


def smape(y_true, y_pred):
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    denominator = np.where(denominator == 0, 1e-10, denominator)
    return np.mean(np.abs(y_true - y_pred) / denominator) * 100


def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return {
        "r2_score": float(round(r2_score(y_true, y_pred), 4)),
        "rmse": float(round(np.sqrt(mean_squared_error(y_true, y_pred)), 2)),
        "mae": float(round(mean_absolute_error(y_true, y_pred), 2)),
        "mape": float(round(mean_absolute_percentage_error(y_true, y_pred) * 100, 2)),
        "smape": float(round(smape(y_true, y_pred), 2)),
    }


def evaluate_model(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    logger.info(f"{model_name} Performance:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")
    return metrics, y_pred


def plot_actual_vs_predicted(y_true, y_pred, model_name="Model", save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, s=10)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot(
        [min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction"
    )
    ax.set_xlabel("Actual Traffic Demand", fontsize=12)
    ax.set_ylabel("Predicted Traffic Demand", fontsize=12)
    ax.set_title(f"{model_name}: Actual vs Predicted", fontsize=14)
    ax.legend()
    r2 = r2_score(y_true, y_pred)
    ax.text(
        0.05,
        0.95,
        f"$R^2 = {r2:.4f}$",
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {save_path}")
    plt.close(fig)
    return fig


def plot_residuals(y_true, y_pred, model_name="Model", save_path=None):
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.5, s=10)
    axes[0].axhline(y=0, color="r", linestyle="--", lw=2)
    axes[0].set_xlabel("Predicted Values", fontsize=12)
    axes[0].set_ylabel("Residuals", fontsize=12)
    axes[0].set_title(f"{model_name}: Residuals vs Predicted", fontsize=13)

    axes[1].hist(residuals, bins=50, edgecolor="black", alpha=0.7)
    axes[1].set_xlabel("Residual", fontsize=12)
    axes[1].set_ylabel("Frequency", fontsize=12)
    axes[1].set_title(f"{model_name}: Residual Distribution", fontsize=13)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_feature_importance(
    importance_df, model_name="Model", top_n=20, save_path=None
):
    df = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(range(len(df)), df["importance"].values, color="steelblue")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["feature"].values)
    ax.invert_yaxis()
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"{model_name}: Top {top_n} Feature Importance", fontsize=14)
    for bar, val in zip(bars, df["importance"].values):
        ax.text(
            bar.get_width() * 1.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}",
            va="center",
            fontsize=9,
        )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_correlation_heatmap(df, save_path=None):
    numeric_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=False,
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_traffic_over_time(df, segment_id=None, save_path=None):
    fig, ax = plt.subplots(figsize=(16, 5))
    if segment_id:
        plot_df = df[df["road_segment_id"] == segment_id].set_index("timestamp")
        title = f"Traffic Demand Over Time - {segment_id}"
    else:
        plot_df = df.groupby("timestamp")["traffic_demand"].mean()
        title = "Average Traffic Demand Over Time (All Segments)"
    ax.plot(
        plot_df.index,
        plot_df["traffic_demand"] if segment_id else plot_df.values,
        linewidth=0.8,
        color="steelblue",
    )
    ax.set_xlabel("Timestamp", fontsize=12)
    ax.set_ylabel("Traffic Demand (Vehicle Count)", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def generate_report(metrics, model_name="Stacking Ensemble", save_dir=None):
    if save_dir is None:
        save_dir = REPORTS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    summary = f"""
{"=" * 60}
  TRAFFIC DEMAND PREDICTION - MODEL PERFORMANCE REPORT
{"=" * 60}

Model: {model_name}
Date: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}

{"─" * 60}

PERFORMANCE METRICS:
{"─" * 60}
  R² Score  : {metrics.get("r2_score", "N/A")}
  RMSE      : {metrics.get("rmse", "N/A")}
  MAE       : {metrics.get("mae", "N/A")}
  MAPE (%)  : {metrics.get("mape", "N/A")}
  SMAPE (%) : {metrics.get("smape", "N/A")}

{"─" * 60}

MODEL ARCHITECTURE:
{"─" * 60}
  Base Models  : LightGBM (55%) + XGBoost (45%)
  Ensemble     : Stacking with Linear Regression meta-model
  CV Strategy  : Time Series Cross-Validation (Purged K-Fold)
  Tuning       : Optuna Bayesian Optimization

{"─" * 60}

FEATURE ENGINEERING:
{"─" * 60}
  - Time-based features (hour, day, month, weekend, holiday)
  - Peak hour indicators & rush hour score
  - Lag features (1, 2, 3, 4, 6, 12 steps)
  - Rolling statistics (mean/std, windows: 3, 6, 12, 24)
  - Exponential moving averages (short & long)
  - Cyclical encoding (hour, day of week, month)
  - Weather impact score
  - Road congestion score
  - Spatial density features
  - Event impact score
  - Interaction features (weather × hour, etc.)

{"=" * 60}
"""
    report_path = save_dir / "model_performance_report.txt"
    with open(report_path, "w") as f:
        f.write(summary)
    logger.info(f"Report saved to {report_path}")
    return summary
