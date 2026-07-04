"""
Traffic Demand Prediction - Model Development
==============================================
Run this in Jupyter: %run 02_Model_Development.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.config import DATA_DIR, MODELS_DIR, REPORTS_DIR
from src.data_preprocessing import DataPreprocessor, split_data_temporal
from src.feature_engineering import FeatureEngineer
from src.modeling.base_models import LightGBMModel, XGBoostModel
from src.modeling.ensemble import StackingEnsemble
from src.modeling.tuning import HyperparameterTuner
from src.modeling.feature_selection import FeatureSelector
from src.evaluation import (
    compute_metrics, plot_actual_vs_predicted, plot_residuals,
    plot_feature_importance, generate_report
)
from src.utils import logger

plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("viridis")
%matplotlib inline

# ─── 1. Load Data ────────────────────────────────────────────────
data_path = DATA_DIR / "traffic_dataset.csv"
if data_path.exists():
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
else:
    print("Generating dataset...")
    from data.build_dataset import build_dataset
    df = build_dataset(data_path)

print(f"Dataset: {df.shape}")

# ─── 2. Split Data ──────────────────────────────────────────────
train_df, test_df = split_data_temporal(df, test_size=0.2)
print(f"Train: {len(train_df):,}, Test: {len(test_df):,}")

# ─── 3. Feature Engineering ──────────────────────────────────────
fe = FeatureEngineer()
train_fe = fe.fit_transform(train_df)
test_fe = fe.transform(test_df)
print(f"Features after engineering: {len(fe.feature_names)}")

# ─── 4. Preprocess ──────────────────────────────────────────────
preprocessor = DataPreprocessor()
X_train, y_train = preprocessor.fit_transform(train_fe)
X_test, y_test = preprocessor.transform(test_fe)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# ─── 5. Feature Selection ───────────────────────────────────────
selector = FeatureSelector(top_n=min(40, X_train.shape[1]))
selected = selector.select_by_importance(X_train, y_train)
X_train_sel = selector.transform(X_train)
X_test_sel = selector.transform(X_test)
print(f"Selected {len(selected)} features")
print(f"Top 10: {selected[:10]}")

# ─── 6. LightGBM ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TRAINING LIGHTGBM")
print("=" * 60)

lgbm = LightGBMModel()
lgbm.fit(X_train_sel, y_train, eval_set=[(X_test_sel, y_test)])
lgbm_pred = lgbm.predict(X_test_sel)
lgbm_metrics = compute_metrics(y_test, lgbm_pred)
print(f"LightGBM: R²={lgbm_metrics['r2_score']}, RMSE={lgbm_metrics['rmse']}")

lgbm_imp = lgbm.get_feature_importance(top_n=15)
plot_feature_importance(lgbm_imp, "LightGBM")
plt.show()

# ─── 7. XGBoost ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TRAINING XGBOOST")
print("=" * 60)

xgb = XGBoostModel()
xgb.fit(X_train_sel, y_train, eval_set=[(X_test_sel, y_test)])
xgb_pred = xgb.predict(X_test_sel)
xgb_metrics = compute_metrics(y_test, xgb_pred)
print(f"XGBoost: R²={xgb_metrics['r2_score']}, RMSE={xgb_metrics['rmse']}")

xgb_imp = xgb.get_feature_importance(top_n=15)
plot_feature_importance(xgb_imp, "XGBoost")
plt.show()

# ─── 8. Stacking Ensemble ────────────────────────────────────────
print("\n" + "=" * 60)
print("TRAINING STACKING ENSEMBLE")
print("=" * 60)

ensemble = StackingEnsemble()
ensemble.fit(X_train_sel, y_train, eval_set=(X_test_sel, y_test))
ensemble_pred = ensemble.predict(X_test_sel)
ensemble_metrics = compute_metrics(y_test, ensemble_pred)
print(f"Stacking Ensemble: R²={ensemble_metrics['r2_score']}")
print(f"RMSE={ensemble_metrics['rmse']}, MAE={ensemble_metrics['mae']}")
print(f"MAPE={ensemble_metrics['mape']}%, SMAPE={ensemble_metrics['smape']}%")

# ─── 9. Visualizations ──────────────────────────────────────────
y_test_orig = preprocessor.inverse_transform_target(y_test)
ensemble_pred_orig = preprocessor.inverse_transform_target(ensemble_pred)

plot_actual_vs_predicted(y_test_orig, ensemble_pred_orig, "Stacking Ensemble")
plt.show()

plot_residuals(y_test_orig, ensemble_pred_orig, "Stacking Ensemble")
plt.show()

# ─── 10. Model Comparison ────────────────────────────────────────
comparison = pd.DataFrame({
    "Model": ["LightGBM", "XGBoost", "Stacking Ensemble"],
    "R² Score": [lgbm_metrics["r2_score"], xgb_metrics["r2_score"], ensemble_metrics["r2_score"]],
    "RMSE": [lgbm_metrics["rmse"], xgb_metrics["rmse"], ensemble_metrics["rmse"]],
    "MAE": [lgbm_metrics["mae"], xgb_metrics["mae"], ensemble_metrics["mae"]],
}).set_index("Model")

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(comparison)

fig, ax = plt.subplots(figsize=(10, 5))
comparison[["R² Score"]].plot(kind="bar", ax=ax, color=["#1a73e8", "#34a853", "#ea4335"])
ax.set_ylabel("R² Score")
ax.set_title("Model R² Score Comparison")
ax.set_ylim(0, 1)
ax.axhline(y=0.96, color="red", linestyle="--", label="Target: 0.96")
ax.legend()
plt.tight_layout()
plt.show()

# ─── 11. Save Models ────────────────────────────────────────────
MODELS_DIR.mkdir(parents=True, exist_ok=True)

import pickle
save_path = MODELS_DIR / "stacking_ensemble.pkl"
with open(save_path, "wb") as f:
    pickle.dump(ensemble, f)
print(f"\nModel saved to {save_path}")

pp_path = MODELS_DIR / "preprocessor.pkl"
with open(pp_path, "wb") as f:
    pickle.dump(preprocessor, f)
print(f"Preprocessor saved to {pp_path}")

scaler_path = MODELS_DIR / "target_scaler.pkl"
with open(scaler_path, "wb") as f:
    pickle.dump(preprocessor.target_scaler, f)
print(f"Target scaler saved to {scaler_path}")

# ─── 12. Report ─────────────────────────────────────────────────
generate_report(ensemble_metrics)
print("\nModel development complete!")
