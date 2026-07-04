import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
TIME_BASED_SPLIT_DATE = "2025-06-01"

N_LAGS = [1, 2, 3, 4, 6, 12]
ROLLING_WINDOWS = [3, 6, 12, 24]

LGBM_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
}

XGB_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 0,
}

STACKING_WEIGHTS = {"lightgbm": 0.55, "xgboost": 0.45}

TARGET = "traffic_demand"
FEATURE_GROUPS = {
    "time": ["hour", "day_of_week", "month", "minute", "is_weekend", "is_holiday"],
    "road": [
        "road_type",
        "num_lanes",
        "speed_limit",
        "traffic_signals",
        "nearby_intersections",
    ],
    "weather": [
        "temperature",
        "humidity",
        "rainfall",
        "weather_condition",
        "visibility",
        "wind_speed",
    ],
    "traffic_history": [
        "historical_avg_speed",
        "large_vehicles_count",
        "small_vehicles_count",
    ],
    "derived": [
        "congestion_index",
        "nearby_poi_density",
        "is_peak_hour",
        "rush_hour_score",
    ],
    "lag": [f"lag_{n}" for n in N_LAGS],
    "rolling": [f"rolling_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"rolling_std_{w}" for w in ROLLING_WINDOWS],
    "cyclical": [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ],
    "interaction": ["weather_x_hour", "weather_x_congestion", "hour_x_daytype"],
}
