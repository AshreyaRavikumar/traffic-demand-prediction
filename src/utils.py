import json
import logging
import pickle
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("traffic_demand")


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {path}")


def load_model(path: Path):
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded from {path}")
    return model


def save_metrics(metrics: dict, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {path}")


def load_metrics(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def create_time_features(timestamp_series: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(timestamp_series)
    return pd.DataFrame(
        {
            "hour": dt.dt.hour,
            "minute": dt.dt.minute,
            "day_of_week": dt.dt.dayofweek,
            "day_of_month": dt.dt.day,
            "month": dt.dt.month,
            "year": dt.dt.year,
            "is_weekend": (dt.dt.dayofweek >= 5).astype(int),
            "quarter": dt.dt.quarter,
            "day_of_year": dt.dt.dayofyear,
        }
    )


def cyclical_encode(values, max_val):
    sin = np.sin(2 * np.pi * values / max_val)
    cos = np.cos(2 * np.pi * values / max_val)
    return sin, cos


def ensure_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj
