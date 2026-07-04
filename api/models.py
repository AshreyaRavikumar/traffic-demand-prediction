import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import logger, load_model
from src.config import MODELS_DIR, ROLLING_WINDOWS, N_LAGS
from src.feature_engineering import FeatureEngineer


TARGET_SCALER_PATH = MODELS_DIR / "target_scaler.pkl"

HOLIDAY_DATES = {
    "07-04": "Independence Day",
    "12-25": "Christmas Day",
    "12-31": "New Year's Eve",
    "01-01": "New Year's Day",
    "01-15": "MLK Day",
    "02-14": "Valentine's Day",
    "02-19": "Presidents' Day",
    "03-17": "St. Patrick's Day",
    "05-27": "Memorial Day",
    "06-19": "Juneteenth",
    "09-02": "Labor Day",
    "09-04": "Labor Day",
    "10-31": "Halloween",
    "11-23": "Thanksgiving",
    "11-28": "Thanksgiving",
    "11-24": "Black Friday",
    "11-29": "Black Friday",
    "12-24": "Christmas Eve",
}


def _is_known_holiday(ts_str):
    if not ts_str:
        return False
    parts = ts_str.split(" ")[0].split("-")
    if len(parts) >= 2:
        mmdd = f"{parts[1]}-{parts[2]}"
        return mmdd in HOLIDAY_DATES
    return False


class TrafficPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_engineer = FeatureEngineer()
        self.target_scaler = None
        self._load_resources()

    def _load_resources(self):
        model_path = MODELS_DIR / "stacking_ensemble.pkl"
        preprocessor_path = MODELS_DIR / "preprocessor.pkl"

        if model_path.exists():
            self.model = load_model(model_path)
            logger.info("Loaded stacking ensemble model")
        else:
            logger.warning(
                f"Model not found at {model_path}. Using fallback prediction."
            )

        if preprocessor_path.exists():
            with open(preprocessor_path, "rb") as f:
                self.preprocessor = pickle.load(f)
            logger.info("Loaded preprocessor")

        if TARGET_SCALER_PATH.exists():
            with open(TARGET_SCALER_PATH, "rb") as f:
                self.target_scaler = pickle.load(f)
            logger.info("Loaded target scaler")

    def _get_default_road_data(self, segment_id):
        defaults = {
            "road_type": "arterial",
            "num_lanes": 3,
            "speed_limit": 40,
            "traffic_signals": 3,
            "nearby_intersections": 5,
            "nearby_poi_density": 0.5,
            "latitude": 40.7128,
            "longitude": -74.0060,
        }

        road_segments_path = (
            Path(__file__).resolve().parent.parent / "data" / "road_segments.csv"
        )
        if road_segments_path.exists():
            road_df = pd.read_csv(road_segments_path)
            seg_row = road_df[road_df["road_segment_id"] == segment_id]
            if not seg_row.empty:
                for col in defaults:
                    if col in seg_row.columns:
                        defaults[col] = seg_row.iloc[0][col]

        return defaults

    def predict(self, features: dict) -> dict:
        road_data = self._get_default_road_data(
            features.get("road_segment_id", "SEG_0000")
        )
        df = self._build_prediction_row(features, road_data)

        if self.model is not None and self.preprocessor is not None:
            df_engineered = self.feature_engineer.transform(df)
            X = self.preprocessor.transform(df_engineered)

            required_cols = getattr(self.model, "feature_names_in_", None)
            if required_cols is not None:
                missing = set(required_cols) - set(X.columns)
                if missing:
                    for col in missing:
                        X[col] = 0
                X = X[required_cols]

            pred_scaled = self.model.predict(X)
            if self.target_scaler:
                pred = self.target_scaler.inverse_transform(
                    pred_scaled.reshape(-1, 1)
                ).flatten()[0]
            else:
                pred = pred_scaled[0]
        else:
            pred = self._fallback_predict(features, road_data)

        pred = int(round(max(0, pred)))
        congestion = self._get_congestion_level(pred, road_data)
        confidence = self._get_confidence(pred, features)

        return {
            "prediction": pred,
            "congestion_level": congestion,
            "confidence_score": confidence,
            "segment_id": features.get("road_segment_id", "SEG_0000"),
            "timestamp": features.get("timestamp", ""),
        }

    def batch_predict(self, requests: list) -> list:
        return [self.predict(req) for req in requests]

    def _build_prediction_row(self, features: dict, road_data: dict):
        ts = pd.Timestamp(
            features.get("timestamp", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        ts_str = ts.strftime("%Y-%m-%d")
        event_holiday = features.get("event_holiday", "")
        is_holiday = features.get(
            "is_holiday", 1 if (event_holiday or _is_known_holiday(ts_str)) else 0
        )

        row = {
            "road_segment_id": features.get("road_segment_id", "SEG_0000"),
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "road_type": road_data["road_type"],
            "num_lanes": road_data["num_lanes"],
            "speed_limit": road_data["speed_limit"],
            "traffic_signals": road_data["traffic_signals"],
            "nearby_intersections": road_data["nearby_intersections"],
            "nearby_poi_density": road_data["nearby_poi_density"],
            "temperature": features.get("temperature", 70),
            "humidity": features.get("humidity", 50),
            "rainfall": features.get("rainfall", 0),
            "weather_condition": features.get("weather_condition", "clear"),
            "visibility": features.get("visibility", 10),
            "wind_speed": features.get("wind_speed", 5),
            "event_holiday": event_holiday,
            "is_holiday": is_holiday,
            "is_weekend": int(ts.dayofweek >= 5),
            "day_of_week": ts.dayofweek,
            "hour": ts.hour,
            "minute": ts.minute,
            "congestion_index": features.get("congestion_index", 0.3),
        }

        df = pd.DataFrame([row])

        for n in N_LAGS:
            df[f"lag_{n}"] = 0
        for w in ROLLING_WINDOWS:
            df[f"rolling_mean_{w}"] = 0
            df[f"rolling_std_{w}"] = 0
        df["ema_short"] = 0
        df["ema_long"] = 0
        df["is_peak_hour"] = int((7 <= ts.hour <= 9) or (16 <= ts.hour <= 18))
        df["rush_hour_score"] = 0.0
        if 7 <= ts.hour <= 9:
            df["rush_hour_score"] = 1.0 - abs(ts.hour - 8) / 2
        elif 16 <= ts.hour <= 18:
            df["rush_hour_score"] = 1.0 - abs(ts.hour - 17) / 2

        return df

    def _fallback_predict(self, features: dict, road_data: dict) -> float:
        ts = pd.Timestamp(features.get("timestamp", pd.Timestamp.now()))
        hour = ts.hour
        is_weekend = ts.dayofweek >= 5

        base = 50
        if not is_weekend:
            if 7 <= hour <= 9:
                base = 200
            elif 16 <= hour <= 18:
                base = 220
            elif 10 <= hour <= 15:
                base = 120
            else:
                base = 40
        else:
            if 10 <= hour <= 20:
                base = 90
            else:
                base = 30

        lane_factor = road_data.get("num_lanes", 3) * 30
        return base + lane_factor

    def _get_congestion_level(self, demand: int, road_data: dict) -> str:
        capacity = (
            road_data.get("num_lanes", 3) * 30 + road_data.get("speed_limit", 40) * 0.5
        )
        ratio = demand / max(capacity, 1)
        if ratio < 0.4:
            return "low"
        elif ratio < 0.6:
            return "moderate"
        elif ratio < 0.8:
            return "high"
        return "severe"

    def _get_confidence(self, pred: int, features: dict) -> float:
        hour = (
            pd.Timestamp(features.get("timestamp", "")).hour
            if features.get("timestamp")
            else 12
        )
        base_confidence = 0.92
        if 0 <= hour < 5:
            base_confidence -= 0.05
        if features.get("weather_condition") in ["stormy", "snowy"]:
            base_confidence -= 0.08
        elif features.get("weather_condition") == "foggy":
            base_confidence -= 0.05
        return round(max(0.75, min(0.99, base_confidence)), 4)
