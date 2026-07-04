import numpy as np
import pandas as pd
from src.config import N_LAGS, ROLLING_WINDOWS
from src.utils import logger, cyclical_encode


HAS_TARGET = "traffic_demand"


class FeatureEngineer:
    def __init__(self):
        self.fitted = False
        self.feature_names = []

    def fit(self, df: pd.DataFrame):
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame):
        if not self.fitted:
            self.fit(df)

        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["road_segment_id", "timestamp"]).reset_index(drop=True)

        df = self._add_peak_hour_features(df)
        df = self._add_cyclical_features(df)
        df = self._add_weather_score(df)
        df = self._add_spatial_features(df)
        df = self._add_event_impact_score(df)

        if HAS_TARGET in df.columns:
            df = self._add_lag_features(df)
            df = self._add_rolling_features(df)
            df = self._add_ema_features(df)
            df = self._add_congestion_score(df)

        df = self._add_interaction_features(df)

        self.feature_names = [
            col
            for col in df.columns
            if col not in ["timestamp", "road_segment_id", "traffic_demand"]
        ]

        return df

    def fit_transform(self, df: pd.DataFrame):
        self.fit(df)
        return self.transform(df)

    def _add_peak_hour_features(self, df):
        df["is_peak_hour"] = (
            (df["hour"] >= 7) & (df["hour"] <= 9)
            | (df["hour"] >= 16) & (df["hour"] <= 18)
        ).astype(int)

        df["rush_hour_score"] = 0.0
        morning_peak = (df["hour"] >= 7) & (df["hour"] <= 9)
        evening_peak = (df["hour"] >= 16) & (df["hour"] <= 18)
        df.loc[morning_peak, "rush_hour_score"] = (
            1.0 - abs(df.loc[morning_peak, "hour"] - 8) / 2
        )
        df.loc[evening_peak, "rush_hour_score"] = (
            1.0 - abs(df.loc[evening_peak, "hour"] - 17) / 2
        )
        df.loc[~morning_peak & ~evening_peak, "rush_hour_score"] = 0.0
        return df

    def _add_lag_features(self, df):
        for n in N_LAGS:
            col = f"lag_{n}"
            if col in df.columns:
                continue
            df[col] = df.groupby("road_segment_id")["traffic_demand"].shift(n)
        existing = [c for c in [f"lag_{n}" for n in N_LAGS] if c in df.columns]
        missing_cols = [c for c in [f"lag_{n}" for n in N_LAGS] if c not in df.columns]
        if missing_cols:
            df = df.dropna(subset=missing_cols).reset_index(drop=True)
        return df

    def _add_rolling_features(self, df):
        for w in ROLLING_WINDOWS:
            mean_col = f"rolling_mean_{w}"
            std_col = f"rolling_std_{w}"
            if mean_col in df.columns and std_col in df.columns:
                continue
            df[mean_col] = df.groupby("road_segment_id")["traffic_demand"].transform(
                lambda x: x.shift(1).rolling(window=w, min_periods=1).mean()
            )
            df[std_col] = (
                df.groupby("road_segment_id")["traffic_demand"]
                .transform(lambda x: x.shift(1).rolling(window=w, min_periods=1).std())
                .fillna(0)
            )
        return df

    def _add_ema_features(self, df):
        if "ema_short" in df.columns and "ema_long" in df.columns:
            return df

        def ema(series, alpha=0.3):
            return series.ewm(alpha=alpha, adjust=False).mean()

        df["ema_short"] = df.groupby("road_segment_id")["traffic_demand"].transform(
            lambda x: ema(x.shift(1), alpha=0.5)
        )
        df["ema_long"] = df.groupby("road_segment_id")["traffic_demand"].transform(
            lambda x: ema(x.shift(1), alpha=0.15)
        )
        return df

    def _add_cyclical_features(self, df):
        hour_sin, hour_cos = cyclical_encode(df["hour"].values, 24)
        df["hour_sin"] = hour_sin
        df["hour_cos"] = hour_cos

        dow_sin, dow_cos = cyclical_encode(df["day_of_week"].values, 7)
        df["dow_sin"] = dow_sin
        df["dow_cos"] = dow_cos

        df["month_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.month / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.month / 12)
        return df

    def _add_weather_score(self, df):
        weather_penalty = {
            "clear": 0.0,
            "cloudy": 0.05,
            "rainy": 0.15,
            "foggy": 0.25,
            "snowy": 0.35,
            "stormy": 0.45,
        }
        if "weather_impact_score" not in df.columns:
            df["weather_impact_score"] = (
                df["weather_condition"].map(weather_penalty).fillna(0.1)
            )
            df["weather_impact_score"] += (df["rainfall"] > 0).astype(int) * 0.05
            df["weather_impact_score"] += (df["wind_speed"] > 20).astype(int) * 0.1
            df["weather_impact_score"] += (df["visibility"] < 2).astype(int) * 0.1
        return df

    def _add_congestion_score(self, df):
        if "road_congestion_score" in df.columns:
            return df
        capacity = df["num_lanes"] * 30 + df["speed_limit"] * 0.5
        df["road_congestion_score"] = df["traffic_demand"] / (capacity + 1)
        df["road_congestion_score"] = df["road_congestion_score"].clip(0, 1)
        return df

    def _add_spatial_features(self, df):
        if "poi_density_x_lanes" not in df.columns:
            df["poi_density_x_lanes"] = df["nearby_poi_density"] * df["num_lanes"]
        if "signals_per_lane" not in df.columns:
            df["signals_per_lane"] = df["traffic_signals"] / (df["num_lanes"] + 1)
        return df

    def _add_event_impact_score(self, df):
        if "event_impact_score" in df.columns:
            return df
        df["event_impact_score"] = df["is_holiday"].astype(float) * 0.3
        df.loc[
            df["event_holiday"].notna() & (df["event_holiday"] != ""),
            "event_impact_score",
        ] += 0.4
        weekend_peak = (df["is_weekend"] == 1) & (df["hour"] >= 10) & (df["hour"] <= 20)
        df.loc[weekend_peak, "event_impact_score"] += 0.15
        return df

    def _add_interaction_features(self, df):
        if "weather_x_hour" not in df.columns:
            df["weather_x_hour"] = df["weather_impact_score"] * df["hour"] / 24
        if "weather_x_congestion" not in df.columns:
            df["weather_x_congestion"] = (
                df["weather_impact_score"] * df["congestion_index"]
            )
        if "hour_x_daytype" not in df.columns:
            df["hour_x_daytype"] = df["hour"] * (
                1 + df["is_weekend"] * 0.5 + df["is_holiday"] * 0.3
            )
        if "temp_x_humidity" not in df.columns:
            df["temp_x_humidity"] = df["temperature"] * df["humidity"] / 1000
        if "lanes_x_speed" not in df.columns:
            df["lanes_x_speed"] = df["num_lanes"] * df["speed_limit"] / 100
        return df
