import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feature_engineering import FeatureEngineer
from src.utils import cyclical_encode


def create_test_df():
    np.random.seed(42)
    n = 200
    segments = ["SEG_0000", "SEG_0001"]
    rows = []
    for seg in segments:
        for i in range(n // 2):
            ts = pd.Timestamp("2024-01-01 00:00:00") + pd.Timedelta(minutes=15 * i)
            rows.append(
                {
                    "road_segment_id": seg,
                    "timestamp": ts,
                    "hour": ts.hour,
                    "day_of_week": ts.dayofweek,
                    "minute": ts.minute,
                    "road_type": "highway" if seg == "SEG_0000" else "arterial",
                    "num_lanes": 4,
                    "speed_limit": 65,
                    "traffic_signals": 3,
                    "nearby_intersections": 5,
                    "nearby_poi_density": 0.5,
                    "temperature": 70.0,
                    "humidity": 50.0,
                    "rainfall": 0.0,
                    "weather_condition": "clear",
                    "visibility": 10.0,
                    "wind_speed": 5.0,
                    "event_holiday": "",
                    "is_holiday": 0,
                    "is_weekend": 0,
                    "historical_avg_speed": 55.0,
                    "large_vehicles_count": 10,
                    "small_vehicles_count": 100,
                    "congestion_index": 0.3,
                    "traffic_demand": int(100 + abs(np.random.randn()) * 30),
                }
            )
    return pd.DataFrame(rows)


def test_feature_engineer():
    df = create_test_df()
    fe = FeatureEngineer()
    result = fe.fit_transform(df)
    assert result is not None
    assert len(result) > 0
    assert "is_peak_hour" in result.columns
    assert "rush_hour_score" in result.columns
    assert "lag_1" in result.columns
    assert "rolling_mean_3" in result.columns
    assert "hour_sin" in result.columns
    assert "hour_cos" in result.columns
    assert "weather_impact_score" in result.columns
    assert "weather_x_hour" in result.columns
    print("test_feature_engineer: PASSED")


def test_cyclical_encode():
    values = np.array([0, 6, 12, 18, 23])
    sin, cos = cyclical_encode(values, 24)
    assert len(sin) == 5
    assert len(cos) == 5
    assert abs(np.sqrt(sin[0] ** 2 + cos[0] ** 2) - 1) < 0.001
    print("test_cyclical_encode: PASSED")


def test_peak_hours():
    df = create_test_df()
    fe = FeatureEngineer()
    result = fe.fit_transform(df)
    peak_mask = result["hour"].isin([7, 8, 9, 16, 17, 18])
    assert (result.loc[peak_mask, "is_peak_hour"] == 1).all()
    non_peak_mask = ~result["hour"].isin([7, 8, 9, 16, 17, 18])
    assert (result.loc[non_peak_mask, "is_peak_hour"] == 0).all()
    print("test_peak_hours: PASSED")


if __name__ == "__main__":
    test_cyclical_encode()
    test_peak_hours()
    test_feature_engineer()
    print("\nAll feature engineering tests PASSED!")
