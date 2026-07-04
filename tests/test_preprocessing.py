import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_preprocessing import (
    DataPreprocessor,
    cap_outliers,
    detect_outliers_iqr,
    split_data_temporal,
)


def test_preprocessor_fit():
    df = pd.DataFrame(
        {
            "road_segment_id": ["SEG_0000", "SEG_0001"],
            "timestamp": ["2024-01-01 08:00:00", "2024-01-01 08:15:00"],
            "road_type": ["highway", "arterial"],
            "num_lanes": [4, 3],
            "speed_limit": [65, 40],
            "temperature": [70.0, 72.0],
            "weather_condition": ["clear", "cloudy"],
            "traffic_demand": [200, 150],
        }
    )
    pp = DataPreprocessor()
    X, y = pp.fit_transform(df)
    assert X is not None
    assert y is not None
    assert len(y) == 2
    assert "road_type" in X.columns or "road_type" in pp.label_encoders
    print("test_preprocessor_fit: PASSED")


def test_preprocessor_transform_without_fit():
    df = pd.DataFrame({"temperature": [70.0], "traffic_demand": [200]})
    pp = DataPreprocessor()
    try:
        pp.transform(df)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("test_preprocessor_transform_without_fit: PASSED")


def test_outlier_detection():
    data = pd.Series([1, 2, 3, 4, 5, 100])
    df = pd.DataFrame({"value": data})
    outliers, lower, upper = detect_outliers_iqr(df, "value")
    assert outliers.iloc[-1] == True
    assert outliers.iloc[:-1].sum() == 0
    print("test_outlier_detection: PASSED")


def test_cap_outliers():
    df = pd.DataFrame({"value": [1, 2, 3, 4, 5, 100]})
    capped = cap_outliers(df, "value")
    assert capped["value"].max() < 100
    assert capped["value"].min() >= 1
    print("test_cap_outliers: PASSED")


def test_temporal_split():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=100, freq="15min"),
            "traffic_demand": range(100),
        }
    )
    train, test = split_data_temporal(df, test_size=0.2)
    assert len(train) == 80
    assert len(test) == 20
    assert train["timestamp"].max() < test["timestamp"].min()
    print("test_temporal_split: PASSED")


if __name__ == "__main__":
    test_preprocessor_fit()
    test_preprocessor_transform_without_fit()
    test_outlier_detection()
    test_cap_outliers()
    test_temporal_split()
    print("\nAll preprocessing tests PASSED!")
