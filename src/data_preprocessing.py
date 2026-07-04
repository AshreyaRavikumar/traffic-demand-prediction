import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from src.config import RANDOM_STATE, TEST_SIZE
from src.utils import logger

_NUMERIC_DTYPES = {
    np.float16,
    np.float32,
    np.float64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
}


class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_scaler = MinMaxScaler()
        self.numeric_cols_ = None
        self.fitted = False

    def fit(self, df: pd.DataFrame, target_col: str = "traffic_demand"):
        df = df.copy()
        logger.info("Fitting preprocessor on data")

        df["timestamp"] = pd.to_datetime(df["timestamp"])

        cat_cols = self._get_categorical_cols(df)
        for col in cat_cols:
            le = LabelEncoder()
            filled = df[col].fillna("missing").astype(str)
            le.fit(filled)
            self.label_encoders[col] = le

        feature_cols = self._get_feature_cols(df, target_col)
        X = df[feature_cols].copy()
        X = self._fill_missing(X)

        self.numeric_cols_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.scaler.fit(X[self.numeric_cols_])

        if target_col in df.columns:
            self.target_scaler.fit(df[[target_col]])

        self.fitted = True
        logger.info(
            f"Preprocessor fitted. Features: {len(feature_cols)}, Numeric: {len(self.numeric_cols_)}"
        )
        return self

    def transform(
        self,
        df: pd.DataFrame,
        target_col: str = "traffic_demand",
        fit_target: bool = True,
    ):
        df = df.copy()
        if not self.fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")

        df["timestamp"] = pd.to_datetime(df["timestamp"])

        cat_cols = self._get_categorical_cols(df)
        for col in cat_cols:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                df[col] = df[col].fillna("missing").astype(str)
                df[col] = df[col].map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )

        feature_cols = self._get_feature_cols(df, target_col)
        X = df[feature_cols].copy()
        X = self._fill_missing(X)

        available_num = [c for c in self.numeric_cols_ if c in X.columns]
        if len(available_num) != len(self.numeric_cols_):
            logger.warning(
                f"Feature mismatch: expected {len(self.numeric_cols_)} numeric cols, got {len(available_num)}"
            )
        if available_num:
            X[available_num] = self.scaler.transform(X[available_num])

        fill_cols = [c for c in self.numeric_cols_ if c not in X.columns]
        for c in fill_cols:
            X[c] = 0

        X = X[
            self.numeric_cols_ + [c for c in X.columns if c not in self.numeric_cols_]
        ]

        y = None
        if target_col in df.columns:
            if fit_target:
                y = self.target_scaler.transform(df[[target_col]]).flatten()
            else:
                y = df[target_col].values
            return X, y

        return X

    def fit_transform(self, df: pd.DataFrame, target_col: str = "traffic_demand"):
        self.fit(df, target_col)
        return self.transform(df, target_col)

    def inverse_transform_target(self, y_scaled):
        return self.target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()

    def _get_categorical_cols(self, df):
        return [
            col
            for col in df.columns
            if df[col].dtype == "object" and col not in ["timestamp", "road_segment_id"]
        ]

    def _get_feature_cols(self, df, target_col):
        exclude = {"timestamp", "road_segment_id", target_col}
        return [col for col in df.columns if col not in exclude]

    def _fill_missing(self, df):
        for col in df.columns:
            if df[col].dtype in _NUMERIC_DTYPES:
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
            else:
                mode_vals = df[col].mode()
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else "missing"
                df[col] = df[col].fillna(fill_val)
        return df


def detect_outliers_iqr(df: pd.DataFrame, col: str, multiplier: float = 1.5):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - multiplier * IQR
    upper = Q3 + multiplier * IQR
    outliers = (df[col] < lower) | (df[col] > upper)
    return outliers, lower, upper


def cap_outliers(df: pd.DataFrame, col: str, multiplier: float = 1.5):
    outliers, lower, upper = detect_outliers_iqr(df, col, multiplier)
    df = df.copy()
    df.loc[df[col] < lower, col] = lower
    df.loc[df[col] > upper, col] = upper
    return df


def split_data_temporal(
    df: pd.DataFrame, target_col: str = "traffic_demand", test_size: float = TEST_SIZE
):
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    logger.info(f"Temporal split: train={len(train_df)}, test={len(test_df)}")
    return train_df, test_df


def split_data_random(df: pd.DataFrame, target_col: str = "traffic_demand"):
    X = df.drop(columns=[target_col, "timestamp", "road_segment_id"], errors="ignore")
    y = df[target_col]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
