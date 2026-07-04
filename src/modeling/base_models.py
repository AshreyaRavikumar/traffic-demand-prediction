import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from src.config import LGBM_PARAMS, XGB_PARAMS, RANDOM_STATE
from src.utils import logger


class LightGBMModel(BaseEstimator, RegressorMixin):
    def __init__(self, **kwargs):
        self.params = {**LGBM_PARAMS, **kwargs}
        self.model = None
        self.feature_importance = None

    def fit(self, X, y, eval_set=None, early_stopping_rounds=50, verbose=False):
        if eval_set is not None:
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(
                X,
                y,
                eval_set=eval_set,
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds),
                    lgb.log_evaluation(0) if not verbose else lgb.log_evaluation(50),
                ],
            )
        else:
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(X, y)

        self.feature_importance = pd.DataFrame(
            {
                "feature": (X.columns if hasattr(X, "columns") else range(X.shape[1])),
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def get_feature_importance(self, top_n=20):
        if self.feature_importance is not None:
            return self.feature_importance.head(top_n)
        return None


class XGBoostModel(BaseEstimator, RegressorMixin):
    def __init__(self, **kwargs):
        self.params = {**XGB_PARAMS, **kwargs}
        self.model = None
        self.feature_importance = None

    def fit(self, X, y, eval_set=None, early_stopping_rounds=50, verbose=False):
        if eval_set is not None:
            self.model = xgb.XGBRegressor(
                **self.params, early_stopping_rounds=early_stopping_rounds
            )
            self.model.fit(
                X,
                y,
                eval_set=eval_set,
                verbose=verbose,
            )
        else:
            self.model = xgb.XGBRegressor(**self.params)
            self.model.fit(X, y)

        if hasattr(self.model, "feature_importances_"):
            self.feature_importance = pd.DataFrame(
                {
                    "feature": (
                        X.columns if hasattr(X, "columns") else range(X.shape[1])
                    ),
                    "importance": self.model.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def get_feature_importance(self, top_n=20):
        if self.feature_importance is not None:
            return self.feature_importance.head(top_n)
        return None
