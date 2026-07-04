import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.base import BaseEstimator, RegressorMixin, clone
from src.modeling.base_models import LightGBMModel, XGBoostModel
from src.config import STACKING_WEIGHTS
from src.utils import logger


class StackingEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, lgbm_params=None, xgb_params=None, meta_model=None):
        self.lgbm_params = lgbm_params or {}
        self.xgb_params = xgb_params or {}
        self.meta_model = meta_model or LinearRegression()
        self.lgbm_model = None
        self.xgb_model = None
        self.weight_lgbm = STACKING_WEIGHTS["lightgbm"]
        self.weight_xgb = STACKING_WEIGHTS["xgboost"]

    def fit(self, X, y, eval_set=None, early_stopping_rounds=50):
        logger.info("Training Stacking Ensemble: LightGBM + XGBoost + Meta-Learner")

        self.lgbm_model = LightGBMModel(**self.lgbm_params)
        self.xgb_model = XGBoostModel(**self.xgb_params)

        if eval_set is not None:
            X_val, y_val = eval_set
            lgbm_eval = [(X_val, y_val)]
            xgb_eval = [(X_val, y_val)]
        else:
            lgbm_eval = None
            xgb_eval = None

        logger.info("Training LightGBM base model...")
        self.lgbm_model.fit(
            X, y, eval_set=lgbm_eval, early_stopping_rounds=early_stopping_rounds
        )

        logger.info("Training XGBoost base model...")
        self.xgb_model.fit(
            X, y, eval_set=xgb_eval, early_stopping_rounds=early_stopping_rounds
        )

        logger.info("Generating meta-features...")
        lgbm_pred = self.lgbm_model.predict(X).reshape(-1, 1)
        xgb_pred = self.xgb_model.predict(X).reshape(-1, 1)
        meta_features = np.hstack([lgbm_pred, xgb_pred])

        logger.info("Training meta-model (LinearRegression)...")
        self.meta_model.fit(meta_features, y)
        logger.info("Stacking Ensemble training complete")
        return self

    def predict(self, X):
        lgbm_pred = self.lgbm_model.predict(X)
        xgb_pred = self.xgb_model.predict(X)
        meta_features = np.column_stack([lgbm_pred, xgb_pred])
        meta_pred = self.meta_model.predict(meta_features)
        weighted_pred = self.weight_lgbm * lgbm_pred + self.weight_xgb * xgb_pred
        final_pred = 0.6 * meta_pred + 0.4 * weighted_pred
        return final_pred

    def get_feature_importance(self):
        lgbm_imp = self.lgbm_model.get_feature_importance()
        xgb_imp = self.xgb_model.get_feature_importance()
        return {"lightgbm": lgbm_imp, "xgboost": xgb_imp}


class BlendingEnsemble(BaseEstimator, RegressorMixin):
    def __init__(self, base_models=None, meta_model=None):
        self.base_models = base_models or []
        self.meta_model = meta_model or LinearRegression()
        self.trained_models = []

    def fit(self, X, y, eval_set=None):
        logger.info(
            f"Training Blending Ensemble with {len(self.base_models)} base models"
        )
        X = np.array(X)
        y = np.array(y)

        if eval_set is not None:
            X_val, y_val = eval_set
        else:
            split_idx = int(len(X) * 0.8)
            X_val, y_val = X[split_idx:], y[split_idx:]
            X, y = X[:split_idx], y[:split_idx]

        self.trained_models = []
        val_predictions = []

        for model in self.base_models:
            model_clone = clone(model)
            model_clone.fit(X, y)
            self.trained_models.append(model_clone)
            val_pred = model_clone.predict(X_val)
            val_predictions.append(val_pred)

        meta_features = np.column_stack(val_predictions)
        logger.info("Training meta-model on validation predictions...")
        self.meta_model.fit(meta_features, y_val)
        return self

    def predict(self, X):
        X = np.array(X)
        if not self.trained_models:
            raise RuntimeError("BlendingEnsemble not fitted. Call fit() first.")
        base_preds = [model.predict(X) for model in self.trained_models]
        meta_features = np.column_stack(base_preds)
        return self.meta_model.predict(meta_features)
