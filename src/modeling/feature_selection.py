import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils import logger


class FeatureSelector:
    def __init__(self, model=None, top_n=None, threshold=None):
        self.model = model
        self.top_n = top_n
        self.threshold = threshold
        self.selected_features = None
        self.feature_importance_df = None

    def _is_lgbm_like(self):
        name = type(self.model).__module__
        return "lightgbm" in name or "xgboost" in name

    def select_by_importance(self, X, y=None, importance_type="gain"):
        if self.model is None:
            from lightgbm import LGBMRegressor

            self.model = LGBMRegressor(
                n_estimators=200, max_depth=8, n_jobs=-1, verbosity=-1
            )
            logger.info("No model provided, training LightGBM for feature importance")

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        if self._is_lgbm_like():
            self.model.fit(
                X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="rmse"
            )
        else:
            self.model.fit(X_train, y_train)

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_)
        else:
            importances = np.ones(X.shape[1]) if X.ndim > 1 else np.ones(1)

        feat_names = (
            X.columns if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])]
        )
        self.feature_importance_df = pd.DataFrame(
            {
                "feature": feat_names,
                "importance": importances,
            }
        ).sort_values("importance", ascending=False)

        if self.top_n:
            self.selected_features = self.feature_importance_df.head(self.top_n)[
                "feature"
            ].tolist()
        elif self.threshold:
            total = self.feature_importance_df["importance"].sum()
            cumulative = 0
            selected = []
            for _, row in self.feature_importance_df.iterrows():
                cumulative += row["importance"] / total
                selected.append(row["feature"])
                if cumulative >= self.threshold:
                    break
            self.selected_features = selected
        else:
            self.selected_features = self.feature_importance_df["feature"].tolist()

        logger.info(f"Selected {len(self.selected_features)} features")
        return self.selected_features

    def select_by_shap(self, X, y=None, n_samples=1000):
        from shap import TreeExplainer

        if self.model is None:
            from lightgbm import LGBMRegressor

            self.model = LGBMRegressor(
                n_estimators=200, max_depth=8, n_jobs=-1, verbosity=-1
            )
            logger.info("No model provided, training LightGBM for SHAP analysis")

        self.model.fit(X, y)

        X_sample = (
            X.sample(min(n_samples, len(X)), random_state=42)
            if hasattr(X, "sample")
            else X[:n_samples]
        )
        explainer = TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_sample)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        mean_shap = np.abs(shap_values).mean(axis=0)
        feat_names = (
            X.columns if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])]
        )
        self.feature_importance_df = pd.DataFrame(
            {
                "feature": feat_names,
                "importance": mean_shap,
            }
        ).sort_values("importance", ascending=False)

        if self.top_n:
            self.selected_features = self.feature_importance_df.head(self.top_n)[
                "feature"
            ].tolist()
        else:
            self.selected_features = self.feature_importance_df["feature"].tolist()

        logger.info(f"SHAP selected {len(self.selected_features)} features")
        return self.selected_features

    def transform(self, X):
        if self.selected_features is None:
            raise ValueError(
                "FeatureSelector not fitted. Run select_by_importance() or select_by_shap() first."
            )
        available = [f for f in self.selected_features if f in X.columns]
        if len(available) < len(self.selected_features):
            logger.warning(
                f"{len(self.selected_features) - len(available)} features not found in data"
            )
        return X[available]
