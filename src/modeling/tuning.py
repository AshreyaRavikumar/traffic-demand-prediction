import numpy as np
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from src.utils import logger


class HyperparameterTuner:
    def __init__(self, n_trials=50, cv_folds=5, direction="maximize", random_state=42):
        self.n_trials = n_trials
        self.cv_folds = cv_folds
        self.direction = direction
        self.random_state = random_state
        self.best_params = None
        self.best_score = None
        self.study = None

    def tune_lightgbm(self, X, y, early_stopping_rounds=30):
        logger.info(f"Starting LightGBM hyperparameter tuning ({self.n_trials} trials)")

        X_arr = X.values if hasattr(X, "values") else np.array(X)
        y_arr = y.values if hasattr(y, "values") else np.array(y)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1500, step=100),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.3, log=True
                ),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "max_depth": trial.suggest_int("max_depth", 3, 15),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 10.0, log=True),
                "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbosity": -1,
            }

            tscv = TimeSeriesSplit(n_splits=self.cv_folds)
            scores = []
            for train_idx, val_idx in tscv.split(X_arr):
                X_train = (
                    X_arr[train_idx]
                    if isinstance(X_arr, np.ndarray)
                    else X.iloc[train_idx]
                )
                X_val = (
                    X_arr[val_idx] if isinstance(X_arr, np.ndarray) else X.iloc[val_idx]
                )
                y_train = (
                    y_arr[train_idx]
                    if isinstance(y_arr, np.ndarray)
                    else y.iloc[train_idx]
                )
                y_val = (
                    y_arr[val_idx] if isinstance(y_arr, np.ndarray) else y.iloc[val_idx]
                )
                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[
                        lgb.early_stopping(early_stopping_rounds),
                        lgb.log_evaluation(0),
                    ],
                )
                pred = model.predict(X_val)
                scores.append(r2_score(y_val, pred))

            return np.mean(scores)

        self.study = optuna.create_study(
            direction=self.direction, study_name="lightgbm_tuning"
        )
        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        logger.info(f"LightGBM best score: {self.best_score:.4f}")
        return self.study.best_params, self.study.best_value

    def tune_xgboost(self, X, y, early_stopping_rounds=30):
        logger.info(f"Starting XGBoost hyperparameter tuning ({self.n_trials} trials)")

        X_arr = X.values if hasattr(X, "values") else np.array(X)
        y_arr = y.values if hasattr(y, "values") else np.array(y)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1500, step=100),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.3, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "gamma": trial.suggest_float("gamma", 0, 5),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 10.0, log=True),
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbosity": 0,
            }

            tscv = TimeSeriesSplit(n_splits=self.cv_folds)
            scores = []
            for train_idx, val_idx in tscv.split(X_arr):
                X_train = (
                    X_arr[train_idx]
                    if isinstance(X_arr, np.ndarray)
                    else X.iloc[train_idx]
                )
                X_val = (
                    X_arr[val_idx] if isinstance(X_arr, np.ndarray) else X.iloc[val_idx]
                )
                y_train = (
                    y_arr[train_idx]
                    if isinstance(y_arr, np.ndarray)
                    else y.iloc[train_idx]
                )
                y_val = (
                    y_arr[val_idx] if isinstance(y_arr, np.ndarray) else y.iloc[val_idx]
                )
                model = xgb.XGBRegressor(
                    **params, early_stopping_rounds=early_stopping_rounds
                )
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
                pred = model.predict(X_val)
                scores.append(r2_score(y_val, pred))

            return np.mean(scores)

        self.study = optuna.create_study(
            direction=self.direction, study_name="xgboost_tuning"
        )
        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        logger.info(f"XGBoost best score: {self.best_score:.4f}")
        return self.study.best_params, self.study.best_value
