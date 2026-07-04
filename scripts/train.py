#!/usr/bin/env python3
"""Train all models and save them to models/ directory."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pickle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import logger, save_model, save_metrics
from src.config import MODELS_DIR, REPORTS_DIR, DATA_DIR, LGBM_PARAMS, XGB_PARAMS
from src.data_preprocessing import DataPreprocessor, split_data_temporal
from src.feature_engineering import FeatureEngineer
from src.modeling.base_models import LightGBMModel, XGBoostModel
from src.modeling.ensemble import StackingEnsemble
from src.evaluation import compute_metrics, generate_report


def train_all():
    logger.info("=" * 60)
    logger.info("TRAINING ALL MODELS")
    logger.info("=" * 60)

    dataset_path = DATA_DIR / "traffic_dataset.csv"
    if not dataset_path.exists():
        logger.info("Generating dataset first...")
        from data.build_dataset import build_dataset

        df = build_dataset(dataset_path)
    else:
        df = pd.read_csv(dataset_path, parse_dates=["timestamp"])

    preprocessor = DataPreprocessor()
    train_df, test_df = split_data_temporal(df)

    fe = FeatureEngineer()
    train_fe = fe.fit_transform(train_df)
    test_fe = fe.transform(test_df)

    X_train, y_train = preprocessor.fit_transform(train_fe)
    X_test, y_test = preprocessor.transform(test_fe)

    models = {
        "lightgbm": LightGBMModel(**LGBM_PARAMS),
        "xgboost": XGBoostModel(**XGB_PARAMS),
    }

    results = {}
    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = compute_metrics(y_test, pred)
        results[name] = metrics
        save_model(model.model, MODELS_DIR / f"{name}_model.pkl")
        logger.info(f"{name} R²: {metrics['r2_score']}")

    logger.info("Training Stacking Ensemble...")
    ensemble = StackingEnsemble()
    ensemble.fit(X_train, y_train, eval_set=(X_test, y_test))
    ensemble_pred = ensemble.predict(X_test)
    ensemble_metrics = compute_metrics(y_test, ensemble_pred)
    results["stacking_ensemble"] = ensemble_metrics
    save_model(ensemble, MODELS_DIR / "stacking_ensemble.pkl")

    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    with open(preprocessor_path, "wb") as f:
        pickle.dump(preprocessor, f)
    scaler_path = MODELS_DIR / "target_scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(preprocessor.target_scaler, f)

    generate_report(ensemble_metrics)
    save_metrics(results, REPORTS_DIR / "all_metrics.json")

    logger.info(f"\nFinal Stacking Ensemble R²: {ensemble_metrics['r2_score']}")
    logger.info("All models trained and saved.")
    return results


if __name__ == "__main__":
    train_all()
