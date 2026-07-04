#!/usr/bin/env python3
"""
Traffic Demand Prediction - Complete Pipeline

Usage:
    python scripts/run_pipeline.py [--generate-data] [--tune] [--n-trials 30]
"""

import argparse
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
from src.modeling.tuning import HyperparameterTuner
from src.modeling.feature_selection import FeatureSelector
from src.evaluation import (
    compute_metrics,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_feature_importance,
    plot_correlation_heatmap,
    plot_traffic_over_time,
    generate_report,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Traffic Demand Prediction Pipeline")
    parser.add_argument(
        "--generate-data", action="store_true", help="Generate synthetic dataset first"
    )
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
    parser.add_argument(
        "--n-trials", type=int, default=30, help="Number of tuning trials"
    )
    parser.add_argument(
        "--dataset", type=str, default=None, help="Path to existing CSV dataset"
    )
    return parser.parse_args()


def load_dataset(dataset_path: Path = None):
    if dataset_path and Path(dataset_path).exists():
        logger.info(f"Loading dataset from {dataset_path}")
        df = pd.read_csv(dataset_path, parse_dates=["timestamp"])
    else:
        data_file = DATA_DIR / "traffic_dataset.csv"
        if data_file.exists():
            logger.info(f"Loading dataset from {data_file}")
            df = pd.read_csv(data_file, parse_dates=["timestamp"])
        else:
            logger.info("Generating synthetic dataset...")
            from data.build_dataset import build_dataset

            df = build_dataset(data_file)

    logger.info(f"Dataset loaded: {len(df)} records, {len(df.columns)} columns")
    logger.info(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    logger.info(
        f"Traffic demand range: [{df['traffic_demand'].min()}, {df['traffic_demand'].max()}]"
    )
    return df


def main():
    args = parse_args()
    logger.info("=" * 60)
    logger.info("TRAFFIC DEMAND PREDICTION - PIPELINE START")
    logger.info("=" * 60)

    df = load_dataset(args.dataset)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("\n--- Step 1: EDA & Visual Analysis ---")
    logger.info(f"Shape: {df.shape}")
    logger.info(f"Missing values: {df.isnull().sum().sum()}")
    logger.info(f"Road segments: {df['road_segment_id'].nunique()}")
    logger.info(f"Weather conditions: {df['weather_condition'].unique()}")

    plot_traffic_over_time(df, save_path=REPORTS_DIR / "traffic_over_time.png")
    plot_correlation_heatmap(
        df.select_dtypes(include=[np.number]),
        save_path=REPORTS_DIR / "correlation_heatmap.png",
    )

    logger.info("\n--- Step 2: Temporal Split ---")
    train_df, test_df = split_data_temporal(df)
    logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

    logger.info("\n--- Step 3: Feature Engineering ---")
    fe = FeatureEngineer()
    train_fe = fe.fit_transform(train_df)
    test_fe = fe.transform(test_df)
    logger.info(f"Features after engineering: {len(fe.feature_names)}")
    logger.info(f"Feature names: {fe.feature_names[:15]}...")

    logger.info("\n--- Step 4: Data Preprocessing ---")
    preprocessor = DataPreprocessor()
    preprocessor.fit(train_fe)
    X_train, y_train = preprocessor.transform(train_fe)
    X_test, y_test = preprocessor.transform(test_fe)

    logger.info(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

    logger.info("\n--- Step 5: Feature Selection ---")
    selector = FeatureSelector(top_n=min(40, X_train.shape[1]))
    selected_features = selector.select_by_importance(X_train, y_train)
    logger.info(f"Selected {len(selected_features)} features")

    X_train_sel = selector.transform(X_train)
    X_test_sel = selector.transform(X_test)
    logger.info(f"X_train_sel shape: {X_train_sel.shape}")

    if args.tune:
        logger.info("\n--- Step 6a: Hyperparameter Tuning ---")
        tuner = HyperparameterTuner(n_trials=args.n_trials)
        lgbm_best, lgbm_score = tuner.tune_lightgbm(X_train_sel, y_train)
        xgb_best, xgb_score = tuner.tune_xgboost(X_train_sel, y_train)
        logger.info(f"Best LightGBM params: {lgbm_best}")
        logger.info(f"Best XGBoost params: {xgb_best}")
        lgbm_params = lgbm_best
        xgb_params = xgb_best
    else:
        lgbm_params = LGBM_PARAMS
        xgb_params = XGB_PARAMS

    logger.info("\n--- Step 6b: Model Training ---")
    lgbm_model = LightGBMModel(**lgbm_params)
    lgbm_model.fit(X_train_sel, y_train, eval_set=[(X_test_sel, y_test)])
    lgbm_pred = lgbm_model.predict(X_test_sel)
    lgbm_metrics = compute_metrics(y_test, lgbm_pred)
    logger.info(f"LightGBM R²: {lgbm_metrics['r2_score']}")

    xgb_model = XGBoostModel(**xgb_params)
    xgb_model.fit(X_train_sel, y_train, eval_set=[(X_test_sel, y_test)])
    xgb_pred = xgb_model.predict(X_test_sel)
    xgb_metrics = compute_metrics(y_test, xgb_pred)
    logger.info(f"XGBoost R²: {xgb_metrics['r2_score']}")

    logger.info("\n--- Step 6c: Stacking Ensemble ---")
    ensemble = StackingEnsemble(lgbm_params=lgbm_params, xgb_params=xgb_params)
    ensemble.fit(X_train_sel, y_train, eval_set=(X_test_sel, y_test))
    ensemble_pred = ensemble.predict(X_test_sel)

    ensemble_metrics = compute_metrics(y_test, ensemble_pred)
    logger.info(f"Stacking Ensemble R²: {ensemble_metrics['r2_score']}")
    logger.info(f"Stacking Ensemble RMSE: {ensemble_metrics['rmse']}")
    logger.info(f"Stacking Ensemble MAE: {ensemble_metrics['mae']}")
    logger.info(f"Stacking Ensemble MAPE: {ensemble_metrics['mape']}%")
    logger.info(f"Stacking Ensemble SMAPE: {ensemble_metrics['smape']}%")

    logger.info("\n--- Step 7: Evaluation & Reports ---")
    y_test_orig = preprocessor.inverse_transform_target(y_test)
    ensemble_pred_orig = preprocessor.inverse_transform_target(ensemble_pred)

    plot_actual_vs_predicted(
        y_test_orig,
        ensemble_pred_orig,
        model_name="Stacking Ensemble",
        save_path=REPORTS_DIR / "actual_vs_predicted.png",
    )
    plot_residuals(
        y_test_orig,
        ensemble_pred_orig,
        model_name="Stacking Ensemble",
        save_path=REPORTS_DIR / "residuals.png",
    )

    lgbm_imp = lgbm_model.get_feature_importance(top_n=20)
    if lgbm_imp is not None:
        plot_feature_importance(
            lgbm_imp,
            model_name="LightGBM",
            save_path=REPORTS_DIR / "feature_importance.png",
        )

    generate_report(ensemble_metrics, model_name="Stacking Ensemble (LGBM + XGB)")
    save_metrics(ensemble_metrics, REPORTS_DIR / "metrics.json")

    logger.info("\n--- Step 8: Save Artifacts ---")
    save_model(ensemble, MODELS_DIR / "stacking_ensemble.pkl")
    save_model(lgbm_model.model, MODELS_DIR / "lightgbm_model.pkl")
    save_model(xgb_model.model, MODELS_DIR / "xgboost_model.pkl")

    with open(MODELS_DIR / "preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
    logger.info(f"Preprocessor saved to {MODELS_DIR / 'preprocessor.pkl'}")

    with open(MODELS_DIR / "target_scaler.pkl", "wb") as f:
        pickle.dump(preprocessor.target_scaler, f)
    logger.info(f"Target scaler saved to {MODELS_DIR / 'target_scaler.pkl'}")

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Final R² Score: {ensemble_metrics['r2_score']}")
    logger.info(f"Models saved to: {MODELS_DIR}")
    logger.info(f"Reports saved to: {REPORTS_DIR}")
    logger.info("=" * 60)

    return ensemble_metrics


if __name__ == "__main__":
    main()
