import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from flask import Blueprint, request, jsonify, render_template

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.models import TrafficPredictor
from src.utils import logger, ensure_serializable

api_bp = Blueprint("api", __name__)
predictor = TrafficPredictor()

ROAD_SEGMENTS_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "road_segments.csv"
)
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "traffic_dataset.csv"

SEGMENTS_CACHE = None


def get_segments():
    global SEGMENTS_CACHE
    if SEGMENTS_CACHE is not None:
        return SEGMENTS_CACHE
    if ROAD_SEGMENTS_PATH.exists():
        df = pd.read_csv(ROAD_SEGMENTS_PATH)
        segments = df.to_dict(orient="records")
    else:
        segments = [{"road_segment_id": f"SEG_{i:04d}"} for i in range(50)]
    SEGMENTS_CACHE = segments
    return segments


@api_bp.route("/")
def index():
    return render_template("index.html", segments=get_segments())


@api_bp.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", segments=get_segments())


@api_bp.route("/analytics")
def analytics_page():
    return render_template("analytics.html")


@api_bp.route("/api/health", methods=["GET"])
def health_check():
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": predictor.model is not None,
            "timestamp": datetime.now().isoformat(),
            "version": "1.0.0",
        }
    )


@api_bp.route("/api/segments", methods=["GET"])
def get_segments_endpoint():
    segments = get_segments()
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 50, type=int)
    search = request.args.get("search", "").lower()

    if search:
        segments = [
            s for s in segments if search in s.get("road_segment_id", "").lower()
        ]

    total = len(segments)
    start = (page - 1) * per_page
    end = start + per_page

    return jsonify(
        {
            "segments": segments[start:end],
            "total": total,
            "page": page,
            "per_page": per_page,
        }
    )


@api_bp.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify(
                {"error": "No JSON payload provided", "status_code": 400}
            ), 400

        required = ["road_segment_id", "timestamp"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify(
                {"error": f"Missing required fields: {missing}", "status_code": 400}
            ), 400

        result = predictor.predict(data)
        result = {k: ensure_serializable(v) for k, v in result.items()}
        return jsonify(result)

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({"error": str(e), "status_code": 500}), 500


@api_bp.route("/api/batch_predict", methods=["POST"])
def batch_predict():
    try:
        data = request.get_json()
        if not data or "predictions" not in data:
            return jsonify(
                {"error": "Missing 'predictions' array", "status_code": 400}
            ), 400

        predictions_list = data["predictions"]
        if len(predictions_list) > 1000:
            return jsonify(
                {"error": "Maximum 1000 predictions per batch", "status_code": 400}
            ), 400

        results = predictor.batch_predict(predictions_list)
        results = [{k: ensure_serializable(v) for k, v in r.items()} for r in results]
        return jsonify({"predictions": results, "count": len(results)})

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({"error": str(e), "status_code": 500}), 500


@api_bp.route("/api/analytics", methods=["GET"])
def analytics():
    try:
        if not DATASET_PATH.exists():
            return jsonify(
                {
                    "total_records": 0,
                    "segments_count": 0,
                    "date_range": {"start": "", "end": ""},
                    "avg_demand": 0,
                    "peak_hours": {"morning": "7-9 AM", "evening": "4-6 PM"},
                    "weather_distribution": {},
                    "congestion_levels": {
                        "low": 0,
                        "moderate": 0,
                        "high": 0,
                        "severe": 0,
                    },
                    "status": "no_data",
                }
            )

        row_count = sum(1 for _ in open(DATASET_PATH)) - 1
        sample_size = min(row_count, 100000)
        skip = (
            np.sort(np.random.choice(row_count, sample_size - 1, replace=False))
            if row_count > sample_size
            else None
        )

        if skip is not None:
            df = pd.read_csv(
                DATASET_PATH,
                parse_dates=["timestamp"],
                skiprows=lambda i: i > 0 and i not in skip,
            )
        else:
            df = pd.read_csv(DATASET_PATH, parse_dates=["timestamp"])

        ci = df["congestion_index"]
        stats = {
            "total_records": row_count,
            "segments_count": int(df["road_segment_id"].nunique()),
            "date_range": {
                "start": df["timestamp"].min().strftime("%Y-%m-%d"),
                "end": df["timestamp"].max().strftime("%Y-%m-%d"),
            },
            "avg_demand": float(round(df["traffic_demand"].mean(), 2)),
            "peak_hours": {"morning": "7-9 AM", "evening": "4-6 PM"},
            "weather_distribution": df["weather_condition"].value_counts().to_dict(),
            "congestion_levels": {
                "low": int((ci < 0.4).sum()),
                "moderate": int(((ci >= 0.4) & (ci < 0.6)).sum()),
                "high": int(((ci >= 0.6) & (ci < 0.8)).sum()),
                "severe": int((ci >= 0.8).sum()),
            },
            "status": "available",
        }
        return jsonify(stats)

    except Exception as e:
        logger.error(f"Analytics error: {str(e)}")
        return jsonify({"error": str(e), "status_code": 500}), 500
