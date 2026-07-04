#!/usr/bin/env python3
"""CLI tool for making predictions."""

import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.models import TrafficPredictor


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Predict traffic demand")
    parser.add_argument("--segment", required=True, help="Road segment ID")
    parser.add_argument(
        "--timestamp",
        default=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        help="Timestamp (YYYY-MM-DD HH:MM:SS)",
    )
    parser.add_argument(
        "--weather",
        default="clear",
        choices=["clear", "cloudy", "rainy", "foggy", "snowy", "stormy"],
    )
    parser.add_argument("--temp", type=float, default=70, help="Temperature (°F)")
    parser.add_argument("--humidity", type=float, default=50, help="Humidity (%)")
    parser.add_argument("--rain", type=float, default=0, help="Rainfall (in)")
    parser.add_argument("--wind", type=float, default=5, help="Wind speed (mph)")
    parser.add_argument("--visibility", type=float, default=10, help="Visibility (mi)")
    parser.add_argument("--event", default="", help="Event or holiday name")

    args = parser.parse_args()

    predictor = TrafficPredictor()
    features = {
        "road_segment_id": args.segment,
        "timestamp": args.timestamp,
        "weather_condition": args.weather,
        "temperature": args.temp,
        "humidity": args.humidity,
        "rainfall": args.rain,
        "wind_speed": args.wind,
        "visibility": args.visibility,
        "event_holiday": args.event,
    }

    result = predictor.predict(features)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
