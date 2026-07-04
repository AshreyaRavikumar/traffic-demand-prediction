PREDICT_REQUEST_SCHEMA = {
    "type": "object",
    "required": ["road_segment_id", "timestamp"],
    "properties": {
        "road_segment_id": {"type": "string", "description": "Road segment identifier"},
        "timestamp": {
            "type": "string",
            "format": "date-time",
            "description": "Timestamp for prediction",
        },
        "temperature": {"type": "number", "description": "Temperature in Fahrenheit"},
        "humidity": {"type": "number", "description": "Humidity percentage"},
        "rainfall": {"type": "number", "description": "Rainfall in inches"},
        "weather_condition": {
            "type": "string",
            "enum": ["clear", "cloudy", "rainy", "foggy", "snowy", "stormy"],
        },
        "visibility": {"type": "number", "description": "Visibility in miles"},
        "wind_speed": {"type": "number", "description": "Wind speed in mph"},
        "event_holiday": {"type": "string", "description": "Event or holiday name"},
    },
}

BATCH_PREDICT_SCHEMA = {
    "type": "object",
    "required": ["predictions"],
    "properties": {
        "predictions": {
            "type": "array",
            "items": PREDICT_REQUEST_SCHEMA,
            "minItems": 1,
            "maxItems": 1000,
        }
    },
}

PREDICT_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "prediction": {
            "type": "integer",
            "description": "Predicted traffic demand (vehicle count)",
        },
        "congestion_level": {
            "type": "string",
            "enum": ["low", "moderate", "high", "severe"],
        },
        "confidence_score": {"type": "number", "minimum": 0, "maximum": 1},
        "segment_id": {"type": "string"},
        "timestamp": {"type": "string"},
    },
}

ERROR_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "error": {"type": "string"},
        "status_code": {"type": "integer"},
    },
}
