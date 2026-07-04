import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.app import app


def test_health_endpoint():
    client = app.test_client()
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "timestamp" in data
    assert "version" in data
    print("test_health_endpoint: PASSED")


def test_segments_endpoint():
    client = app.test_client()
    resp = client.get("/api/segments")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "segments" in data
    assert "total" in data
    assert len(data["segments"]) > 0
    print("test_segments_endpoint: PASSED")


def test_predict_endpoint_missing_fields():
    client = app.test_client()
    resp = client.post("/api/predict", json={})
    assert resp.status_code == 400
    data = json.loads(resp.data)
    assert "error" in data
    print("test_predict_endpoint_missing_fields: PASSED")


def test_predict_endpoint_valid():
    client = app.test_client()
    payload = {
        "road_segment_id": "SEG_0000",
        "timestamp": "2024-06-15 08:30:00",
        "temperature": 75.0,
        "humidity": 55.0,
        "rainfall": 0.0,
        "weather_condition": "clear",
        "visibility": 10.0,
        "wind_speed": 5.0,
        "event_holiday": "",
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "prediction" in data
    assert "congestion_level" in data
    assert "confidence_score" in data
    assert data["segment_id"] == "SEG_0000"
    assert data["prediction"] >= 0
    print("test_predict_endpoint_valid: PASSED")


def test_batch_predict():
    client = app.test_client()
    payload = {
        "predictions": [
            {"road_segment_id": "SEG_0000", "timestamp": "2024-06-15 08:30:00"},
            {"road_segment_id": "SEG_0001", "timestamp": "2024-06-15 17:00:00"},
        ]
    }
    resp = client.post("/api/batch_predict", json=payload)
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "predictions" in data
    assert data["count"] == 2
    print("test_batch_predict: PASSED")


def test_analytics_endpoint():
    client = app.test_client()
    resp = client.get("/api/analytics")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "segments_count" in data
    assert "congestion_levels" in data
    print("test_analytics_endpoint: PASSED")


if __name__ == "__main__":
    test_health_endpoint()
    test_segments_endpoint()
    test_predict_endpoint_missing_fields()
    test_predict_endpoint_valid()
    test_batch_predict()
    test_analytics_endpoint()
    print("\nAll API tests PASSED!")
