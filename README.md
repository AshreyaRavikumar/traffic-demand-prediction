# Traffic Demand Prediction System

Production-ready ML-powered system for predicting traffic demand (vehicle count) at road segments, integrating weather, events, time, and road infrastructure data.

## Features

- **250K+ records** multi-source synthetic dataset (15-min intervals, 2 years)
- **25+ features** including weather, events, road geometry, and advanced derived features
- **Advanced Feature Engineering**: lag features, rolling stats, cyclical encoding, interaction features, weather/congestion/event impact scores
- **Stacking Ensemble**: LightGBM (55%) + XGBoost (45%) with Linear Regression meta-model
- **Target performance**: R² Score ≥ 96%
- **Flask REST API** with real-time prediction, batch prediction, analytics
- **Interactive Dashboard** with Bootstrap/JS visualizations (Chart.js)
- **Hyperparameter tuning** via Optuna with Time Series Cross-Validation

## Project Structure

```
├── data/
│   └── build_dataset.py          # Synthetic dataset generator
├── src/
│   ├── config.py                 # Project configuration
│   ├── utils.py                  # Utility functions
│   ├── data_preprocessing.py     # Cleaning, encoding, scaling
│   ├── feature_engineering.py    # Advanced feature engineering
│   ├── evaluation.py             # Metrics & visualization plots
│   └── modeling/
│       ├── base_models.py        # LightGBM & XGBoost wrappers
│       ├── ensemble.py           # Stacking & Blending ensembles
│       ├── tuning.py             # Optuna hyperparameter tuning
│       └── feature_selection.py  # SHAP & importance-based selection
├── api/
│   ├── app.py                    # Flask application factory
│   ├── routes.py                 # API endpoints & dashboard routes
│   ├── models.py                 # Prediction service
│   ├── schemas.py                # Request/response schemas
│   └── templates/                # HTML templates (Bootstrap/JS)
├── notebooks/
│   ├── 01_EDA_Analysis.py        # EDA & visual analysis
│   └── 02_Model_Development.py   # Model training & evaluation
├── scripts/
│   ├── run_pipeline.py           # End-to-end training pipeline
│   ├── train.py                  # Train all models
│   ├── predict.py                # CLI prediction tool
│   └── deploy.sh                 # Deployment script
├── tests/
│   ├── test_preprocessing.py
│   ├── test_features.py
│   └── test_api.py
├── models/                       # Saved .pkl models
├── reports/                      # Metrics & visualization outputs
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset & train models
python scripts/train.py

# 3. Start the Flask server
python api/app.py

# 4. Open browser
# http://localhost:5000          -> Prediction form
# http://localhost:5000/dashboard -> Dashboard
# http://localhost:5000/analytics -> Analytics & reports
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/predict` | POST | Single traffic demand prediction |
| `/api/batch_predict` | POST | Batch prediction (up to 1000) |
| `/api/segments` | GET | List all road segments |
| `/api/analytics` | GET | Traffic analytics summary |
| `/api/health` | GET | System health check |

### Prediction Request

```json
{
  "road_segment_id": "SEG_0000",
  "timestamp": "2024-06-15 08:30:00",
  "temperature": 75,
  "humidity": 55,
  "rainfall": 0,
  "weather_condition": "clear",
  "visibility": 10,
  "wind_speed": 5,
  "event_holiday": ""
}
```

### Prediction Response

```json
{
  "prediction": 187,
  "congestion_level": "moderate",
  "confidence_score": 0.94,
  "segment_id": "SEG_0000",
  "timestamp": "2024-06-15 08:30:00"
}
```

## Model Performance

| Model | Expected R² Score |
|-------|------------------|
| Random Forest | 0.85 - 0.87 |
| XGBoost | 0.93 - 0.95 |
| LightGBM | 0.95 - 0.96 |
| **Stacking Ensemble (LGBM + XGB)** | **0.96 - 0.97+** |

## Feature Engineering Highlights

- **Time-based**: Hour, Day, Month, Weekend, Holiday
- **Peak Hour Indicator & Rush Hour Score**
- **Lag Features**: 1, 2, 3, 4, 6, 12 steps
- **Rolling Statistics**: Mean/Std over 3, 6, 12, 24 windows
- **Exponential Moving Average** (short and long)
- **Cyclical Encoding**: Sin/Cos for hour, day of week, month
- **Impact Scores**: Weather, Congestion, Event
- **Interaction Features**: Weather × Hour, Weather × Congestion, etc.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, LightGBM, XGBoost, Optuna, SHAP, Flask, Bootstrap, Chart.js, SQLite/PostgreSQL

## License

MIT
