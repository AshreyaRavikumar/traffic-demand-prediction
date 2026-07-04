#!/bin/bash
# Deployment script for Traffic Demand Prediction System
set -e

echo "================================================"
echo " Traffic Demand Prediction - Deployment Script"
echo "================================================"

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

echo "[1/5] Checking Python version..."
python3 --version || { echo "Python 3 required"; exit 1; }

echo "[2/5] Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "Virtual environment created"
fi
source venv/bin/activate

echo "[3/5] Installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "[4/5] Generating dataset and training models..."
python scripts/train.py

echo "[5/5] Starting Flask server..."
echo ""
echo "================================================"
echo "  Deployment Complete!"
echo "  API:      http://localhost:5000"
echo "  Dashboard: http://localhost:5000/dashboard"
echo "  Health:    http://localhost:5000/api/health"
echo "================================================"
echo ""

gunicorn --bind 0.0.0.0:5000 --workers 4 --timeout 120 "api.app:app"
