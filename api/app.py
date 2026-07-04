import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import datetime

from flask import Flask
from flask_cors import CORS
from api.routes import api_bp
from src.utils import logger


def create_app():
    app = Flask(__name__)
    CORS(app)

    app.config["SECRET_KEY"] = (
        "traffic-demand-prediction-secret-key-change-in-production"
    )
    app.config["JSON_SORT_KEYS"] = False
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.context_processor
    def inject_now():
        return {"now": datetime.now}

    app.register_blueprint(api_bp)

    logger.info("Traffic Demand Prediction API initialized")
    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
