"""DonDie: heart-failure mortality risk estimation (research prototype)."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask
from matplotlib import style

from .charts import STYLE
from .model import RISK_CUTS, ModelService
from .routes import bp

__version__ = "2.0.0"


def create_app(**config) -> Flask:
    """Settings come from DONDIE_* environment variables (see `.env.example`), then from `config`."""
    app = Flask(__name__)
    app.config.update(ARTIFACTS_DIR=Path(__file__).parent.parent / "artifacts", ADMIN_TOKEN=None,
                      MAX_CONTENT_LENGTH=5 * 2**20)
    app.config.from_prefixed_env("DONDIE")
    app.config.update(config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    style.use(STYLE)

    app.extensions["model_service"] = ModelService(app.config["ARTIFACTS_DIR"])
    app.register_blueprint(bp)

    @app.context_processor
    def inject_globals():
        # Read on every render so templates see the metrics of a model swapped in by /retrain.
        return {
            "model_metrics": app.extensions["model_service"].metrics,
            "risk_cuts": [round(cut * 100) for cut in RISK_CUTS],
        }

    return app
