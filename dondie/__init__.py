"""DonDie: heart-failure mortality risk estimation (research prototype)."""

from __future__ import annotations

import logging

from flask import Flask

from .config import Config
from .model import ModelService

__version__ = "2.0.0"


def create_app(config: Config | None = None) -> Flask:
    """Build the Flask app and load the current model once, at start-up."""
    config = config or Config()
    app = Flask(__name__)
    app.config.update(config.as_flask())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app.extensions["model_service"] = ModelService(config.ARTIFACTS_DIR)

    from .routes import bp, register_error_handlers

    app.register_blueprint(bp)
    register_error_handlers(app)

    @app.context_processor
    def inject_globals():
        # Read on every render so templates see the metrics of a model swapped in by /retrain.
        return {
            "app_version": __version__,
            "model_metrics": app.extensions["model_service"].metrics,
        }

    return app
