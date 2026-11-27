"""Runtime settings, read from environment variables (see `.env.example`)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    ARTIFACTS_DIR: Path = field(default_factory=lambda: Path(
        os.environ.get("DONDIE_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")))
    # Retraining is disabled unless an admin token is set.
    ADMIN_TOKEN: str | None = field(default_factory=lambda: os.environ.get("DONDIE_ADMIN_TOKEN") or None)
    SECRET_KEY: str = field(default_factory=lambda: os.environ.get("SECRET_KEY") or secrets.token_hex(32))
    MAX_CONTENT_LENGTH: int = field(
        default_factory=lambda: int(os.environ.get("DONDIE_MAX_UPLOAD_MB", "5")) * 1024 * 1024)
    TESTING: bool = False

    def as_flask(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}
