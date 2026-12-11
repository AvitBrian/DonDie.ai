"""Runtime settings, read from environment variables (see `.env.example`)."""

from __future__ import annotations

import os
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _artifacts_dir() -> Path:
    return Path(os.environ.get("DONDIE_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))


def _admin_token() -> str | None:
    # An empty variable counts as unset.
    return os.environ.get("DONDIE_ADMIN_TOKEN") or None


def _secret_key() -> str:
    # Without SECRET_KEY each start gets a new random key.
    return os.environ.get("SECRET_KEY") or secrets.token_hex(32)


def _max_upload_bytes() -> int:
    return int(os.environ.get("DONDIE_MAX_UPLOAD_MB", "5")) * 1024 * 1024


@dataclass
class Config:
    ARTIFACTS_DIR: Path = field(default_factory=_artifacts_dir)
    # Retraining is disabled unless an admin token is set.
    ADMIN_TOKEN: str | None = field(default_factory=_admin_token)
    SECRET_KEY: str = field(default_factory=_secret_key)
    MAX_CONTENT_LENGTH: int = field(default_factory=_max_upload_bytes)
    TESTING: bool = False

    def as_flask(self) -> dict:
        """The settings as a dict for `app.config.update`."""
        return asdict(self)
