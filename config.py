"""Configuration for the debate app.

Values come from real environment variables first, then from an optional
.env file (KEY=value lines) in this project's root. See .env.example.
"""

from __future__ import annotations

import os
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when required configuration is missing; message is user-facing."""


def _load_env_file() -> None:
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # setdefault: a real environment variable wins over the file
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_env_file()


def openai_base_url() -> str | None:
    return os.environ.get("OPENAI_BASE_URL") or None


def openai_api_key() -> str:
    # Many local OpenAI-compatible servers accept any key
    return os.environ.get("OPENAI_API_KEY") or "not-needed"


def default_model() -> str | None:
    return os.environ.get("OPENAI_MODEL") or None
