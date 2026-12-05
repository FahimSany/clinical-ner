"""Structured logging setup.

IMPORTANT (privacy): never pass raw clinical/prescription text into a log
call at INFO level or above. Use `redact()` on any field that might contain
patient-entered text before logging it. See configs/.env.example ->
ANONYMIZE_LOGS.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger.

    Log level is controlled by the LOG_LEVEL environment variable
    (default INFO). Logs go to stdout so they work the same way locally,
    in Docker, and on Colab.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        # Already configured (avoid duplicate handlers on repeated calls).
        return logger

    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def redact(text: Any, max_len: int = 0) -> str:
    """Redact potentially sensitive clinical text before logging.

    By default returns only a length/type summary, never the content.
    Only set ANONYMIZE_LOGS=false in a controlled, non-production context
    if you explicitly need to inspect raw text (e.g. local debugging with
    synthetic data).

    Args:
        text: The value that might contain clinical text.
        max_len: If > 0 and ANONYMIZE_LOGS=false, show up to this many chars.
    """
    anonymize = os.environ.get("ANONYMIZE_LOGS", "true").lower() != "false"
    if text is None:
        return "<none>"
    s = str(text)
    if anonymize:
        return f"<redacted text, length={len(s)}>"
    if max_len > 0:
        return s[:max_len] + ("..." if len(s) > max_len else "")
    return s


def get_log_dir() -> Path:
    from src.utils.config import resolve_path, load_yaml_config

    training_cfg = load_yaml_config("training.yaml")
    log_dir = resolve_path(training_cfg["logging"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir
