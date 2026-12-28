"""Logging configuration helper for the credit card fraud detection pipeline."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

LOG_FORMAT = "[%(asctime)s] %(levelname)s %(name)s:%(lineno)d - %(message)s"


def configure_logging(
    log_dir: Path | None = None,
    level: int = logging.INFO,
) -> Path | None:
    """Configure console logging and optionally write logs to a timestamped file.

    Avoids import-time filesystem side effects and never calls force=True on the
    root logger unless explicitly configured here via dedicated handlers.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)
    log_file_path: Path | None = None

    has_stream = any(
        type(h) is logging.StreamHandler for h in root_logger.handlers
    )
    if not has_stream:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file_path = log_dir / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
        resolved = log_file_path.resolve()
        has_file = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == resolved
            for h in root_logger.handlers
        )
        if not has_file:
            file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

    return log_file_path


__all__ = ["LOG_FORMAT", "configure_logging", "logging"]
