"""Structured logging helper for HMR."""

from __future__ import annotations

import logging
import os
import sys

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "recsys", level: str | int | None = None) -> logging.Logger:
    """Return a consistently formatted logger without duplicate handlers."""
    logger = logging.getLogger(name)
    resolved_level = (
        level
        if level is not None
        else os.environ.get("RECSYS_LOG_LEVEL", "INFO").upper()
    )
    logger.setLevel(resolved_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False

    return logger
