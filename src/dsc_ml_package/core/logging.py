"""Package logging. The library never prints; callers configure handlers."""

from __future__ import annotations

import logging

ROOT = "dsc_ml_package"
logging.getLogger(ROOT).addHandler(logging.NullHandler())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT}.{name}")
