"""Structured logging — colored console output via rich."""
from __future__ import annotations

import logging
import sys
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler

_console = Console(stderr=True)


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Returns a logger with Rich formatting."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    handler = RichHandler(
        console=_console,
        show_time=True,
        show_path=False,
        markup=True,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(level or logging.INFO)
    logger.propagate = False
    return logger
