"""
Centralised, colour-coded logging for the Stock Price Prediction project.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

# Reconfigure standard streams to UTF-8 on Windows to prevent UnicodeEncodeErrors
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

try:
    import colorlog
    _HAS_COLORLOG = True
except ImportError:
    _HAS_COLORLOG = False


def get_logger(
    name: str = "stock_prediction",
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    Return a named logger with console + optional file handlers.

    Parameters
    ----------
    name : str
        Logger name (usually ``__name__``).
    level : int
        Logging level (default INFO).
    log_file : Path, optional
        If given, also write to this file.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if logger.handlers:            # already configured
        return logger

    logger.setLevel(level)
    logger.propagate = False

    # ── Console Handler ──────────────────────────────────────────────
    if _HAS_COLORLOG:
        fmt = (
            "%(log_color)s%(asctime)s %(levelname)-8s%(reset)s "
            "%(cyan)s%(name)s%(reset)s › %(message)s"
        )
        formatter = colorlog.ColoredFormatter(
            fmt,
            datefmt="%H:%M:%S",
            log_colors={
                "DEBUG": "white",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red",
            },
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)-8s %(name)s › %(message)s",
            datefmt="%H:%M:%S",
        )

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # ── File Handler ─────────────────────────────────────────────────
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(name)s › %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(fh)

    return logger


# ── Project-wide root logger ─────────────────────────────────────────
from src.config import LOGS_DIR  # noqa: E402

project_log_file = LOGS_DIR / "stock_prediction.log"

log = get_logger(
    name="stock_prediction",
    level=logging.INFO,
    log_file=project_log_file,
)
