"""Logging setup.

All modules log through ``logging.getLogger(__name__)``, which places them
under the ``spam_detector`` logger. This module attaches a console handler
and, when a file path is given, a rotating file handler to that one logger.

Message texts are never logged, only counts and file names, so the log is
safe to share.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "spam_detector"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure the project logger and return it.

    Safe to call more than once (Streamlit reruns the script on every
    interaction): existing handlers are replaced, not duplicated.

    Args:
        level: One of DEBUG, INFO, WARNING, ERROR, CRITICAL.
        log_file: Where to also write the log. If the file cannot be created,
            logging continues on the console only.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(str(level).upper())
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_file, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
            )
        except OSError as exc:
            logger.warning(
                "Could not open log file %s (%s); logging to console only.", log_file, exc
            )
        else:
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
