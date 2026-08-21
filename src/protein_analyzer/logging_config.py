"""Centralized logging configuration for the pipeline."""

import logging
import sys


def get_logger(name: str, verbose: bool = False) -> logging.Logger:
    """Return a configured logger that writes to stdout.

    Parameters
    ----------
    name : str
        Usually ``__name__`` of the calling module.
    verbose : bool
        If True, sets level to DEBUG; otherwise INFO.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    return logger
