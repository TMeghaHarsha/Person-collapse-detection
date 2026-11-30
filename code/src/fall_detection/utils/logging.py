"""Consistent console logging for local and batch audit runs."""

import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure one concise logger format for command-line scripts."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"invalid log level: {level}")
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
