"""Logging setup for the whole app.

Levels are thresholds: LOG_LEVEL=INFO shows INFO, WARNING and ERROR;
LOG_LEVEL=DEBUG shows all of those plus DEBUG detail (full tool results,
message text).

Only our own code ("app.*" loggers) follows LOG_LEVEL. Libraries
(httpx, openai, langchain, ...) stay at WARNING, so DEBUG shows our agent
detail rather than every HTTP request.
"""

import logging

from app.config import settings

_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
_DATE_FORMAT = "%H:%M:%S"

_NOISY_LIBRARIES = ("httpx", "httpcore", "openai", "langchain", "langgraph", "urllib3", "hpack")


def setup_logging() -> None:
    """Configure the "app" logger. Safe to call more than once."""
    app_logger = logging.getLogger("app")
    level = settings.log_level
    unknown = level not in ("DEBUG", "INFO", "WARNING", "ERROR")
    app_logger.setLevel("INFO" if unknown else level)
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        app_logger.addHandler(handler)
    # Our handler prints it; don't also pass it to the root logger.
    app_logger.propagate = False

    for name in _NOISY_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)

    if unknown:
        app_logger.warning("Unknown LOG_LEVEL %r; using INFO.", level)
