"""Observability: logging for the app and tracing for every agent run.

- setup_logging() -- one log format for the app, level from LOG_LEVEL.
- LogListener -- give it to an agent (listeners=[LogListener()]) to log its
  full cycle: every LLM call and tool call, plus totals. Any agent can reuse it.
"""

from app.observability.log_listener import LogListener
from app.observability.logging import setup_logging

__all__ = ["LogListener", "setup_logging"]
