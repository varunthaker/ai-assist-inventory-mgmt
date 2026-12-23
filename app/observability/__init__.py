"""Observability: logging for the app and tracing for every agent run.

- setup_logging() -- one log format for the app, level from LOG_LEVEL.
- AgentTraceHandler -- pass it to an agent run to log its full cycle
  (every LLM call and tool call, plus totals). Any agent can reuse it.
"""

from app.observability.logging import setup_logging
from app.observability.trace import AgentTraceHandler

__all__ = ["AgentTraceHandler", "setup_logging"]
