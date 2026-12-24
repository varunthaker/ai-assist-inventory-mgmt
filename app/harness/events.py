"""Events: the loop reports what happens; listeners decide what to do with it.

The observer pattern. The loop knows nothing about logs, files or Langfuse --
it only announces events (app/harness/types.py):

    RunStarted -> LLMFinished -> ToolFinished ... -> RunFinished (or RunFailed)

Listeners receive them: a log listener today (app/observability/), maybe a
Langfuse or audit listener later -- without changing the loop.

A Tracer belongs to one run. It gives the run an id, stamps every event with
the agent's name and that id, and protects the run from its listeners: a
listener that raises is logged and skipped, never allowed to break the chat.
"""

import logging
import uuid
from typing import Any, Protocol

from app.harness.types import Event

logger = logging.getLogger(__name__)


class Listener(Protocol):
    def on_event(self, event: Event) -> None: ...


class Tracer:
    def __init__(
        self,
        agent: str,
        listeners: list[Listener] | tuple[Listener, ...] = (),
        parent_run_id: str | None = None,
        conversation_id: str | None = None,
    ) -> None:
        self.agent = agent
        self.run_id = uuid.uuid4().hex[:8]
        self.parent_run_id = parent_run_id
        self.conversation_id = conversation_id
        self.listeners = list(listeners)

    def emit(self, event_type: type, **fields: Any) -> None:
        """Build the event (adding agent and run id) and hand it to every listener."""
        if not self.listeners:
            return
        event = event_type(agent=self.agent, run_id=self.run_id, **fields)
        for listener in self.listeners:
            try:
                listener.on_event(event)
            except Exception:
                logger.exception("Listener %s failed on %s", type(listener).__name__, event_type.__name__)
