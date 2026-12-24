"""Run context: what code called from inside a run can know about that run.

A tool gets only the arguments the LLM sent. A tool that starts another agent
(agent-as-tool) also needs two things from the run that called it:

    run_id   -- becomes the sub-agent's parent_run_id, so traces form a tree
    budget   -- the token budget of the whole request, shared by every agent

The loop puts both into a context variable while it runs; code it calls reads
them with current_run(). A context variable works like a global that belongs
to the current run: a nested run sets its own, and when it ends the outer
run's value is back automatically.

    orchestrator run sets    current = (a1b2, budget)
      tool reads             current_run() -> a1b2
        planner run sets     current = (c3d4, same budget)
        planner run ends  -> current = (a1b2, budget) again
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class Budget:
    """Tokens (input + output) one request may use, across all its agents.

    One object is shared, not copied: every loop that gets it adds its tokens
    here, so a sub-agent's tokens count against the same limit. limit=None
    means no limit. Agents run one after another, so no lock is needed.

    Input and output are kept apart because they are priced differently: the
    totals of a request are what its cost is calculated from.
    """

    limit: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int = 0) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    @property
    def used(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def exhausted(self) -> bool:
        return self.limit is not None and self.used >= self.limit


@dataclass(frozen=True)
class RunContext:
    run_id: str
    budget: Budget


_current: ContextVar[RunContext | None] = ContextVar("current_run", default=None)


def current_run() -> RunContext | None:
    """The run the calling code is part of, or None outside any run."""
    return _current.get()


@contextmanager
def run_context(context: RunContext) -> Iterator[RunContext]:
    """Make `context` the current run inside the with-block; restore the old one after."""
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)
