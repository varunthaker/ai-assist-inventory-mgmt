"""Data shapes shared across the harness."""

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Permission(str, Enum):
    """What a tool may do. Each agent is given a set of these."""

    READ = "read"  # look at data or documents, change nothing
    WRITE = "write"  # change data


class ToolError(Exception):
    """An expected tool failure the LLM should see and can react to.

    Raise it for problems with the request, not bugs: an unknown SKU, a
    quantity below the supplier minimum. Its message goes to the LLM as the
    tool's result, so the LLM can explain it or retry with better arguments.
    Any other exception is treated as a bug (logged with its traceback).
    """


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one tool call -- success or failure, never an exception."""

    name: str  # the tool the LLM asked for
    args: dict[str, Any]  # parsed arguments ({} if they could not be parsed)
    content: str  # what goes back to the LLM: JSON text, or the error message
    data: Any  # the result as Python data (None on error)
    error: bool

