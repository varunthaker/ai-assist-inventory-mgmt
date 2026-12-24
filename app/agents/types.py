"""Data shapes the agents return."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    """One tool the agent called during a turn, with what it got back."""

    name: str
    args: dict[str, Any]
    result: Any = None  # the tool's data, or the error message the LLM saw
    error: bool = False


@dataclass
class AgentReply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
