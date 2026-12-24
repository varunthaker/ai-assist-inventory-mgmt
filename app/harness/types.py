"""Data shapes shared across the harness."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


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


# -- the LLM's reply ---------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """One tool the LLM asks for. `arguments` is JSON text, exactly as sent."""

    id: str  # the matching tool result must carry this id
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMReply:
    """What one LLM call returned: an answer (text), tool requests, or both."""

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    def to_message(self) -> dict[str, Any]:
        """The reply as an assistant message in the chat API format.

        It goes into the message list as-is: the next request must contain the
        tool calls, followed by one tool message per call.
        """
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in self.tool_calls
            ]
        return message


# -- the result of one run ---------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """Everything one run of the agent loop produced."""

    answer: str  # the final text for the user
    new_messages: list[dict[str, Any]]  # this turn only: question, tool calls, results, answer
    tool_results: list[ToolResult]  # each tool call, in order
    steps: int  # LLM calls made
    input_tokens: int
    output_tokens: int
    stopped: Literal["answer", "max_steps", "budget"]


# -- events: what the loop reports while it runs ---------------------------------
# Every event carries the agent's name and the run id; parent_run_id links a
# sub-agent's run to the run that called it (multi-agent traces).


@dataclass(frozen=True)
class RunStarted:
    agent: str
    run_id: str
    parent_run_id: str | None
    conversation_id: str | None
    user_message: str


@dataclass(frozen=True)
class LLMFinished:
    agent: str
    run_id: str
    step: int
    messages_sent: int
    input_tokens: int
    output_tokens: int
    tool_names: list[str]  # the tools it asked for; [] means it answered
    text: str | None
    seconds: float


@dataclass(frozen=True)
class ToolFinished:
    agent: str
    run_id: str
    step: int
    name: str
    args: dict[str, Any]
    error: bool
    content: str  # what went back to the LLM (result JSON or error message)
    seconds: float


@dataclass(frozen=True)
class RunFinished:
    agent: str
    run_id: str
    steps: int
    tool_calls: int
    tool_errors: int
    input_tokens: int
    output_tokens: int
    seconds: float
    stopped: str


@dataclass(frozen=True)
class RunFailed:
    agent: str
    run_id: str
    steps: int
    error: BaseException
    seconds: float


Event = RunStarted | LLMFinished | ToolFinished | RunFinished | RunFailed
