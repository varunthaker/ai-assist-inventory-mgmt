"""Data shapes for observability."""

from dataclasses import dataclass


@dataclass
class TurnStats:
    """Totals for one agent turn (one user message, start to final answer)."""

    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens
