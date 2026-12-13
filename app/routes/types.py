"""Request and response bodies of the API (shown in /docs)."""

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, examples=["list all products"])
    conversation_id: str | None = Field(
        default=None,
        description=(
            "Continue an existing conversation. Omit to start a new one; the "
            "response returns the id to send with follow-up messages."
        ),
    )


class ToolCallInfo(BaseModel):
    """A tool the agent used, so the frontend can render its data.

    `result` is the tool's own JSON (e.g. a product list for a table, an order
    for a card, policy passages for citations). Calls with `error: true` were
    failed attempts -- often retried with corrected arguments.
    """

    name: str = Field(examples=["list_low_stock_items"])
    args: dict[str, Any] = Field(examples=[{"category": "safety"}])
    result: Any = None
    error: bool = False


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    tool_calls: list[ToolCallInfo] = Field(
        default_factory=list,
        description="Tools called this turn, in order.",
    )
