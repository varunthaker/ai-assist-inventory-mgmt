"""Data shapes the agents return."""

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from pydantic import Field as PydField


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


# Returned by the plan_orders workflow tool (app/agents/workflows.py). Pydantic,
# because a tool's result goes to the LLM as JSON with these descriptions.


class ReviewedDraft(BaseModel):
    order_id: str
    sku: str
    product_name: str
    quantity: int
    total_value: float | None = PydField(default=None, description="EUR.")
    required_approver: str | None = PydField(
        default=None, description="'none', 'warehouse_manager' or 'operations_director'."
    )
    review_notes: str = PydField(
        description="The order review agent's notes: starts with OK or CONCERN, "
        "or says why the draft was not reviewed."
    )
    notes_saved: bool = PydField(description="False if the notes could not be stored.")


class OrderPlanResult(BaseModel):
    drafts: list[ReviewedDraft] = PydField(
        description="Draft orders created now; each waits for a person to approve it."
    )
    planner_summary: str = PydField(
        description="The planner's own summary, incl. products that need an order but got none."
    )
