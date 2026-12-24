"""Request and response bodies of the API (shown in /docs)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.types import Role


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


# Purchase orders: approval inbox and decisions (app/routes/purchase_orders.py)

OrderStatus = Literal["draft", "approved", "rejected"]


class PurchaseOrderOut(BaseModel):
    order_id: str
    sku: str
    product_name: str | None = None
    quantity: int
    unit_price: float | None = None
    total_value: float | None = Field(default=None, description="EUR.")
    required_approver: str | None = Field(
        default=None, description="'none', 'warehouse_manager' or 'operations_director'."
    )
    review_notes: str | None = Field(default=None, description="From the order review agent.")
    status: OrderStatus
    created_by: str
    created_at: str
    decided_by: str | None = None
    decided_at: str | None = None
    reject_reason: str | None = None


class OrderList(BaseModel):
    status: OrderStatus
    count: int
    orders: list[PurchaseOrderOut]


class Decider(BaseModel):
    """Who decides. Taken from the request for now (no login yet): the API
    trusts it. With a login, name and role come from the user's account."""

    decided_by: str = Field(..., min_length=1, examples=["Anna Schmidt"])
    role: Role = Field(
        ...,
        description="staff: orders needing no approval; warehouse_manager: up to EUR 5,000; "
        "operations_director: all orders.",
    )


class ApproveRequest(Decider):
    pass


class RejectRequest(Decider):
    reason: str = Field(..., min_length=1, examples=["Order splits one need to stay under the limit."])
