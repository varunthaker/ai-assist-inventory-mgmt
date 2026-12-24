"""Data shapes returned by the services."""

from dataclasses import dataclass, field

from app.domain.types import Approver


@dataclass(frozen=True)
class ForecastUpdate:
    """Result of updating one product's forecast from its sales history."""

    sku: str
    saved_days: int  # forecast rows saved; 0 when there was no sales history
    total: float = 0.0  # expected units over the saved days
    note: str | None = None  # why nothing was saved


@dataclass(frozen=True)
class ReorderPlan:
    """What to order for one product now. A suggestion: no order is created."""

    sku: str
    name: str
    supplier: str | None
    on_hand: int
    on_order: int
    reorder_point: int | None
    needs_order: bool
    quantity: int  # 0 when nothing needs ordering
    unit_price: float | None
    total_value: float | None
    required_approver: Approver | None
    allowed: bool  # False when a supplier limit forbids the order
    reasons: list[str] = field(default_factory=list)
