"""Data shapes for the domain calculations."""

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

# Who must approve an order, from the policy's approval limits.
Approver = Literal["none", "warehouse_manager", "operations_director"]

# Role of the person deciding an order. Staff may decide orders that need no
# approval; each approver may also decide everything below their level.
Role = Literal["staff", "warehouse_manager", "operations_director"]

# Supplier status, from the policy: new suppliers start on trial; poor
# performers go on probation.
SupplierStatus = Literal["approved", "trial", "probation"]


@dataclass(frozen=True)
class ForecastPoint:
    day: date
    quantity: float  # expected units sold that day


@dataclass(frozen=True)
class ApprovalCheck:
    required_approver: Approver
    allowed: bool  # False when a supplier limit forbids the order
    reasons: list[str] = field(default_factory=list)  # why it is not allowed
