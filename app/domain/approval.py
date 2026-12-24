"""Ordering rules from the supplier policy (sample_docs/supplier-policy.pdf).

- Approval limits: up to EUR 1,000 no approval; up to EUR 5,000 the
  Warehouse Manager; above that the Operations Director.
- A supplier on trial may receive orders up to EUR 2,500 each.
- A supplier on probation may not receive orders above EUR 1,000.

Rules that need judgement or order history (emergency purchases, splitting
one need into several orders) are left to the order review agent.

Who may decide a draft (approve or reject): a person whose role is at least
the order's required approver -- staff < warehouse manager < operations
director. No agent can decide an order.
"""

from app.domain.types import ApprovalCheck, Approver, Role

# (upper limit in EUR, approver), checked in order.
APPROVAL_LIMITS: list[tuple[float, Approver]] = [
    (1000.00, "none"),
    (5000.00, "warehouse_manager"),
]

# Highest order value allowed per supplier status (None = no limit).
SUPPLIER_LIMITS: dict[str, float | None] = {
    "approved": None,
    "trial": 2500.00,
    "probation": 1000.00,
}


def required_approver(total_value: float) -> Approver:
    if total_value < 0:
        raise ValueError("Order value cannot be negative.")
    value = round(total_value, 2)  # cents, as on the order
    for limit, approver in APPROVAL_LIMITS:
        if value <= limit:
            return approver
    return "operations_director"


def check_order(total_value: float, supplier_status: str) -> ApprovalCheck:
    """Who must approve an order of this value, and whether the supplier may get it."""
    if supplier_status not in SUPPLIER_LIMITS:
        raise ValueError(f"Unknown supplier status '{supplier_status}'.")
    reasons = []
    limit = SUPPLIER_LIMITS[supplier_status]
    if limit is not None and round(total_value, 2) > limit:
        reasons.append(
            f"Supplier is on {supplier_status}: orders are limited to EUR {limit:,.0f} "
            f"(this order: EUR {total_value:,.2f})."
        )
    return ApprovalCheck(
        required_approver=required_approver(total_value),
        allowed=not reasons,
        reasons=reasons,
    )


# Levels: a role may decide orders whose required approver is at or below it.
_APPROVER_LEVEL: dict[str, int] = {"none": 0, "warehouse_manager": 1, "operations_director": 2}
_ROLE_LEVEL: dict[str, int] = {"staff": 0, "warehouse_manager": 1, "operations_director": 2}


def can_decide(role: Role, required: Approver | None) -> bool:
    """May a person with this role approve or reject an order needing `required`?

    An order without a required approver (no price, so no value) is treated as
    needing the highest level: it cannot be checked against the limits.
    """
    if role not in _ROLE_LEVEL:
        raise ValueError(f"Unknown role '{role}'.")
    needed = _APPROVER_LEVEL[required] if required is not None else _APPROVER_LEVEL["operations_director"]
    return _ROLE_LEVEL[role] >= needed

