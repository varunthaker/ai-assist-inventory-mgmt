"""Purchase orders: the approval inbox and a person's decision.

    list_orders(status)                       drafts (or decided orders), newest first
    approve(order_id, decided_by, role)       draft -> approved
    reject(order_id, decided_by, role, reason) draft -> rejected

Only a person decides, through the API; no agent has a tool for it. Who may
decide an order comes from app/domain/approval.py (can_decide). The update
only matches drafts, so two people deciding at once cannot both win: the
second gets OrderNotDraft.
"""

from datetime import datetime, timezone
from typing import Any

from app.db import get_supabase
from app.domain.approval import can_decide
from app.domain.types import Role

_COLUMNS = (
    "id, sku, quantity, unit_price, total_value, required_approver, review_notes, "
    "status, created_by, created_at, decided_by, decided_at, reject_reason, products(name)"
)


class OrderNotFound(Exception):
    pass


class OrderNotDraft(Exception):
    """The order was already approved or rejected."""


class NotAllowed(Exception):
    """The person's role is below the order's required approver."""


def list_orders(status: str = "draft", client: Any = None) -> list[dict]:
    client = client or get_supabase()
    rows = (
        client.table("purchase_orders")
        .select(_COLUMNS)
        .eq("status", status)
        .order("created_at", desc=True)
        .execute()
        .data
    )
    return [_flat(r) for r in rows]


def approve(order_id: str, decided_by: str, role: Role, client: Any = None) -> dict:
    return _decide(order_id, decided_by, role, {"status": "approved"}, client)


def reject(order_id: str, decided_by: str, role: Role, reason: str, client: Any = None) -> dict:
    return _decide(order_id, decided_by, role, {"status": "rejected", "reject_reason": reason}, client)


def _decide(order_id: str, decided_by: str, role: Role, change: dict, client: Any) -> dict:
    client = client or get_supabase()
    order = _get(client, order_id)
    if order["status"] != "draft":
        raise OrderNotDraft(f"Order {order_id} is already {order['status']}.")
    if not can_decide(role, order["required_approver"]):
        needed = order["required_approver"] or "operations_director (no order value)"
        raise NotAllowed(
            f"A {role} may not decide this order: it needs {needed} "
            f"(value EUR {order['total_value']})."
        )
    updated = (
        client.table("purchase_orders")
        .update(change | {"decided_by": decided_by, "decided_at": datetime.now(timezone.utc).isoformat()})
        .eq("id", order_id)
        .eq("status", "draft")  # someone else may have decided it meanwhile
        .execute()
        .data
    )
    if not updated:
        raise OrderNotDraft(f"Order {order_id} was decided by someone else meanwhile.")
    return _get(client, order_id)


def _get(client: Any, order_id: str) -> dict:
    rows = client.table("purchase_orders").select(_COLUMNS).eq("id", order_id).execute().data
    if not rows:
        raise OrderNotFound(f"No order with id {order_id}.")
    return _flat(rows[0])


def _flat(row: dict) -> dict:
    """products(name) comes back nested; put the name on the order."""
    row = dict(row)
    row["product_name"] = (row.pop("products", None) or {}).get("name")
    row["order_id"] = row.pop("id")
    return row
