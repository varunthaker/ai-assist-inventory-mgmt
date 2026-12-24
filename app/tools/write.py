"""WRITE tools: the only tools that change data.

Only agents given WRITE_TOOLS can call these.
"""

from typing import Annotated

from pydantic import Field

from app.db import get_supabase
from app.domain.approval import check_order
from app.tools.errors import ToolError
from app.tools.types import PurchaseOrder


def create_purchase_order(
    sku: Annotated[str, Field(description="SKU of the product to order.")],
    quantity: Annotated[int, Field(description="Number of units to order.")],
) -> PurchaseOrder:
    """Create a new purchase order to restock a product. This WRITES to the database:
    only call it when the user has explicitly asked to place or create an order. Before
    calling it: (1) call search_procurement_policy for the ordering rules -- approval
    limits, approved suppliers, emergency orders, ordering rules -- and follow them; (2)
    check the supplier's minimum order quantity with check_supplier_lead_time (the
    quantity must be at least that). Returns the new order's id, SKU, quantity, unit
    price, total value (EUR) and required_approver -- both calculated from the policy's
    limits; report them as given. Orders a supplier on trial or probation may not
    receive are refused. New orders are drafts ('draft'): a person must approve them
    before they are placed, so tell the user the order is waiting for approval.
    """
    sku = sku.strip().upper()
    if quantity <= 0:
        raise ToolError(f"Quantity must be positive, got {quantity}.")

    client = get_supabase()
    try:
        product = (
            client.table("products")
            .select("sku, name, unit, unit_price, suppliers(name, min_order_qty, status)")
            .eq("sku", sku)
            .limit(1)
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not look up {sku}: {type(exc).__name__}: {exc}") from exc

    if not product.data:
        raise ToolError(f"No product with SKU '{sku}'. No order was created.")

    row = product.data[0]
    supplier = row["suppliers"]
    min_qty = (supplier or {}).get("min_order_qty")
    if min_qty and quantity < min_qty:
        raise ToolError(
            f"Quantity {quantity} is below {supplier['name']}'s minimum "
            f"order quantity of {min_qty}. No order was created."
        )

    # Value and required approver come from code (app/domain/approval.py),
    # so the stored order and the agent's answer agree with the policy.
    # Only agents have this tool (the planner), so every order it creates is
    # marked as theirs: the approval inbox shows where a draft came from.
    order_values: dict = {"sku": sku, "quantity": quantity, "created_by": "agent"}
    if row["unit_price"] is not None:
        total = round(quantity * float(row["unit_price"]), 2)
        check = check_order(total, (supplier or {}).get("status") or "approved")
        if not check.allowed:
            raise ToolError(" ".join(check.reasons) + " No order was created.")
        order_values |= {
            "unit_price": row["unit_price"],
            "total_value": total,
            "required_approver": check.required_approver,
        }

    try:
        result = client.table("purchase_orders").insert(order_values).execute()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not create order: {type(exc).__name__}: {exc}") from exc

    order = result.data[0]
    return PurchaseOrder(
        order_id=order["id"],
        sku=order["sku"],
        product_name=row["name"],
        quantity=order["quantity"],
        unit=row["unit"],
        unit_price=row["unit_price"],
        total_value=order.get("total_value"),
        required_approver=order.get("required_approver"),
        status=order["status"],
        supplier_name=(supplier or {}).get("name"),
        created_at=order["created_at"],
    )
