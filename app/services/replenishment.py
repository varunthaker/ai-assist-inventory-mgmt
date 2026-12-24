"""Replenishment service: update forecasts and suggest orders.

    update_forecasts()    sales_history -> forecasts (next 28 days per product)
    plan_replenishment()  products + sales + open orders -> what to order now

Reorder point and safety stock are set per product (products table); the
forecast is the only number that changes with demand. Both functions only
read and write data; every number comes from app/domain. Run them with
`python -m scripts.update_forecasts`; the planner agent (step 4) will call the
same functions.
"""

from datetime import date, datetime, timedelta, timezone
from typing import Any

from app.db import get_supabase
from app.domain.approval import check_order
from app.domain.forecast import WEEKS, forecast
from app.domain.reorder import needs_reorder, open_order_quantity, order_quantity
from app.services.types import ForecastUpdate, ReorderPlan

FORECAST_MODEL = "weekday_moving_average"
FORECAST_DAYS = 28  # stored ahead; covers the longest lead time + review period

# Sales history the forecast needs: the last 8 weeks.
_HISTORY_DAYS = WEEKS * 7

_PRODUCT_SELECT = (
    "sku, name, quantity, unit_price, reorder_point, safety_stock, "
    "suppliers(name, lead_time_days, min_order_qty, review_period_days, status)"
)


def load_history(client: Any, sku: str, today: date) -> dict[date, int]:
    """Daily sales of one SKU for the window the calculations need."""
    since = today - timedelta(days=_HISTORY_DAYS)
    rows = (
        client.table("sales_history")
        .select("sale_date, quantity")
        .eq("sku", sku)
        .gte("sale_date", since.isoformat())
        .lt("sale_date", today.isoformat())
        .execute()
        .data
    )
    return {date.fromisoformat(r["sale_date"]): r["quantity"] for r in rows}


def _update_one(client: Any, sku: str, today: date) -> ForecastUpdate:
    history = load_history(client, sku, today)
    if not history:
        return ForecastUpdate(sku, saved_days=0, note="No sales in the last 8 weeks.")
    points = forecast(history, days=FORECAST_DAYS, start=today)
    now = datetime.now(timezone.utc).isoformat()
    client.table("forecasts").upsert(
        [
            {
                "sku": sku,
                "forecast_date": p.day.isoformat(),
                "quantity": round(p.quantity, 2),
                "model": FORECAST_MODEL,
                "created_at": now,
            }
            for p in points
        ],
        on_conflict="sku,forecast_date,model",
    ).execute()
    return ForecastUpdate(sku, saved_days=len(points), total=sum(p.quantity for p in points))


def update_forecasts(client: Any = None, today: date | None = None) -> list[ForecastUpdate]:
    """Forecast the next 28 days for every product and save them."""
    client = client or get_supabase()
    today = today or date.today()
    products = client.table("products").select("sku").order("sku").execute().data
    return [_update_one(client, p["sku"], today) for p in products]


def _open_orders(client: Any, sku: str) -> list[tuple[str, int, date]]:
    rows = (
        client.table("purchase_orders")
        .select("status, quantity, created_at")
        .eq("sku", sku)
        .in_("status", ["draft", "approved"])
        .execute()
        .data
    )
    return [
        (r["status"], r["quantity"], datetime.fromisoformat(r["created_at"]).date())
        for r in rows
    ]


def _plan_one(client: Any, product: dict, today: date) -> ReorderPlan:
    supplier = product.get("suppliers") or {}
    lead_time = supplier.get("lead_time_days") or 0
    on_hand = product["quantity"]
    on_order = (
        open_order_quantity(_open_orders(client, product["sku"]), today, lead_time)
        if lead_time
        else 0
    )
    rop = product.get("reorder_point")
    base = dict(
        sku=product["sku"],
        name=product["name"],
        supplier=supplier.get("name"),
        on_hand=on_hand,
        on_order=on_order,
        reorder_point=rop,
        unit_price=product.get("unit_price"),
    )
    if not needs_reorder(on_hand, on_order, rop):
        reasons = [] if rop is not None else ["No reorder point set for this product."]
        return ReorderPlan(
            **base,
            needs_order=False,
            quantity=0,
            total_value=None,
            required_approver=None,
            allowed=True,
            reasons=reasons,
        )

    history = load_history(client, product["sku"], today)
    horizon = lead_time + (supplier.get("review_period_days") or 0)
    if not history:
        return ReorderPlan(
            **base,
            needs_order=True,
            quantity=0,
            total_value=None,
            required_approver=None,
            allowed=False,
            reasons=["Below the reorder point, but no recent sales to forecast from."],
        )
    forecast_total = sum(p.quantity for p in forecast(history, days=horizon, start=today))
    quantity = order_quantity(
        forecast_total,
        product.get("safety_stock") or 0,
        on_hand,
        supplier.get("min_order_qty") or 0,
        on_order=on_order,
    )
    price = product.get("unit_price")
    if price is None:
        return ReorderPlan(
            **base,
            needs_order=True,
            quantity=quantity,
            total_value=None,
            required_approver=None,
            allowed=False,
            reasons=["No unit price: the order value and approval cannot be checked."],
        )
    total = round(quantity * float(price), 2)
    check = check_order(total, supplier.get("status") or "approved")
    return ReorderPlan(
        **base,
        needs_order=True,
        quantity=quantity,
        total_value=total,
        required_approver=check.required_approver,
        allowed=check.allowed,
        reasons=check.reasons,
    )


def plan_replenishment(client: Any = None, today: date | None = None) -> list[ReorderPlan]:
    """What to order now, per product. Only suggests -- creates no orders.

    Uses each product's reorder point and safety stock and a fresh forecast.
    """
    client = client or get_supabase()
    today = today or date.today()
    products = client.table("products").select(_PRODUCT_SELECT).order("sku").execute().data
    return [_plan_one(client, p, today) for p in products]
