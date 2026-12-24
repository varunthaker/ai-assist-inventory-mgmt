"""Reorder rules: when to order and how much.

Each product has two values set by hand (products table):
    reorder_point -- order when stock on hand + on order falls below this
    safety_stock  -- buffer still in stock when a delivery arrives

    when to order:  on hand + on order < reorder_point
    how much:       forecast over (lead time + review period) + safety_stock
                    - on hand - on order, at least the supplier's minimum

The forecast (forecast.py) is the only number that changes with demand.
Results are whole units, rounded up -- rounding down would leave the
warehouse short.
"""

import math
from collections.abc import Iterable
from datetime import date, timedelta


def _ceil(value: float) -> int:
    # Round first so float noise (e.g. 10.000000001) does not add a unit.
    return math.ceil(round(value, 6))


def order_quantity(
    forecast_total: float,
    safety_stock: int,
    on_hand: int,
    min_order_qty: int,
    on_order: int = 0,
) -> int:
    """Units to order now; forecast_total covers lead time + review period."""
    need = forecast_total + safety_stock - on_hand - on_order
    if need <= 0:
        return 0
    return max(_ceil(need), min_order_qty)


def needs_reorder(on_hand: int, on_order: int, reorder_point: int | None) -> bool:
    """True when stock on hand plus stock on order is below the reorder point.

    No reorder point (not set for this product) means
    no decision: False.
    """
    if reorder_point is None:
        return False
    return on_hand + on_order < reorder_point


def open_order_quantity(
    orders: Iterable[tuple[str, int, date]],
    today: date,
    lead_time_days: int,
) -> int:
    """Units already on order for one product: (status, quantity, created_on) rows.

    - draft: counts -- waiting for approval, so ordering again would double it.
    - approved: counts only if created within the lead time; older ones are
      assumed delivered (there is no "received" status yet).
    - rejected: never counts.
    """
    in_transit_since = today - timedelta(days=lead_time_days)
    return sum(
        quantity
        for status, quantity, created_on in orders
        if status == "draft" or (status == "approved" and created_on > in_transit_since)
    )
