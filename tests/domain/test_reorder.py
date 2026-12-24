from datetime import date

from app.domain.reorder import (
    needs_reorder,
    open_order_quantity,
    order_quantity,
)


def test_order_quantity_raised_to_supplier_minimum():
    # need = 20 + 5 - 13 = 12, below the minimum of 20
    assert order_quantity(forecast_total=20, safety_stock=5, on_hand=13, min_order_qty=20) == 20


def test_order_quantity_zero_when_enough_stock():
    assert order_quantity(forecast_total=20, safety_stock=5, on_hand=30, min_order_qty=20) == 0


def test_order_quantity_rounds_fractional_need_up():
    # need = 100.2 + 10 - 40 = 70.2 -> 71
    assert order_quantity(forecast_total=100.2, safety_stock=10, on_hand=40, min_order_qty=50) == 71


def test_order_quantity_counts_open_orders():
    # need = 100 + 10 - 40 - 50 = 20 -> raised to the minimum of 50
    assert order_quantity(forecast_total=100, safety_stock=10, on_hand=40, on_order=50, min_order_qty=50) == 50
    # open orders already cover it
    assert order_quantity(forecast_total=100, safety_stock=10, on_hand=40, on_order=80, min_order_qty=50) == 0



def test_worked_example():
    # 2.5/day, lead time 5 + review period 7 = 12 days -> forecast 30;
    # safety stock 20, minimum order 10, reorder point 33.
    assert needs_reorder(on_hand=40, on_order=0, reorder_point=33) is False  # a: no order
    assert needs_reorder(on_hand=25, on_order=0, reorder_point=33) is True  # b
    assert order_quantity(forecast_total=30, safety_stock=20, on_hand=25, min_order_qty=10) == 25
    assert needs_reorder(on_hand=25, on_order=20, reorder_point=33) is False  # c: covered
    assert order_quantity(forecast_total=30, safety_stock=20, on_hand=32, min_order_qty=10) == 18  # d


# -- when to order, and what is already on order -------------------------------

TODAY = date(2026, 12, 23)


def test_needs_reorder_below_reorder_point():
    assert needs_reorder(on_hand=15, on_order=0, reorder_point=34) is True


def test_no_reorder_at_or_above_reorder_point():
    assert needs_reorder(on_hand=34, on_order=0, reorder_point=34) is False
    assert needs_reorder(on_hand=120, on_order=0, reorder_point=105) is False


def test_open_orders_count_towards_stock():
    # 15 on hand + 37 on order = 52 >= 34: already covered
    assert needs_reorder(on_hand=15, on_order=37, reorder_point=34) is False


def test_no_reorder_point_means_no_decision():
    assert needs_reorder(on_hand=0, on_order=0, reorder_point=None) is False


def test_drafts_always_count_as_on_order():
    orders = [("draft", 40, date(2026, 1, 1))]  # even an old draft is still open
    assert open_order_quantity(orders, today=TODAY, lead_time_days=10) == 40


def test_approved_orders_count_only_within_lead_time():
    orders = [
        ("approved", 20, date(2026, 12, 20)),  # 3 days ago, lead time 10: still coming
        ("approved", 30, date(2026, 12, 13)),  # 10 days ago: arrives today -> delivered
        ("approved", 50, date(2026, 11, 1)),  # long ago: delivered
    ]
    assert open_order_quantity(orders, today=TODAY, lead_time_days=10) == 20


def test_rejected_orders_never_count():
    assert open_order_quantity([("rejected", 99, TODAY)], today=TODAY, lead_time_days=10) == 0
