"""get_replenishment_plan: the plan from code, as JSON for the agent (no database)."""

import json

from app.harness.types import Permission
from app.services.types import ReorderPlan
from app.tools import read
from app.tools.registry import registry


def _plan(sku, needs_order, quantity, allowed=True, reasons=()):
    return ReorderPlan(
        sku=sku,
        name=sku.title(),
        supplier="Supplier",
        on_hand=10,
        on_order=0,
        reorder_point=30,
        needs_order=needs_order,
        quantity=quantity,
        unit_price=2.0,
        total_value=quantity * 2.0 if quantity else None,
        required_approver="none" if quantity else None,
        allowed=allowed,
        reasons=list(reasons),
    )


def test_plan_is_returned_with_count_to_order(monkeypatch):
    monkeypatch.setattr(
        read,
        "plan_replenishment",
        lambda: [
            _plan("BOX", True, 25),
            _plan("TAPE", False, 0),
            _plan("VEST", True, 30, allowed=False, reasons=["Supplier limit."]),
        ],
    )
    result = registry.toolbox({Permission.READ}).execute("get_replenishment_plan", "{}")

    assert result.error is False
    assert result.data["to_order"] == 1  # only BOX: needed and allowed
    lines = {line["sku"]: line for line in result.data["lines"]}
    assert lines["BOX"]["quantity"] == 25 and lines["BOX"]["total_value"] == 50.0
    assert lines["VEST"]["allowed"] is False and lines["VEST"]["reasons"] == ["Supplier limit."]
    assert json.loads(result.content) == result.data


def test_failure_becomes_a_tool_error(monkeypatch):
    def broken():
        raise ConnectionError("database down")

    monkeypatch.setattr(read, "plan_replenishment", broken)
    result = registry.toolbox({Permission.READ}).execute("get_replenishment_plan", "{}")

    assert result.error is True
    assert "Could not calculate the replenishment plan" in result.content
    assert "database down" in result.content
