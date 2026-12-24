"""Planner and reviewer: configuration of the harness Agent (fake LLM, no database)."""

from pydantic import BaseModel

from app.agents.planner import make_planner
from app.agents.reviewer import make_reviewer
from app.harness.tools import ToolRegistry
from app.harness.types import Permission
from tests.harness.fakes import FakeLLM, answer, ask, call

READ_NAMES = {
    "list_products",
    "get_stock_level",
    "list_low_stock_items",
    "check_supplier_lead_time",
    "get_demand_forecast",
    "get_replenishment_plan",
    "search_procurement_policy",
}


def test_planner_has_read_and_write_tools_and_no_memory():
    planner = make_planner(FakeLLM([]))
    assert planner.name == "planner"
    assert set(planner.toolbox.names()) == READ_NAMES | {"create_purchase_order"}
    assert planner.memory is None


def test_reviewer_can_read_but_never_write():
    reviewer = make_reviewer(FakeLLM([]))
    assert reviewer.name == "reviewer"
    assert set(reviewer.toolbox.names()) == READ_NAMES
    assert reviewer.memory is None
    # Hidden from the LLM, and refused if asked for anyway.
    result = reviewer.toolbox.execute("create_purchase_order", '{"sku": "X", "quantity": 1}')
    assert result.error and "not available to this agent" in result.content


# A planner run against fake tools: plan -> one draft -> summary.
class Plan(BaseModel):
    to_order: int
    lines: list[dict]


class Draft(BaseModel):
    order_id: str
    sku: str
    quantity: int


created: list[tuple[str, int]] = []


def get_replenishment_plan() -> Plan:
    """Fake plan."""
    return Plan(to_order=1, lines=[{"sku": "BOX", "needs_order": True, "allowed": True, "quantity": 225}])


def create_purchase_order(sku: str, quantity: int) -> Draft:
    """Fake order."""
    created.append((sku, quantity))
    return Draft(order_id="po-1", sku=sku, quantity=quantity)


FAKE_TOOLS = ToolRegistry.from_groups(
    {Permission.READ: [get_replenishment_plan], Permission.WRITE: [create_purchase_order]}
)


def test_planner_turns_the_plan_into_drafts():
    created.clear()
    llm = FakeLLM(
        [
            ask(call("c1", "get_replenishment_plan", "{}")),
            ask(call("c2", "create_purchase_order", '{"sku": "BOX", "quantity": 225}')),
            answer("Draft po-1: BOX x 225."),
        ]
    )
    result = make_planner(llm, registry=FAKE_TOOLS).run("Create the draft orders needed now.")

    assert result.stopped == "answer"
    assert created == [("BOX", 225)]
    # The planner starts from its own prompt and the brief only: no chat history.
    first = llm.requests[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    assert "replenishment planner" in first[0]["content"]
