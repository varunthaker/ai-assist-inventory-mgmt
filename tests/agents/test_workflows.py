"""plan_orders: planner -> reviewer per draft -> notes saved (fake LLM, no database)."""

import re
from dataclasses import replace

import pytest
from pydantic import BaseModel

import app.agents.workflows as workflows
from app.harness.agent import Agent
from app.harness.tools import ToolRegistry
from app.harness.types import Permission, ToolError
from app.observability import LogListener
from tests.harness.fakes import FakeLLM, answer, ask, call


class Plan(BaseModel):
    to_order: int


class Draft(BaseModel):
    order_id: str
    sku: str
    product_name: str
    quantity: int
    total_value: float
    required_approver: str


def get_replenishment_plan() -> Plan:
    """Fake plan."""
    return Plan(to_order=2)


def create_purchase_order(sku: str, quantity: int) -> Draft:
    """Fake order; VEST is refused like a supplier limit would."""
    if sku == "VEST":
        raise ToolError("Supplier on probation: max EUR 1,000.")
    return Draft(
        order_id=f"po-{sku.lower()}", sku=sku, product_name=sku.title(), quantity=quantity,
        total_value=quantity * 1.2, required_approver="none",
    )


def search_procurement_policy(query: str) -> Plan:
    """Fake policy search."""
    return Plan(to_order=0)


FAKE_TOOLS = ToolRegistry.from_groups(
    {
        Permission.READ: [get_replenishment_plan, search_procurement_policy],
        Permission.WRITE: [create_purchase_order],
    }
)


def planner_replies(*skus):
    """Planner: plan -> one create per SKU (in one step) -> summary."""
    creates = [call(f"p{i}", "create_purchase_order", f'{{"sku": "{s}", "quantity": 100}}') for i, s in enumerate(skus)]
    replies = [ask(call("p", "get_replenishment_plan", "{}"))]
    if creates:
        replies.append(ask(*creates))
    replies.append(answer("Planner summary."))
    return replies


@pytest.fixture
def workflow(monkeypatch):
    """Run plan_orders with one scripted LLM for all agents; record saved notes."""
    saved: dict[str, str] = {}

    def make(replies):
        llm = FakeLLM(replies)
        monkeypatch.setattr(workflows, "make_llm", lambda: llm)
        monkeypatch.setattr(workflows, "registry", FAKE_TOOLS)
        monkeypatch.setattr(
            workflows, "save_review_notes", lambda oid, notes: saved.setdefault(oid, notes) is not None
        )
        return llm

    make.saved = saved
    return make


def test_drafts_are_reviewed_one_by_one_and_notes_saved(workflow):
    llm = workflow(
        planner_replies("BOX", "VEST", "PAL")
        + [answer("OK - within limits."), answer("CONCERN - check emergency rule.")]
    )
    result = workflows.plan_orders()

    # VEST was refused, so it is no draft and gets no review.
    assert [d.sku for d in result.drafts] == ["BOX", "PAL"]
    assert [d.review_notes for d in result.drafts] == ["OK - within limits.", "CONCERN - check emergency rule."]
    assert workflow.saved == {"po-box": "OK - within limits.", "po-pal": "CONCERN - check emergency rule."}
    assert all(d.notes_saved for d in result.drafts)
    assert result.planner_summary == "Planner summary."
    assert llm.replies == []  # exactly 3 planner calls + 2 reviewer calls


def test_reviewer_gets_only_the_drafts_facts(workflow):
    llm = workflow(planner_replies("BOX") + [answer("OK")])
    workflows.plan_orders()
    review_request = llm.requests[-1]["messages"]
    assert [m["role"] for m in review_request] == ["system", "user"]
    assert "review one draft purchase order" in review_request[0]["content"]
    assert '"order_id": "po-box"' in review_request[1]["content"]
    assert "Planner summary" not in review_request[1]["content"]


def test_nothing_to_order_means_no_reviews(workflow):
    llm = workflow(planner_replies())
    result = workflows.plan_orders()
    assert result.drafts == [] and workflow.saved == {}
    assert llm.replies == []


def orchestrator_with_tool(replies, max_tokens=None) -> Agent:
    """An orchestrator-like agent: no groups, only the plan_orders tool."""
    return Agent(
        name="orchestrator", prompt="p", permissions=set(), registry=FAKE_TOOLS,
        llm=FakeLLM(replies), extra_tools=[workflows.plan_orders_tool], max_tokens=max_tokens,
        listeners=[LogListener()],
    )


def test_sub_agents_are_children_of_the_calling_run(workflow, caplog):
    workflow(planner_replies("BOX") + [answer("OK")])
    outer = orchestrator_with_tool([ask(call("o1", "plan_orders", "{}")), answer("1 draft.")])
    with caplog.at_level("INFO", logger="app.trace"):
        result = outer.run("Order what we need")

    assert result.answer == "1 draft."
    starts = [r.getMessage() for r in caplog.records if " run " in r.getMessage()]
    outer_id = re.search(r"\[orchestrator\] run (\w+)", starts[0]).group(1)
    assert any(m.startswith("[planner] run") and f"parent={outer_id}" in m for m in starts)
    assert any(m.startswith("[reviewer] run") and f"parent={outer_id}" in m for m in starts)


def test_one_budget_for_all_agents(workflow):
    replies = planner_replies("BOX", "PAL")
    replies[1] = replace(replies[1], input_tokens=60_000)  # the planner's create step
    llm = workflow(replies)
    outer = orchestrator_with_tool(
        [ask(call("o1", "plan_orders", "{}")), answer("never reached")], max_tokens=50_000
    )
    result = outer.run("Order what we need")

    data = result.tool_results[0].data
    # The drafts exist, but the budget was gone before any review.
    assert [d["sku"] for d in data["drafts"]] == ["BOX", "PAL"]
    assert all(d["review_notes"].startswith("Not reviewed: the request's token budget") for d in data["drafts"])
    assert workflow.saved["po-box"].startswith("Not reviewed")
    assert "budget" in data["planner_summary"]  # the planner itself stopped on it
    # ... and the orchestrator stops too: one budget for the whole request.
    assert result.stopped == "budget"
    assert len(llm.replies) == 1  # the planner's summary was never requested


def test_plan_orders_is_a_write_tool_with_no_arguments():
    schema = workflows.plan_orders_tool.schema()["function"]
    assert schema["name"] == "plan_orders"
    assert schema["parameters"]["properties"] == {}
    assert workflows.plan_orders_tool.permission is Permission.WRITE
    assert "approve" in schema["description"]
