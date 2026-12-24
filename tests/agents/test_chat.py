"""POST /chat and GET /chat/tools on the harness, with a fake LLM.

No API and no database: the fake LLM is scripted, and tool calls go to a small
test registry.
"""

from typing import Annotated

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

import app.agents.orchestrator as orchestrator
import app.agents.workflows as workflows
from app.harness.tools import ToolRegistry
from app.harness.types import LLMReply, Permission
from app.main import app
from tests.agents.test_workflows import FAKE_TOOLS, planner_replies
from tests.harness.fakes import FakeLLM, answer, ask, call


class Stock(BaseModel):
    sku: str
    quantity: int


def get_stock_level(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Get one product's stock."""
    return Stock(sku=sku, quantity=15)


TEST_REGISTRY = ToolRegistry.from_groups({Permission.READ: [get_stock_level]})


@pytest.fixture
def chat(monkeypatch):
    """A client whose orchestrator uses the given fake LLM and the test registry."""

    def make(llm, spent_today=0.0):
        # Usage: no database -- today's cost is given, records go to a list.
        monkeypatch.setattr(orchestrator.usage, "spent_today", lambda client=None: spent_today)
        monkeypatch.setattr(orchestrator.usage, "record", lambda i, o, client=None: recorded.append((i, o)))
        monkeypatch.setattr(orchestrator, "make_llm", lambda: llm)
        monkeypatch.setattr(orchestrator, "registry", TEST_REGISTRY)
        monkeypatch.setattr(orchestrator, "_memory", orchestrator.ConversationMemory())
        monkeypatch.setattr(orchestrator, "_orchestrator", None)  # rebuilt with the fakes
        return TestClient(app)

    recorded: list[tuple[int, int]] = []
    make.recorded = recorded
    return make


def test_chat_returns_reply_and_tool_calls(chat):
    llm = FakeLLM([ask(call("c1", "get_stock_level", '{"sku": "PAL-STD-001"}')), answer("15 pallets.")])
    response = chat(llm).post("/chat", json={"message": "How many pallets?"})
    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "15 pallets."
    assert body["conversation_id"]
    assert body["tool_calls"] == [
        {
            "name": "get_stock_level",
            "args": {"sku": "PAL-STD-001"},
            "result": {"sku": "PAL-STD-001", "quantity": 15},
            "error": False,
        }
    ]
    # The orchestrator's prompt went to the LLM.
    assert llm.requests[0]["messages"][0]["content"] == orchestrator.SYSTEM_PROMPT


def test_follow_up_with_same_conversation_id_sees_the_first_turn(chat):
    llm = FakeLLM([answer("15 pallets."), answer("40 boxes.")])
    client = chat(llm)
    first = client.post("/chat", json={"message": "How many pallets?"}).json()
    client.post(
        "/chat", json={"message": "And boxes?", "conversation_id": first["conversation_id"]}
    )
    second_turn = llm.requests[1]["messages"]
    assert [m.get("content") for m in second_turn if m["role"] == "user"] == [
        "How many pallets?",
        "And boxes?",
    ]


def test_failed_tool_call_is_reported_with_its_message(chat):
    llm = FakeLLM([ask(call("c1", "get_stock_level", "{}")), answer("I need a SKU.")])
    body = chat(llm).post("/chat", json={"message": "Stock?"}).json()
    [failed] = body["tool_calls"]
    assert failed["error"] is True
    assert "Invalid arguments for get_stock_level" in failed["result"]


class BrokenLLM:
    def complete(self, messages, tools) -> LLMReply:
        raise ConnectionError("API down")


def test_llm_failure_gives_503(chat):
    response = chat(BrokenLLM()).post("/chat", json={"message": "Hi"})
    assert response.status_code == 503
    assert "ConnectionError: API down" in response.json()["detail"]


def test_chat_tools_lists_the_orchestrators_tools():
    body = TestClient(app).get("/chat/tools").json()
    permissions = {t["name"]: t["permission"] for t in body["tools"]}
    # The 7 READ tools + the plan_orders workflow; no create_purchase_order.
    assert body["count"] == 8
    assert "create_purchase_order" not in permissions
    assert permissions["plan_orders"] == "write"
    assert permissions["search_procurement_policy"] == "read"
    assert all(t["description"] for t in body["tools"])


def test_orchestrator_cannot_write_but_can_plan_orders():
    box = orchestrator.orchestrator_tools()
    assert "plan_orders" in box.names()
    assert "get_replenishment_plan" in box.names()
    result = box.execute("create_purchase_order", '{"sku": "PAL-STD-001", "quantity": 37}')
    assert result.error and "not available to this agent" in result.content


def test_chat_runs_the_plan_orders_workflow(chat, monkeypatch):
    sub_llm = FakeLLM(planner_replies("BOX") + [answer("OK - within limits.")])
    saved = {}
    monkeypatch.setattr(workflows, "make_llm", lambda: sub_llm)
    monkeypatch.setattr(workflows, "registry", FAKE_TOOLS)
    monkeypatch.setattr(workflows, "save_review_notes", lambda oid, notes: saved.update({oid: notes}) or True)

    llm = FakeLLM([ask(call("c1", "plan_orders", "{}")), answer("1 draft waiting for approval.")])
    body = chat(llm).post("/chat", json={"message": "Order what we need"}).json()

    assert body["reply"] == "1 draft waiting for approval."
    [tool_call] = body["tool_calls"]  # the orchestrator's own calls only
    assert tool_call["name"] == "plan_orders" and tool_call["error"] is False
    [draft] = tool_call["result"]["drafts"]
    assert (draft["order_id"], draft["review_notes"]) == ("po-box", "OK - within limits.")
    assert saved == {"po-box": "OK - within limits."}
    # The orchestrator saw plan_orders but not create_purchase_order.
    offered = {t["function"]["name"] for t in llm.requests[0]["tools"]}
    assert "plan_orders" in offered and "create_purchase_order" not in offered


def test_orchestrator_has_a_token_budget(chat):
    chat(FakeLLM([]))
    agent = orchestrator.get_orchestrator()
    assert (agent.max_steps, agent.max_tokens) == (8, 50_000)


def test_prompt_says_approval_is_manual_outside_the_chat():
    prompt = orchestrator.SYSTEM_PROMPT
    assert "cannot approve or reject orders, whatever the user's role" in prompt
    assert "approval is always done manually by a person in the approval inbox" in prompt
    assert "do not guess other reasons" in prompt
    # ... and the orchestrator really has no tool for it.
    names = orchestrator.orchestrator_tools().names()
    assert not any("approve" in n or "reject" in n for n in names)


def test_request_cost_is_recorded_for_all_agents(chat):
    from dataclasses import replace

    llm = FakeLLM([replace(answer("15 pallets."), input_tokens=3_000, output_tokens=200)])
    chat(llm).post("/chat", json={"message": "How many pallets?"})
    assert chat.recorded == [(3_000, 200)]


def test_daily_limit_reached_gives_429_without_calling_the_llm(chat):
    llm = FakeLLM([])  # any LLM call would fail: it has no replies
    response = chat(llm, spent_today=0.10).post("/chat", json={"message": "Hi"})
    assert response.status_code == 429
    assert "daily limit" in response.json()["detail"]
    assert llm.requests == [] and chat.recorded == []


def test_under_the_daily_limit_works(chat):
    response = chat(FakeLLM([answer("Hi!")]), spent_today=0.0999).post("/chat", json={"message": "Hi"})
    assert response.status_code == 200

