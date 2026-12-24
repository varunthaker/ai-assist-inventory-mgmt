"""POST /chat and GET /chat/tools on the harness, with a fake LLM.

No API and no database: the fake LLM is scripted, and tool calls go to a small
test registry.
"""

from typing import Annotated

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

import app.agents.orchestrator as orchestrator
from app.harness.tools import ToolRegistry
from app.harness.types import LLMReply, Permission
from app.main import app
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

    def make(llm):
        monkeypatch.setattr(orchestrator, "make_llm", lambda: llm)
        monkeypatch.setattr(orchestrator, "registry", TEST_REGISTRY)
        monkeypatch.setattr(orchestrator, "_memory", orchestrator.ConversationMemory())
        monkeypatch.setattr(orchestrator, "_orchestrator", None)  # rebuilt with the fakes
        return TestClient(app)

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


def test_chat_tools_lists_the_registry():
    body = TestClient(app).get("/chat/tools").json()
    assert body["count"] == 7
    permissions = {t["name"]: t["permission"] for t in body["tools"]}
    assert permissions["create_purchase_order"] == "write"
    assert permissions["search_procurement_policy"] == "read"
    assert all(t["description"] for t in body["tools"])


def test_orchestrator_has_a_token_budget(chat):
    chat(FakeLLM([]))
    agent = orchestrator.get_orchestrator()
    assert (agent.max_steps, agent.max_tokens) == (8, 50_000)
