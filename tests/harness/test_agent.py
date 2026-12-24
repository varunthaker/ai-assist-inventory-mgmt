"""Tests for app/harness/agent.py with a fake LLM."""

from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from app.harness.agent import Agent
from app.harness.memory import ConversationMemory
from app.harness.tools import ToolRegistry
from app.harness.types import LLMReply, Permission
from tests.harness.fakes import FakeLLM, answer, ask, call


class Stock(BaseModel):
    sku: str
    quantity: int


def get_stock(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Get the stock of one product."""
    return Stock(sku=sku, quantity=15)


def place_order(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Place an order."""
    raise AssertionError("must never run for a READ agent")


REGISTRY = ToolRegistry.from_groups({Permission.READ: [get_stock], Permission.WRITE: [place_order]})


def make_agent(llm, memory=None, permissions=frozenset({Permission.READ}), max_steps=5):
    return Agent(
        name="tester",
        prompt="You are a test agent.",
        permissions=set(permissions),
        registry=REGISTRY,
        llm=llm,
        max_steps=max_steps,
        memory=memory,
    )


def test_agent_gets_the_toolbox_for_its_permissions():
    reader = make_agent(FakeLLM([]))
    writer = make_agent(FakeLLM([]), permissions={Permission.READ, Permission.WRITE})
    assert reader.toolbox.names() == ["get_stock"]
    assert writer.toolbox.names() == ["get_stock", "place_order"]


def test_run_uses_its_prompt_and_shows_only_its_tools():
    llm = FakeLLM([answer("Hi!")])
    result = make_agent(llm).run("Hello")
    assert result.answer == "Hi!"
    sent = llm.requests[0]
    assert sent["messages"][0] == {"role": "system", "content": "You are a test agent."}
    assert [t["function"]["name"] for t in sent["tools"]] == ["get_stock"]


def test_max_steps_is_passed_to_the_loop():
    looping = [ask(call(f"c{i}", "get_stock", '{"sku": "X"}')) for i in range(5)]
    result = make_agent(FakeLLM(looping), max_steps=2).run("Loop")
    assert (result.steps, result.stopped) == (2, "max_steps")


def test_with_memory_the_second_turn_sees_the_first():
    llm = FakeLLM(
        [
            ask(call("c1", "get_stock", '{"sku": "PAL-STD-001"}')),
            answer("15 pallets."),
            answer("Boxes: I would need to look that up."),
        ]
    )
    agent = make_agent(llm, memory=ConversationMemory())
    agent.run("How many pallets?", conversation_id="conv-1")
    agent.run("And boxes?", conversation_id="conv-1")
    second_turn = llm.requests[2]["messages"]
    assert [m["role"] for m in second_turn] == [
        "system", "user", "assistant", "tool", "assistant", "user"
    ]
    assert second_turn[1]["content"] == "How many pallets?"
    assert second_turn[-1]["content"] == "And boxes?"


def test_conversations_do_not_share_history():
    llm = FakeLLM([answer("A"), answer("B")])
    agent = make_agent(llm, memory=ConversationMemory())
    agent.run("first", conversation_id="conv-1")
    agent.run("second", conversation_id="conv-2")
    assert [m["role"] for m in llm.requests[1]["messages"]] == ["system", "user"]


def test_without_memory_every_run_starts_fresh():
    llm = FakeLLM([answer("A"), answer("B")])
    agent = make_agent(llm)  # no memory, like a sub-agent
    agent.run("first", conversation_id="conv-1")
    agent.run("second", conversation_id="conv-1")
    assert [m["role"] for m in llm.requests[1]["messages"]] == ["system", "user"]


def test_agent_with_memory_needs_a_conversation_id():
    agent = make_agent(FakeLLM([answer("A")]), memory=ConversationMemory())
    with pytest.raises(ValueError, match="conversation_id"):
        agent.run("Hello")


class BrokenLLM:
    def complete(self, messages, tools) -> LLMReply:
        raise ConnectionError("API down")


def test_failed_turn_saves_nothing():
    memory = ConversationMemory()
    good = make_agent(FakeLLM([answer("A")]), memory=memory)
    good.run("first", conversation_id="conv-1")
    broken = make_agent(BrokenLLM(), memory=memory)
    with pytest.raises(ConnectionError):
        broken.run("second", conversation_id="conv-1")
    # Only the first turn is remembered; no half-finished second turn.
    assert [m["content"] for m in memory.load("conv-1") if m["role"] == "user"] == ["first"]


# Extra tools: single tools granted by name, outside the permission groups.


def report() -> Stock:
    """A workflow tool only one agent gets."""
    return Stock(sku="ALL", quantity=0)


def test_extra_tool_is_added_without_its_group():
    from app.harness.tools import Tool

    extra = Tool.from_function(report, Permission.WRITE)
    llm = FakeLLM([ask(call("c1", "report", "{}")), answer("done")])
    agent = Agent(
        name="t", prompt="p", permissions={Permission.READ}, registry=REGISTRY, llm=llm,
        extra_tools=[extra],
    )
    # READ group + the one extra tool; the rest of WRITE (place_order) stays out.
    assert set(agent.toolbox.names()) == {"get_stock", "report"}
    result = agent.run("q")
    assert {t["function"]["name"] for t in llm.requests[0]["tools"]} == {"get_stock", "report"}
    assert result.tool_results[0].error is False
    assert agent.toolbox.execute("place_order", '{"sku": "X"}').error is True


def test_other_agents_do_not_get_the_extra_tool():
    assert "report" not in make_agent(FakeLLM([])).toolbox.names()


def test_extra_tool_name_must_not_clash():
    from app.harness.tools import Tool

    with pytest.raises(ValueError, match="get_stock"):
        Agent(
            name="t", prompt="p", permissions={Permission.READ}, registry=REGISTRY,
            llm=FakeLLM([]), extra_tools=[Tool.from_function(get_stock, Permission.READ)],
        )
