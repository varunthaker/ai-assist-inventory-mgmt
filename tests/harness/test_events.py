"""Tests for harness events: what the loop reports, in which order."""

from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from app.harness.agent import Agent
from app.harness.events import Tracer
from app.harness.loop import run_loop
from app.harness.memory import ConversationMemory
from app.harness.tools import ToolRegistry
from app.harness.types import (
    LLMFinished,
    LLMReply,
    Permission,
    RunFailed,
    RunFinished,
    RunStarted,
    ToolError,
    ToolFinished,
)
from tests.harness.fakes import FakeLLM, answer, ask, call


class Recorder:
    """A listener that keeps every event it receives."""

    def __init__(self) -> None:
        self.events: list = []

    def on_event(self, event) -> None:
        self.events.append(event)

    def kinds(self) -> list[str]:
        return [type(e).__name__ for e in self.events]


class Stock(BaseModel):
    sku: str
    quantity: int


def get_stock(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Get the stock of one product."""
    if sku != "PAL-STD-001":
        raise ToolError(f"No product with SKU '{sku}'.")
    return Stock(sku=sku, quantity=15)


REGISTRY = ToolRegistry.from_groups({Permission.READ: [get_stock]})
BOX = REGISTRY.toolbox({Permission.READ})


def run(llm, recorder, max_steps=5):
    tracer = Tracer("tester", listeners=[recorder], conversation_id="conv-1")
    return run_loop(llm, BOX, "prompt", [], "How many pallets?", max_steps=max_steps, tracer=tracer)


def test_direct_answer_events():
    rec = Recorder()
    run(FakeLLM([LLMReply(text="Hi", input_tokens=50, output_tokens=2)]), rec)
    assert rec.kinds() == ["RunStarted", "LLMFinished", "RunFinished"]
    started, llm, finished = rec.events
    assert (started.agent, started.conversation_id, started.user_message) == (
        "tester", "conv-1", "How many pallets?"
    )
    assert (llm.step, llm.input_tokens, llm.output_tokens, llm.tool_names, llm.text) == (
        1, 50, 2, [], "Hi"
    )
    assert llm.messages_sent == 2  # system + user
    assert (finished.steps, finished.stopped, finished.input_tokens) == (1, "answer", 50)


def test_tool_call_events_in_order():
    rec = Recorder()
    llm = FakeLLM([ask(call("c1", "get_stock", '{"sku": "PAL-STD-001"}')), answer("15.")])
    run(llm, rec)
    assert rec.kinds() == ["RunStarted", "LLMFinished", "ToolFinished", "LLMFinished", "RunFinished"]
    first_llm, tool = rec.events[1], rec.events[2]
    assert first_llm.tool_names == ["get_stock"]
    assert (tool.step, tool.name, tool.args, tool.error) == (
        1, "get_stock", {"sku": "PAL-STD-001"}, False
    )
    assert tool.content == '{"sku": "PAL-STD-001", "quantity": 15}'
    assert rec.events[-1].tool_calls == 1


def test_every_event_carries_the_same_agent_and_run_id():
    rec = Recorder()
    run(FakeLLM([ask(call("c1", "get_stock", '{"sku": "PAL-STD-001"}')), answer("15.")]), rec)
    assert {e.agent for e in rec.events} == {"tester"}
    assert len({e.run_id for e in rec.events}) == 1
    assert all(e.seconds >= 0 for e in rec.events if hasattr(e, "seconds"))


def test_tool_error_is_reported_and_counted():
    rec = Recorder()
    run(FakeLLM([ask(call("c1", "get_stock", '{"sku": "XYZ"}')), answer("Unknown SKU.")]), rec)
    tool = next(e for e in rec.events if isinstance(e, ToolFinished))
    assert tool.error is True
    assert tool.content == "No product with SKU 'XYZ'."
    assert rec.events[-1].tool_errors == 1


def test_max_steps_is_the_stop_reason():
    rec = Recorder()
    looping = [ask(call(f"c{i}", "get_stock", '{"sku": "PAL-STD-001"}')) for i in range(5)]
    run(FakeLLM(looping), rec, max_steps=2)
    assert isinstance(rec.events[-1], RunFinished)
    assert rec.events[-1].stopped == "max_steps"


class BrokenLLM:
    def complete(self, messages, tools) -> LLMReply:
        raise ConnectionError("API down")


def test_llm_failure_reports_run_failed_and_still_raises():
    rec = Recorder()
    with pytest.raises(ConnectionError):
        run(BrokenLLM(), rec)
    assert rec.kinds() == ["RunStarted", "RunFailed"]
    failed = rec.events[-1]
    assert isinstance(failed, RunFailed)
    assert "API down" in str(failed.error)


class CrashingListener:
    def on_event(self, event) -> None:
        raise RuntimeError("listener bug")


def test_a_crashing_listener_does_not_break_the_run():
    rec = Recorder()
    tracer = Tracer("tester", listeners=[CrashingListener(), rec])
    result = run_loop(FakeLLM([answer("Hi")]), BOX, "p", [], "q", tracer=tracer)
    assert result.answer == "Hi"
    assert rec.kinds() == ["RunStarted", "LLMFinished", "RunFinished"]  # others still get events


def test_loop_without_tracer_still_works():
    result = run_loop(FakeLLM([answer("Hi")]), BOX, "p", [], "q")
    assert result.answer == "Hi"


def test_agent_sends_events_with_its_name_conversation_and_parent():
    rec = Recorder()
    agent = Agent(
        name="planner",
        prompt="p",
        permissions={Permission.READ},
        registry=REGISTRY,
        llm=FakeLLM([answer("A"), answer("B")]),
        memory=ConversationMemory(),
        listeners=[rec],
    )
    agent.run("first", conversation_id="conv-9")
    agent.run("second", conversation_id="conv-9", parent_run_id="abc123")
    starts = [e for e in rec.events if isinstance(e, RunStarted)]
    assert [(s.agent, s.conversation_id, s.parent_run_id) for s in starts] == [
        ("planner", "conv-9", None),
        ("planner", "conv-9", "abc123"),
    ]
    assert starts[0].run_id != starts[1].run_id  # a new run id per run
    assert isinstance(rec.events[1], LLMFinished)
