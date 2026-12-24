"""Token budget per run: stop before the next LLM call once the budget is used."""

from typing import Annotated

from pydantic import BaseModel, Field

from app.harness.agent import Agent
from app.harness.loop import run_loop
from app.harness.tools import ToolRegistry
from app.harness.types import LLMReply, Permission
from tests.harness.fakes import FakeLLM, call


class Stock(BaseModel):
    sku: str
    quantity: int


def get_stock(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Get the stock of one product."""
    return Stock(sku=sku, quantity=15)


REGISTRY = ToolRegistry.from_groups({Permission.READ: [get_stock]})
BOX = REGISTRY.toolbox({Permission.READ})


def tool_step(i: int, tokens: int) -> LLMReply:
    return LLMReply(
        text=None,
        tool_calls=[call(f"c{i}", "get_stock", '{"sku": "PAL-STD-001"}')],
        input_tokens=tokens,
        output_tokens=0,
    )


def test_run_stops_before_the_next_call_once_the_budget_is_used():
    llm = FakeLLM([tool_step(i, 30_000) for i in range(5)])
    result = run_loop(llm, BOX, "p", [], "q", max_steps=8, max_tokens=50_000)
    # step 1: 30k (under), step 2: 60k (over) -> no step 3
    assert len(llm.requests) == 2
    assert (result.steps, result.stopped, result.input_tokens) == (2, "budget", 60_000)
    assert "50,000 tokens" in result.answer
    # Step 2's tool still ran, so every tool call has its result (valid history).
    assert len(result.tool_results) == 2
    assert [m["role"] for m in result.new_messages][-3:] == ["assistant", "tool", "assistant"]
    assert result.new_messages[-1] == {"role": "assistant", "content": result.answer}


def test_an_answer_that_crosses_the_budget_is_still_returned():
    llm = FakeLLM([tool_step(1, 30_000), LLMReply(text="15 pallets.", input_tokens=40_000)])
    result = run_loop(llm, BOX, "p", [], "q", max_tokens=50_000)
    assert (result.answer, result.stopped) == ("15 pallets.", "answer")


def test_run_under_the_budget_is_unaffected():
    llm = FakeLLM([tool_step(1, 1_000), LLMReply(text="15 pallets.", input_tokens=1_000)])
    result = run_loop(llm, BOX, "p", [], "q", max_tokens=50_000)
    assert (result.answer, result.stopped, result.steps) == ("15 pallets.", "answer", 2)


def test_no_budget_means_no_token_limit():
    llm = FakeLLM([tool_step(1, 10**9), LLMReply(text="done")])
    assert run_loop(llm, BOX, "p", [], "q").stopped == "answer"


def test_agent_passes_its_budget_to_the_loop():
    llm = FakeLLM([tool_step(i, 30_000) for i in range(5)])
    agent = Agent(
        name="t", prompt="p", permissions={Permission.READ}, registry=REGISTRY,
        llm=llm, max_tokens=50_000,
    )
    assert agent.run("q").stopped == "budget"
