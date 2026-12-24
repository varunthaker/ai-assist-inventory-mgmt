"""Tests for app/harness/loop.py with a fake LLM (scripted replies, no API)."""

from typing import Annotated

from pydantic import BaseModel, Field

from app.harness.loop import run_loop
from app.harness.tools import ToolRegistry
from app.harness.types import LLMReply, Permission, ToolCall, ToolError
from tests.harness.fakes import FakeLLM


# -- test tools --------------------------------------------------------------------


class Stock(BaseModel):
    sku: str
    quantity: int


def get_stock(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Get the stock of one product."""
    if sku != "PAL-STD-001" and sku != "PKG-BOX-002":
        raise ToolError(f"No product with SKU '{sku}'.")
    return Stock(sku=sku, quantity=15 if sku == "PAL-STD-001" else 40)


def place_order(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Place an order."""
    raise AssertionError("must never run in a READ-only box")


BOX = ToolRegistry.from_groups(
    {Permission.READ: [get_stock], Permission.WRITE: [place_order]}
).toolbox({Permission.READ})


def call(id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(id=id, name=name, arguments=arguments)


def run(llm, max_steps=5, history=None):
    return run_loop(
        llm=llm,
        toolbox=BOX,
        system_prompt="You are a test assistant.",
        history=history or [],
        user_message="How many pallets?",
        max_steps=max_steps,
    )


# -- tests -------------------------------------------------------------------------


def test_direct_answer_takes_one_step():
    llm = FakeLLM([LLMReply(text="Hello!", input_tokens=50, output_tokens=3)])
    result = run(llm)
    assert result.answer == "Hello!"
    assert (result.steps, result.stopped, result.tool_results) == (1, "answer", [])
    # What the LLM was sent: system, user, and the tool schemas.
    assert llm.requests[0]["messages"] == [
        {"role": "system", "content": "You are a test assistant."},
        {"role": "user", "content": "How many pallets?"},
    ]
    assert [t["function"]["name"] for t in llm.requests[0]["tools"]] == ["get_stock"]


def test_one_tool_call_then_answer():
    llm = FakeLLM(
        [
            LLMReply(text=None, tool_calls=[call("c1", "get_stock", '{"sku": "PAL-STD-001"}')]),
            LLMReply(text="15 pallets."),
        ]
    )
    result = run(llm)
    assert result.answer == "15 pallets."
    assert result.steps == 2
    assert [(r.name, r.data) for r in result.tool_results] == [
        ("get_stock", {"sku": "PAL-STD-001", "quantity": 15})
    ]
    # Step 2 was sent the tool request and its result, matched by id.
    second = llm.requests[1]["messages"]
    assert second[2]["role"] == "assistant"
    assert second[2]["tool_calls"][0]["id"] == "c1"
    assert second[3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"sku": "PAL-STD-001", "quantity": 15}',
    }


def test_several_tool_calls_in_one_reply_each_get_a_result():
    llm = FakeLLM(
        [
            LLMReply(
                text=None,
                tool_calls=[
                    call("c1", "get_stock", '{"sku": "PAL-STD-001"}'),
                    call("c2", "get_stock", '{"sku": "PKG-BOX-002"}'),
                ],
            ),
            LLMReply(text="15 pallets, 40 boxes."),
        ]
    )
    result = run(llm)
    tool_messages = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert len(result.tool_results) == 2


def test_tool_error_goes_back_and_the_llm_can_correct_itself():
    llm = FakeLLM(
        [
            LLMReply(text=None, tool_calls=[call("c1", "get_stock", '{"sku": "PALLET"}')]),
            LLMReply(text=None, tool_calls=[call("c2", "get_stock", '{"sku": "PAL-STD-001"}')]),
            LLMReply(text="15 pallets."),
        ]
    )
    result = run(llm)
    assert result.answer == "15 pallets."
    assert [r.error for r in result.tool_results] == [True, False]
    # The error was an observation: step 2 saw it as the tool's result.
    assert llm.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "No product with SKU 'PALLET'.",
    }


def test_forbidden_tool_is_refused_and_the_run_continues():
    llm = FakeLLM(
        [
            LLMReply(text=None, tool_calls=[call("c1", "place_order", '{"sku": "PAL-STD-001"}')]),
            LLMReply(text="I cannot place orders."),
        ]
    )
    result = run(llm)
    assert result.answer == "I cannot place orders."
    assert result.tool_results[0].error is True
    assert "not available to this agent" in llm.requests[1]["messages"][-1]["content"]


def test_endless_tool_calls_stop_at_max_steps():
    looping = [
        LLMReply(text=None, tool_calls=[call(f"c{i}", "get_stock", '{"sku": "PAL-STD-001"}')])
        for i in range(10)
    ]
    llm = FakeLLM(looping)
    result = run(llm, max_steps=3)
    assert (result.steps, result.stopped) == (3, "max_steps")
    assert len(llm.requests) == 3  # no 4th LLM call
    assert "3 steps" in result.answer
    assert result.new_messages[-1] == {"role": "assistant", "content": result.answer}


def test_tokens_are_added_up_over_all_steps():
    llm = FakeLLM(
        [
            LLMReply(
                text=None,
                tool_calls=[call("c1", "get_stock", '{"sku": "PAL-STD-001"}')],
                input_tokens=100,
                output_tokens=10,
            ),
            LLMReply(text="15 pallets.", input_tokens=130, output_tokens=5),
        ]
    )
    result = run(llm)
    assert (result.input_tokens, result.output_tokens) == (230, 15)


def test_history_is_sent_and_new_messages_hold_only_this_turn():
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    llm = FakeLLM(
        [
            LLMReply(text=None, tool_calls=[call("c1", "get_stock", '{"sku": "PAL-STD-001"}')]),
            LLMReply(text="15 pallets."),
        ]
    )
    result = run(llm, history=history)
    assert llm.requests[0]["messages"][1:3] == history
    # user question, assistant tool request, tool result, final answer
    assert [m["role"] for m in result.new_messages] == ["user", "assistant", "tool", "assistant"]
    assert history == [  # the caller's list is not modified
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
