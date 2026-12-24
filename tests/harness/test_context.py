"""Run context: the current run id and a token budget shared across agents."""

import json
from dataclasses import replace
from typing import Annotated

from pydantic import BaseModel, Field

from app.harness.agent import Agent
from app.harness.context import Budget, current_run
from app.harness.tools import ToolRegistry
from app.harness.types import LLMReply, Permission
from tests.harness.fakes import FakeLLM, answer, ask, call


class Seen(BaseModel):
    run_id: str | None
    used: int | None


def whoami(note: Annotated[str, Field(description="Anything.")] = "") -> Seen:
    """Report the current run."""
    run = current_run()
    return Seen(run_id=run.run_id if run else None, used=run.budget.used if run else None)


REGISTRY = ToolRegistry.from_groups({Permission.READ: [whoami]})


class _RecordWhoami:
    """Listener: records the run id whoami reported inside a run."""

    def __init__(self, out: list[str]) -> None:
        self.out = out

    def on_event(self, event) -> None:
        if type(event).__name__ == "ToolFinished" and event.name == "whoami":
            self.out.append(json.loads(event.content)["run_id"])


def agent(llm, **kwargs) -> Agent:
    return Agent(name="t", prompt="p", permissions={Permission.READ}, registry=REGISTRY, llm=llm, **kwargs)


def tokens(reply: LLMReply, n: int) -> LLMReply:
    return replace(reply, input_tokens=n)


def test_no_current_run_outside_a_run():
    assert current_run() is None


def test_a_tool_sees_the_run_that_called_it():
    llm = FakeLLM([tokens(ask(call("c1", "whoami", "{}")), 100), answer("ok")])
    result = agent(llm).run("q")
    seen = result.tool_results[0].data
    assert seen["run_id"] and len(seen["run_id"]) == 8
    assert seen["used"] == 100  # the first LLM call already counted
    assert current_run() is None  # cleared after the run


def test_nested_run_restores_the_outer_run():
    # The inner agent calls whoami, so we see which run it was in.
    inner_seen: list[str] = []
    inner = agent(FakeLLM([ask(call("i1", "whoami", "{}")), answer("inner done")]))
    inner.listeners = [_RecordWhoami(inner_seen)]

    class Report(BaseModel):
        outer_before: str
        inner_saw: str
        outer_after: str

    def delegate() -> Report:
        """Run the inner agent."""
        before = current_run().run_id
        inner.run("sub task", parent_run_id=before, budget=current_run().budget)
        return Report(outer_before=before, inner_saw=inner_seen[0], outer_after=current_run().run_id)

    registry = ToolRegistry.from_groups({Permission.READ: [delegate]})
    outer = Agent(
        name="outer", prompt="p", permissions={Permission.READ}, registry=registry,
        llm=FakeLLM([ask(call("c1", "delegate", "{}")), answer("all done")]),
    )
    data = outer.run("q").tool_results[0].data
    assert data["outer_before"] == data["outer_after"]  # restored after the inner run
    assert data["inner_saw"] != data["outer_before"]  # the inner run had its own id


def test_agents_share_one_budget():
    budget = Budget(50_000)
    first = agent(FakeLLM([tokens(answer("a"), 40_000)]))
    assert first.run("q", budget=budget).stopped == "answer"
    assert budget.used == 40_000

    second_llm = FakeLLM([tokens(ask(call("c1", "whoami", "{}")), 20_000), answer("never")])
    result = agent(second_llm).run("q", budget=budget)
    # 40k + 20k >= 50k: stops before its 2nd call, though it alone used 20k
    assert result.stopped == "budget"
    assert "50,000 tokens" in result.answer
    assert len(second_llm.requests) == 1
    assert (budget.used, result.input_tokens) == (60_000, 20_000)


def test_shared_budget_wins_over_the_agents_own_limit():
    budget = Budget(None)  # no limit for the whole request
    llm = FakeLLM([tokens(ask(call("c1", "whoami", "{}")), 30_000), answer("done")])
    assert agent(llm, max_tokens=10_000).run("q", budget=budget).stopped == "answer"


def test_without_a_shared_budget_each_run_gets_its_own():
    a = agent(FakeLLM([tokens(answer("a"), 9_000)]), max_tokens=10_000)
    b_llm = FakeLLM([tokens(ask(call("c1", "whoami", "{}")), 9_000), answer("b")])
    b = agent(b_llm, max_tokens=10_000)
    a.run("q")
    assert b.run("q").stopped == "answer"  # a's tokens do not count for b


def test_budget_keeps_input_and_output_apart():
    budget = Budget(None)
    llm = FakeLLM([replace(ask(call("c1", "whoami", "{}")), input_tokens=1_000, output_tokens=50),
                   replace(answer("done"), input_tokens=1_200, output_tokens=30)])
    agent(llm).run("q", budget=budget)
    assert (budget.input_tokens, budget.output_tokens, budget.used) == (2_200, 80, 2_280)
