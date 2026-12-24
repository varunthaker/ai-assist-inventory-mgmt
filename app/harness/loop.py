"""The agent loop: Reason -> Act -> Observe, until the LLM answers.

    messages = [system prompt, history..., user question]
    repeat up to max_steps:
        reply = LLM(messages, tool schemas)          # Reason
        if no tool calls: return reply.text          # done
        for each tool call:
            result = toolbox.execute(...)            # Act (never raises)
            add result as a "tool" message           # Observe
    stop: too many steps

The whole state of an agent is this list of messages, sent again in full on
every call -- the LLM itself remembers nothing.

Rules:
- A tool error is an observation, not a crash: it goes back to the LLM, which
  can correct itself (e.g. look up the right SKU and try again).
- Every tool call gets exactly one tool message with its tool_call_id; the API
  rejects the next request otherwise.
- max_steps stops a model that keeps calling tools forever.
- The token budget limits cost: once the budget is used, the run stops
  before the next LLM call. The budget is either given (shared with the run
  that started this one, app/harness/context.py) or made from max_tokens.
  Checked before a call -- not right after a reply --
  so the last tool calls always have their results and the saved history
  stays valid. An answer that crosses the budget is still returned.
- An error from the LLM API itself (network, key) raises: nothing for the
  model to correct.
- Every step is reported as an event (app/harness/events.py) for logging.
- While it runs, the run is the "current run" (run id + budget), so a tool
  that starts another agent can pass both on (app/harness/context.py).
"""

import time
from typing import Any

from app.harness.context import Budget, RunContext, run_context
from app.harness.events import Tracer
from app.harness.llm import LLM
from app.harness.tools import ToolBox
from app.harness.types import (
    LLMFinished,
    RunFailed,
    RunFinished,
    RunResult,
    RunStarted,
    ToolFinished,
    ToolResult,
)


def run_loop(
    llm: LLM,
    toolbox: ToolBox,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    max_steps: int = 8,
    tracer: Tracer | None = None,
    max_tokens: int | None = None,
    budget: Budget | None = None,
) -> RunResult:
    """Run one turn. Events go to the tracer's listeners (none if no tracer).

    budget: a shared budget (from the run that started this one); it wins.
    max_tokens: otherwise, a budget for this run alone; None = no limit.
    """
    tracer = tracer or Tracer("agent")
    budget = budget if budget is not None else Budget(max_tokens)
    started = time.perf_counter()
    tracer.emit(
        RunStarted,
        parent_run_id=tracer.parent_run_id,
        conversation_id=tracer.conversation_id,
        user_message=user_message,
    )
    state = {"steps": 0}
    try:
        with run_context(RunContext(run_id=tracer.run_id, budget=budget)):
            result = _loop(
                llm, toolbox, system_prompt, history, user_message, max_steps, budget, tracer, state
            )
    except Exception as exc:  # the LLM API failed: report it, then let it raise
        tracer.emit(RunFailed, steps=state["steps"], error=exc, seconds=time.perf_counter() - started)
        raise
    tracer.emit(
        RunFinished,
        steps=result.steps,
        tool_calls=len(result.tool_results),
        tool_errors=sum(r.error for r in result.tool_results),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        seconds=time.perf_counter() - started,
        stopped=result.stopped,
    )
    return result


def _loop(
    llm: LLM,
    toolbox: ToolBox,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    max_steps: int,
    budget: Budget,
    tracer: Tracer,
    state: dict[str, int],
) -> RunResult:
    new_messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    tool_results: list[ToolResult] = []
    schemas = toolbox.schemas()  # what this agent may use (hidden: everything else)
    input_tokens = output_tokens = 0

    def stop(answer: str, steps: int, reason: str) -> RunResult:
        new_messages.append({"role": "assistant", "content": answer})
        return RunResult(
            answer=answer,
            new_messages=new_messages,
            tool_results=tool_results,
            steps=steps,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            stopped=reason,
        )

    for step in range(1, max_steps + 1):
        # Budget: checked before each LLM call (after the previous tools ran,
        # which may have been sub-agents spending the same budget).
        if budget.exhausted:
            return stop(
                f"I stopped because this request used its budget of {budget.limit:,} tokens. "
                "Please try a narrower question.",
                step - 1,
                "budget",
            )
        state["steps"] = step
        # Reason: the LLM sees everything so far.
        messages = [{"role": "system", "content": system_prompt}, *history, *new_messages]
        t0 = time.perf_counter()
        reply = llm.complete(messages, schemas)
        tracer.emit(
            LLMFinished,
            step=step,
            messages_sent=len(messages),
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            tool_names=[c.name for c in reply.tool_calls],
            text=reply.text,
            seconds=time.perf_counter() - t0,
        )
        input_tokens += reply.input_tokens
        output_tokens += reply.output_tokens
        budget.add(reply.input_tokens + reply.output_tokens)
        new_messages.append(reply.to_message())

        if not reply.tool_calls:  # an answer, no more tools: done
            return RunResult(
                answer=reply.text or "",
                new_messages=new_messages,
                tool_results=tool_results,
                steps=step,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                stopped="answer",
            )

        # Act + Observe: run each requested tool, send each result back.
        for call in reply.tool_calls:
            t0 = time.perf_counter()
            result = toolbox.execute(call.name, call.arguments)
            tracer.emit(
                ToolFinished,
                step=step,
                name=result.name,
                args=result.args,
                error=result.error,
                content=result.content,
                seconds=time.perf_counter() - t0,
            )
            tool_results.append(result)
            new_messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result.content}
            )

    # Still asking for tools after max_steps LLM calls: stop.
    return stop(
        f"I could not finish this within {max_steps} steps. Please try a narrower question.",
        max_steps,
        "max_steps",
    )
