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
- An error from the LLM API itself (network, key) raises: nothing for the
  model to correct.
"""

from typing import Any

from app.harness.llm import LLM
from app.harness.tools import ToolBox
from app.harness.types import RunResult, ToolResult


def run_loop(
    llm: LLM,
    toolbox: ToolBox,
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    max_steps: int = 8,
) -> RunResult:
    new_messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    tool_results: list[ToolResult] = []
    schemas = toolbox.schemas()  # what this agent may use (hidden: everything else)
    input_tokens = output_tokens = 0

    for step in range(1, max_steps + 1):
        # Reason: the LLM sees everything so far.
        messages = [{"role": "system", "content": system_prompt}, *history, *new_messages]
        reply = llm.complete(messages, schemas)
        input_tokens += reply.input_tokens
        output_tokens += reply.output_tokens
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
            result = toolbox.execute(call.name, call.arguments)
            tool_results.append(result)
            new_messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result.content}
            )

    # Still asking for tools after max_steps LLM calls: stop.
    answer = f"I could not finish this within {max_steps} steps. Please try a narrower question."
    new_messages.append({"role": "assistant", "content": answer})
    return RunResult(
        answer=answer,
        new_messages=new_messages,
        tool_results=tool_results,
        steps=max_steps,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        stopped="max_steps",
    )
