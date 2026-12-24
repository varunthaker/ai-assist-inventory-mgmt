"""Try the harness loop live: real LLM, real tools, step by step.

    python -m scripts.try_loop "What is running low?"

Uses a READ-only toolbox, so it can never create or change anything. /chat is
not involved. Prints every step: what the LLM asked for, what the tool
returned, the final answer, and the tokens used.
"""

import json
import sys

from app.config import settings
from app.harness.llm import OpenAIChat
from app.harness.loop import run_loop
from app.harness.types import Permission
from app.tools.registry import registry

SYSTEM_PROMPT = (
    "You are a warehouse inventory assistant. Always call a tool to get real "
    "data rather than guessing. Answer clearly and concisely; use a short "
    "table when showing several products. If a tool returns an error, fix "
    "your arguments or tell the user what went wrong."
)


def short(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What is running low?"
    settings.validate()
    settings.validate_openai()

    llm = OpenAIChat(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url or None,
        reasoning_effort=settings.openai_reasoning_effort or None,
        temperature=0,
    )
    toolbox = registry.toolbox({Permission.READ})

    print(f"model: {settings.openai_model}   tools: {len(toolbox.names())} (READ only)")
    print(f"user:  {question}\n")
    result = run_loop(llm, toolbox, SYSTEM_PROMPT, [], question, max_steps=8)

    # Walk through this turn's messages: assistant -> tool results -> assistant ...
    step = 0
    for message in result.new_messages[1:]:
        if message["role"] == "assistant":
            step += 1
            for c in message.get("tool_calls", []):
                print(f"step {step}  LLM  -> {c['function']['name']}({c['function']['arguments']})")
            if message.get("content") and not message.get("tool_calls"):
                print(f"step {step}  LLM  -> answer")
        elif message["role"] == "tool":
            print(f"        tool -> {short(message['content'])}")

    errors = sum(r.error for r in result.tool_results)
    print(f"\n{result.answer}\n")
    print(
        f"steps: {result.steps}   tool calls: {len(result.tool_results)} ({errors} errors)   "
        f"tokens: {result.input_tokens:,} in / {result.output_tokens:,} out   "
        f"stopped: {result.stopped}"
    )


if __name__ == "__main__":
    main()
