"""LogListener: turns harness events into log lines (logger "app.trace").

    [orchestrator] run a1b2c3d4 conv=c16288c4 "What is running low?"
    [orchestrator] llm #1 0.9s 1340 tok -> list_low_stock_items
    [orchestrator]   tool list_low_stock_items {} 0.31s ok
    [orchestrator] llm #2 2.1s 1557 tok -> answer
    [orchestrator] done a1b2c3d4 2 llm calls, 1 tool, 2917 tok (2766 in / 151 out), 3.4s

Levels (LOG_LEVEL in .env):
    INFO     one line per LLM call and tool call, a summary per run
    WARNING  tool errors, runs stopped early (max_steps)
    ERROR    failed runs (e.g. the LLM API is down)
    DEBUG    also full tool results and the final answer

Every line starts with [agent], so with several agents you can see which one
did what. Nothing from settings or .env passes through here, so keys are
never logged.
"""

import json
import logging

from app.harness.types import Event, LLMFinished, RunFailed, RunFinished, RunStarted, ToolFinished

logger = logging.getLogger("app.trace")

# At INFO, long values are cut to this many characters.
_SHORT = 200


def _short(text: object, limit: int = _SHORT) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' * (n != 1)}"


class LogListener:
    def on_event(self, event: Event) -> None:
        if isinstance(event, RunStarted):
            parts = [f"run {event.run_id}"]
            if event.parent_run_id:
                parts.append(f"parent={event.parent_run_id}")
            elif event.conversation_id:
                parts.append(f"conv={event.conversation_id[:8]}")
            parts.append(f'"{_short(event.user_message, 120)}"')
            self._log(event, logging.INFO, " ".join(parts))

        elif isinstance(event, LLMFinished):
            self._log(event, logging.DEBUG, f"llm #{event.step} sent {event.messages_sent} messages")
            decided = ", ".join(event.tool_names) or "answer"
            tokens = event.input_tokens + event.output_tokens
            self._log(event, logging.INFO, f"llm #{event.step} {event.seconds:.1f}s {tokens} tok -> {decided}")
            if not event.tool_names:
                self._log(event, logging.DEBUG, f"answer: {event.text}")

        elif isinstance(event, ToolFinished):
            args = _short(json.dumps(event.args, ensure_ascii=False))
            if event.error:
                self._log(event, logging.WARNING,
                          f"  tool {event.name} {args} {event.seconds:.2f}s error: {_short(event.content)}")
            else:
                self._log(event, logging.INFO, f"  tool {event.name} {args} {event.seconds:.2f}s ok")
                self._log(event, logging.DEBUG, f"  result: {event.content}")

        elif isinstance(event, RunFinished):
            summary = (
                f"{_plural(event.steps, 'llm call')}, {_plural(event.tool_calls, 'tool')}"
                + (f" ({event.tool_errors} failed)" if event.tool_errors else "")
                + f", {event.input_tokens + event.output_tokens} tok"
                f" ({event.input_tokens} in / {event.output_tokens} out), {event.seconds:.1f}s"
            )
            if event.stopped == "answer":
                self._log(event, logging.INFO, f"done {event.run_id} {summary}")
            else:
                self._log(event, logging.WARNING, f"done {event.run_id} {summary}, stopped: {event.stopped}")

        elif isinstance(event, RunFailed):
            self._log(event, logging.ERROR,
                      f"failed {event.run_id} at step {event.steps} after {event.seconds:.1f}s: "
                      f"{type(event.error).__name__}: {_short(event.error)}")

    @staticmethod
    def _log(event: Event, level: int, message: str) -> None:
        if logger.isEnabledFor(level):
            logger.log(level, "[%s] %s", event.agent, message)
