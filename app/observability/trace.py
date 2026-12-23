"""AgentTraceHandler: logs one agent turn from the user's message to the answer.

LangChain calls a "callback handler" at each point of an agent run. This one
turns those calls into log lines:

    [orchestrator] turn 7f3a conv=abc "Is PAL-STD-001 low?"
    [orchestrator] llm #1 1.4s 812 tok -> get_stock_level
    [orchestrator]   tool get_stock_level {"sku": "PAL-STD-001"} 0.21s ok
    [orchestrator] llm #2 2.1s 1430 tok -> answer
    [orchestrator] done 7f3a 2 llm calls, 1 tool, 2242 tok, 3.6s

Use one handler per turn (it adds up that turn's totals):

    trace = AgentTraceHandler("orchestrator")
    trace.start_turn(conversation_id, user_message)
    await agent.ainvoke(..., config={"callbacks": [trace]})
    trace.end_turn()

The agent code does not change to use it, so every agent can reuse it. Other
handlers (e.g. Langfuse's) can go in the same callbacks list later.

What is logged: INFO gives one short line per step; DEBUG adds the message
sent to the model, its full answer and full tool results. Nothing from
settings or .env passes through here, so keys are never logged.
"""

import json
import logging
import time
import uuid
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from app.observability.types import TurnStats

logger = logging.getLogger("app.trace")

# At INFO, long values are cut to this many characters.
_SHORT = 200


def _short(text: str, limit: int = _SHORT) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class AgentTraceHandler(BaseCallbackHandler):
    # Run the callbacks right away, in order, instead of in a thread pool --
    # otherwise log lines can come out of order.
    run_inline = True

    def __init__(self, agent_name: str) -> None:
        self.agent = agent_name
        self.turn_id = uuid.uuid4().hex[:4]
        self.stats = TurnStats()
        self._turn_started = 0.0
        self._started: dict[UUID, float] = {}  # run_id -> start time
        self._tools: dict[UUID, tuple[str, str]] = {}  # run_id -> (tool name, args)

    def _log(self, level: int, message: str) -> None:
        logger.log(level, "[%s] %s", self.agent, message)

    def _elapsed(self, run_id: UUID) -> float:
        return time.perf_counter() - self._started.pop(run_id, time.perf_counter())

    # -- turn (called by the agent code) -----------------------------------

    def start_turn(self, conversation_id: str, user_message: str) -> None:
        self._turn_started = time.perf_counter()
        self._log(
            logging.INFO,
            f'turn {self.turn_id} conv={conversation_id[:8]} "{_short(user_message, 120)}"',
        )

    def end_turn(self, error: BaseException | None = None) -> TurnStats:
        s = self.stats
        s.seconds = time.perf_counter() - self._turn_started
        summary = (
            f"{s.llm_calls} llm call{'s' * (s.llm_calls != 1)}, "
            f"{s.tool_calls} tool{'s' * (s.tool_calls != 1)}"
            + (f" ({s.tool_errors} failed)" if s.tool_errors else "")
            + f", {s.tokens} tok ({s.input_tokens} in / {s.output_tokens} out), {s.seconds:.1f}s"
        )
        if error is None:
            self._log(logging.INFO, f"done {self.turn_id} {summary}")
        else:
            self._log(
                logging.ERROR,
                f"failed {self.turn_id} after {summary}: {type(error).__name__}: {_short(error)}",
            )
        return s

    # -- LLM calls -----------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._started[run_id] = time.perf_counter()
        self.stats.llm_calls += 1
        if logger.isEnabledFor(logging.DEBUG):
            sent = messages[0] if messages else []
            last = sent[-1] if sent else None
            self._log(
                logging.DEBUG,
                f"llm #{self.stats.llm_calls} sending {len(sent)} messages; last: "
                f"{getattr(last, 'type', '?')} {getattr(last, 'content', '')!s}",
            )

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        seconds = self._elapsed(run_id)
        message = response.generations[0][0].message if response.generations else None
        usage = getattr(message, "usage_metadata", None) or {}
        tokens_in = usage.get("input_tokens", 0)
        tokens_out = usage.get("output_tokens", 0)
        self.stats.input_tokens += tokens_in
        self.stats.output_tokens += tokens_out

        tool_calls = getattr(message, "tool_calls", None) or []
        decided = ", ".join(tc["name"] for tc in tool_calls) if tool_calls else "answer"
        self._log(
            logging.INFO,
            f"llm #{self.stats.llm_calls} {seconds:.1f}s {tokens_in + tokens_out} tok -> {decided}",
        )
        if not tool_calls and logger.isEnabledFor(logging.DEBUG):
            self._log(logging.DEBUG, f"answer: {getattr(message, 'content', '')}")

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        seconds = self._elapsed(run_id)
        self._log(
            logging.ERROR,
            f"llm #{self.stats.llm_calls} failed after {seconds:.1f}s: "
            f"{type(error).__name__}: {_short(error)}",
        )

    # -- tool calls ------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._started[run_id] = time.perf_counter()
        name = serialized.get("name", "?")
        args = json.dumps(inputs, ensure_ascii=False) if inputs is not None else input_str
        self._tools[run_id] = (name, args)
        self.stats.tool_calls += 1
        # The INFO line is written when the tool finishes, with its time and
        # outcome -- one line per call even when the model runs several at once.
        self._log(logging.DEBUG, f"  tool {name} started {args}")

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        seconds = self._elapsed(run_id)
        name, args = self._tools.pop(run_id, ("?", ""))
        content = getattr(output, "content", output)
        # A ToolError or invalid arguments arrive here as a message with
        # status "error" -- the model gets the message and can retry.
        if getattr(output, "status", None) == "error":
            self.stats.tool_errors += 1
            self._log(
                logging.WARNING,
                f"  tool {name} {_short(args)} {seconds:.2f}s error: {_short(content)}",
            )
            return
        self._log(logging.INFO, f"  tool {name} {_short(args)} {seconds:.2f}s ok")
        if logger.isEnabledFor(logging.DEBUG):
            self._log(logging.DEBUG, f"  result: {content}")

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        # Only unexpected crashes get here (a bug in a tool); they end the turn.
        seconds = self._elapsed(run_id)
        name, args = self._tools.pop(run_id, ("?", ""))
        self.stats.tool_errors += 1
        self._log(
            logging.ERROR,
            f"  tool {name} {_short(args)} crashed after {seconds:.2f}s: "
            f"{type(error).__name__}: {_short(error)}",
        )
