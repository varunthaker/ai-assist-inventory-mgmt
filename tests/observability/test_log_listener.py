"""LogListener: harness events -> log lines (logger "app.trace")."""

import logging

import pytest

from app.harness.types import LLMFinished, RunFailed, RunFinished, RunStarted, ToolFinished
from app.observability import LogListener


class Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def logs():
    """Capture app.trace at the given level: returns [(level, message), ...]."""
    logger = logging.getLogger("app.trace")
    handler = Collect()
    logger.addHandler(handler)
    old = logger.level

    def at(level: int) -> list[tuple[str, str]]:
        logger.setLevel(level)
        return handler.records

    yield at
    logger.removeHandler(handler)
    logger.setLevel(old)


IDS = {"agent": "orchestrator", "run_id": "a1b2c3d4"}


def a_turn(tool_error: bool = False):
    return [
        RunStarted(**IDS, parent_run_id=None, conversation_id="c16288c4-xyz", user_message="What is low?"),
        LLMFinished(**IDS, step=1, messages_sent=2, input_tokens=1300, output_tokens=40,
                    tool_names=["get_stock_level"], text=None, seconds=0.9),
        ToolFinished(**IDS, step=1, name="get_stock_level", args={"sku": "XYZ" if tool_error else "PAL-STD-001"},
                     error=tool_error, content="No product with SKU 'XYZ'." if tool_error else '{"quantity": 15}',
                     seconds=0.21),
        LLMFinished(**IDS, step=2, messages_sent=4, input_tokens=1400, output_tokens=60,
                    tool_names=[], text="Pallets: 15.", seconds=1.2),
        RunFinished(**IDS, steps=2, tool_calls=1, tool_errors=int(tool_error), input_tokens=2700,
                    output_tokens=100, seconds=2.4, stopped="answer"),
    ]


def play(events):
    listener = LogListener()
    for e in events:
        listener.on_event(e)


def messages(records, level=None):
    return [r.getMessage() for r in records if level is None or r.levelno == level]


def test_info_shows_one_line_per_step(logs):
    records = logs(logging.INFO)
    play(a_turn())
    assert messages(records) == [
        '[orchestrator] run a1b2c3d4 conv=c16288c4 "What is low?"',
        "[orchestrator] llm #1 0.9s 1340 tok -> get_stock_level",
        '[orchestrator]   tool get_stock_level {"sku": "PAL-STD-001"} 0.21s ok',
        "[orchestrator] llm #2 1.2s 1460 tok -> answer",
        "[orchestrator] done a1b2c3d4 2 llm calls, 1 tool, 2800 tok (2700 in / 100 out), 2.4s",
    ]


def test_tool_error_is_a_warning(logs):
    records = logs(logging.INFO)
    play(a_turn(tool_error=True))
    assert messages(records, logging.WARNING) == [
        "[orchestrator]   tool get_stock_level {\"sku\": \"XYZ\"} 0.21s error: No product with SKU 'XYZ'."
    ]
    assert "(1 failed)" in messages(records)[-1]


def test_debug_adds_full_results_and_the_answer(logs):
    records = logs(logging.DEBUG)
    play(a_turn())
    debug = messages(records, logging.DEBUG)
    assert "[orchestrator] llm #1 sent 2 messages" in debug
    assert '[orchestrator]   result: {"quantity": 15}' in debug
    assert "[orchestrator] answer: Pallets: 15." in debug


def test_info_hides_debug_detail(logs):
    records = logs(logging.INFO)
    play(a_turn())
    assert not any("result:" in m or "answer:" in m for m in messages(records))


def test_failed_run_is_an_error(logs):
    records = logs(logging.INFO)
    play([
        RunStarted(**IDS, parent_run_id=None, conversation_id=None, user_message="Hi"),
        RunFailed(**IDS, steps=1, error=ConnectionError("API down"), seconds=0.5),
    ])
    assert messages(records, logging.ERROR) == [
        "[orchestrator] failed a1b2c3d4 at step 1 after 0.5s: ConnectionError: API down"
    ]


def test_stop_reason_and_parent_are_shown_when_relevant(logs):
    records = logs(logging.INFO)
    play([
        RunStarted(agent="planner", run_id="ffff0000", parent_run_id="a1b2c3d4",
                   conversation_id=None, user_message="Plan orders"),
        RunFinished(agent="planner", run_id="ffff0000", steps=8, tool_calls=8, tool_errors=0,
                    input_tokens=10, output_tokens=5, seconds=9.0, stopped="max_steps"),
    ])
    assert messages(records)[0] == '[planner] run ffff0000 parent=a1b2c3d4 "Plan orders"'
    assert messages(records)[1].endswith("stopped: max_steps")
    assert messages(records, logging.WARNING) == messages(records)[1:]  # an early stop is a warning
