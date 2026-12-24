"""Tests for app/harness/memory.py: trimming, storage, locking."""

import threading
import time

from app.harness.memory import MAX_QUESTIONS, ConversationMemory, trim_history


def turn(n: int, with_tool: bool = False) -> list[dict]:
    """One question block: user question, (tool call + result), answer."""
    block = [{"role": "user", "content": f"q{n}"}]
    if with_tool:
        block += [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": f"c{n}", "type": "function", "function": {"name": "t", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": f"c{n}", "content": "{}"},
        ]
    block.append({"role": "assistant", "content": f"a{n}"})
    return block


def conversation(questions: int, with_tool: bool = True) -> list[dict]:
    return [m for n in range(1, questions + 1) for m in turn(n, with_tool)]


def questions_in(messages: list[dict]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "user"]


# -- C1: trimming ------------------------------------------------------------------


def test_default_keeps_five_questions():
    assert MAX_QUESTIONS == 5


def test_short_history_is_unchanged():
    messages = conversation(3)
    assert trim_history(messages, 5) == messages


def test_long_history_keeps_the_last_questions():
    trimmed = trim_history(conversation(8), 5)
    assert questions_in(trimmed) == ["q4", "q5", "q6", "q7", "q8"]


def test_trimmed_history_starts_with_a_question():
    trimmed = trim_history(conversation(8), 3)
    assert trimmed[0] == {"role": "user", "content": "q6"}


def test_every_tool_result_keeps_its_request():
    trimmed = trim_history(conversation(8), 3)
    requested = {c["id"] for m in trimmed for c in m.get("tool_calls", [])}
    answered = {m["tool_call_id"] for m in trimmed if m["role"] == "tool"}
    assert answered == requested == {"c6", "c7", "c8"}


def test_zero_questions_keeps_nothing():
    assert trim_history(conversation(3), 0) == []


def test_trimming_does_not_change_the_original_list():
    messages = conversation(8)
    before = list(messages)
    trim_history(messages, 2)
    assert messages == before


# -- C2: storage and locking -------------------------------------------------------


def test_new_conversation_loads_empty():
    assert ConversationMemory().load("new") == []


def test_save_then_load_returns_the_messages():
    memory = ConversationMemory()
    memory.save("conv-1", conversation(2))
    assert memory.load("conv-1") == conversation(2)


def test_conversations_are_kept_separate():
    memory = ConversationMemory()
    memory.save("a", turn(1))
    memory.save("b", turn(2))
    assert questions_in(memory.load("a")) == ["q1"]
    assert questions_in(memory.load("b")) == ["q2"]


def test_save_keeps_max_questions_and_load_leaves_room_for_the_new_one():
    memory = ConversationMemory(max_questions=5)
    memory.save("conv-1", conversation(8))
    # Stored: the last 5. Loaded: the last 4 -- the new question will be the 5th.
    assert questions_in(memory.load("conv-1")) == ["q5", "q6", "q7", "q8"]


def test_memory_keeps_its_own_copy():
    memory = ConversationMemory()
    messages = turn(1)
    memory.save("conv-1", messages)
    messages.append({"role": "user", "content": "changed later"})
    loaded = memory.load("conv-1")
    loaded.append({"role": "user", "content": "changed by caller"})
    assert memory.load("conv-1") == turn(1)


def run_turn(memory: ConversationMemory, conversation_id: str, question: str, log: list) -> None:
    """A fake turn: load, 'think' for a moment, save -- the lost-update risk."""
    with memory.lock(conversation_id):
        log.append(("start", conversation_id, time.monotonic()))
        history = memory.load(conversation_id)
        time.sleep(0.05)
        memory.save(
            conversation_id,
            history + [{"role": "user", "content": question}, {"role": "assistant", "content": "ok"}],
        )
        log.append(("end", conversation_id, time.monotonic()))


def test_same_conversation_runs_one_turn_at_a_time():
    memory, log = ConversationMemory(), []
    threads = [
        threading.Thread(target=run_turn, args=(memory, "conv-1", q, log)) for q in ("A", "B")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Both turns survived: the second loaded the first's turn before saving.
    assert sorted(questions_in(memory.load("conv-1"))) == ["A", "B"]
    assert [event for event, _, _ in log] == ["start", "end", "start", "end"]


def test_different_conversations_run_at_the_same_time():
    memory, log = ConversationMemory(), []
    threads = [
        threading.Thread(target=run_turn, args=(memory, cid, "q", log)) for cid in ("a", "b")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Both started before either finished: no waiting across conversations.
    assert [event for event, _, _ in log][:2] == ["start", "start"]
