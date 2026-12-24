"""Conversation memory: what lets an agent remember earlier turns.

The LLM is stateless -- every call starts from zero. "Memory" just means the
harness stores each conversation's messages and sends them again on the next
turn, so follow-ups like "and boxes?" make sense.

    with memory.lock(conversation_id):              # one turn at a time
        history = memory.load(conversation_id)      # earlier turns
        result = run_loop(..., history=history, user_message=question)
        memory.save(conversation_id, history + result.new_messages)

Stored: user, assistant and tool messages. Never the system prompt -- it is
added fresh on every call, so prompt changes apply to running conversations.

Kept small: only the last MAX_QUESTIONS questions (counting the current one),
each with its answers and tool calls. Older ones are forgotten.

Kept in RAM: lost when the server restarts. A database store would replace
load/save only; the loop would not change.
"""

import threading
from collections import defaultdict
from typing import Any

# How many questions a conversation remembers, counting the current one.
MAX_QUESTIONS = 5


def trim_history(messages: list[dict[str, Any]], max_questions: int) -> list[dict[str, Any]]:
    """The last `max_questions` question blocks of a conversation.

    Cuts only just before a user message, so every block stays whole: a tool
    result is never separated from the assistant message that requested it
    (the API rejects a tool message without its request).
    """
    if max_questions <= 0:
        return []
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(starts) <= max_questions:
        return list(messages)
    return messages[starts[-max_questions]:]


class ConversationMemory:
    """Each conversation's messages, by conversation id, with a lock per conversation."""

    def __init__(self, max_questions: int = MAX_QUESTIONS) -> None:
        self.max_questions = max_questions
        self._conversations: dict[str, list[dict[str, Any]]] = {}
        # One lock per conversation, created on first use. defaultdict is not
        # safe to grow from several threads at once, hence _locks_guard.
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()

    def lock(self, conversation_id: str) -> threading.Lock:
        """Hold this for a whole turn (load -> run -> save).

        Without it, two requests for the same conversation (e.g. a
        double-click) would both load the same history, and the second save
        would overwrite the first turn. Other conversations never wait.
        """
        with self._locks_guard:
            return self._locks[conversation_id]

    def load(self, conversation_id: str) -> list[dict[str, Any]]:
        """Earlier turns, leaving room for the new question ([] if new).

        Returns max_questions - 1 questions: the new one makes max_questions.
        A copy, so the caller can append to it freely.
        """
        stored = self._conversations.get(conversation_id, [])
        return trim_history(stored, self.max_questions - 1)

    def save(self, conversation_id: str, messages: list[dict[str, Any]]) -> None:
        """Store the conversation, trimmed to the last max_questions questions."""
        self._conversations[conversation_id] = trim_history(list(messages), self.max_questions)
