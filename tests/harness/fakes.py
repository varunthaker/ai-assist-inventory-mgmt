"""Shared test helpers for the harness: a scripted fake LLM."""

import copy

from app.harness.types import LLMReply, ToolCall


class FakeLLM:
    """Returns the scripted replies in order and records what it was sent."""

    def __init__(self, replies: list[LLMReply]) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []

    def complete(self, messages, tools):
        # Copy: the loop keeps appending to the same list.
        self.requests.append({"messages": copy.deepcopy(messages), "tools": tools})
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        return self.replies.pop(0)


def call(id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(id=id, name=name, arguments=arguments)


def answer(text: str) -> LLMReply:
    return LLMReply(text=text)


def ask(*calls: ToolCall) -> LLMReply:
    return LLMReply(text=None, tool_calls=list(calls))
