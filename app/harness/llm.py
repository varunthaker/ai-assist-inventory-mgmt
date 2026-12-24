"""The LLM, behind one small interface.

The loop only needs one method: complete(messages, tools) -> LLMReply. It is
given an LLM instead of creating one (dependency injection), so tests can hand
it a fake that returns scripted replies -- no API cost, same result every time.

OpenAIChat is the real one: the official `openai` package, no framework. It
works with any OpenAI-compatible API (OpenAI, Groq, Ollama, ...) via base_url.
Messages use the chat API format directly (dicts with role system / user /
assistant / tool), so nothing needs converting.
"""

from typing import Any, Protocol

from openai import OpenAI

from app.harness.types import LLMReply, ToolCall

OPENAI_URL = "https://api.openai.com/v1"


class LLM(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply:
        """Send the conversation and the tool schemas; return the model's reply."""
        ...


class OpenAIChat:
    """An OpenAI-compatible chat model.

    Settings are passed in (not read from config) so the harness stays generic.
    Options left as None are not sent: some models reject reasoning_effort,
    others reject temperature.

    The URL is always passed explicitly: given none, the openai package falls
    back to the OPENAI_BASE_URL environment variable, and an empty or stale
    value there (e.g. a Groq URL) would silently break or redirect calls.
    """

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        client: Any = None,  # tests pass a fake client here
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self._client = client or OpenAI(api_key=api_key, base_url=base_url or OPENAI_URL)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMReply:
        request: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:  # the API rejects an empty list
            request["tools"] = tools
        if self.reasoning_effort is not None:
            request["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            request["temperature"] = self.temperature

        response = self._client.chat.completions.create(**request)
        message = response.choices[0].message
        usage = response.usage
        return LLMReply(
            text=message.content,
            tool_calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in (message.tool_calls or [])
            ],
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
