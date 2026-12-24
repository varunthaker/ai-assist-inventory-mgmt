"""Tests for app/harness/llm.py -- no real API call (a fake OpenAI client)."""

from types import SimpleNamespace as NS

from app.harness.llm import OpenAIChat
from app.harness.types import LLMReply, ToolCall


class FakeCompletions:
    """Stands in for client.chat.completions; records the request."""

    def __init__(self, response):
        self.response = response
        self.request: dict = {}

    def create(self, **kwargs):
        self.request = kwargs
        return self.response


def fake_client(message, usage=NS(prompt_tokens=120, completion_tokens=15)):
    completions = FakeCompletions(NS(choices=[NS(message=message)], usage=usage))
    return NS(chat=NS(completions=completions)), completions


def test_reply_with_text_only():
    client, _ = fake_client(NS(content="Pallets: 15 in stock.", tool_calls=None))
    reply = OpenAIChat(model="m", client=client).complete([{"role": "user", "content": "hi"}], [])
    assert reply == LLMReply(
        text="Pallets: 15 in stock.", tool_calls=[], input_tokens=120, output_tokens=15
    )


def test_reply_with_tool_calls():
    call = NS(id="call_1", function=NS(name="get_stock_level", arguments='{"sku": "PAL-STD-001"}'))
    client, _ = fake_client(NS(content=None, tool_calls=[call]))
    reply = OpenAIChat(model="m", client=client).complete([], [])
    assert reply.text is None
    assert reply.tool_calls == [ToolCall("call_1", "get_stock_level", '{"sku": "PAL-STD-001"}')]


def test_request_contains_model_messages_tools_and_options():
    client, completions = fake_client(NS(content="ok", tool_calls=None))
    llm = OpenAIChat(model="gpt-x", client=client, reasoning_effort="none", temperature=0)
    tools = [{"type": "function", "function": {"name": "t"}}]
    llm.complete([{"role": "user", "content": "hi"}], tools)
    assert completions.request == {
        "model": "gpt-x",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
        "reasoning_effort": "none",
        "temperature": 0,
    }


def test_unset_options_and_empty_tools_are_not_sent():
    # Some models reject reasoning_effort or temperature; an empty tools list is invalid.
    client, completions = fake_client(NS(content="ok", tool_calls=None))
    OpenAIChat(model="m", client=client).complete([], [])
    assert completions.request == {"model": "m", "messages": []}


def test_missing_usage_counts_as_zero_tokens():
    client, _ = fake_client(NS(content="ok", tool_calls=None), usage=None)
    reply = OpenAIChat(model="m", client=client).complete([], [])
    assert (reply.input_tokens, reply.output_tokens) == (0, 0)


def test_reply_becomes_assistant_message_in_api_format():
    reply = LLMReply(text=None, tool_calls=[ToolCall("call_1", "get_stock_level", '{"sku": "X"}')])
    assert reply.to_message() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_stock_level", "arguments": '{"sku": "X"}'},
            }
        ],
    }
    assert LLMReply(text="Done.").to_message() == {"role": "assistant", "content": "Done."}


def test_url_never_comes_from_the_environment(monkeypatch):
    # An empty OPENAI_BASE_URL in .env used to break the client (found in B3).
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    assert str(OpenAIChat(model="m", api_key="k")._client.base_url).startswith(
        "https://api.openai.com/v1"
    )
    custom = OpenAIChat(model="m", api_key="k", base_url="https://api.groq.com/openai/v1")
    assert str(custom._client.base_url).startswith("https://api.groq.com/openai/v1")
