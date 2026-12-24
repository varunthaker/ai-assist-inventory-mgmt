"""The LLM every agent uses, built from .env settings in one place."""

from app.config import settings
from app.harness.llm import OpenAIChat


def make_llm() -> OpenAIChat:
    """An OpenAI-compatible chat model from OPENAI_* settings.

    Raises a clear error if OPENAI_API_KEY is missing. Called on the first
    request, not at startup, so the server runs without a key (/health and
    /documents keep working).
    """
    settings.validate_openai()
    return OpenAIChat(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url or None,
        reasoning_effort=settings.openai_reasoning_effort or None,
        temperature=0,
    )
