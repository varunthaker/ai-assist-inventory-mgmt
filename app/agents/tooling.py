"""Turn our plain tool functions (app/tools) into LangChain tools.

LangChain builds each tool's description from the function's docstring and
its parameters from the typed arguments. Two things are adapted here:

- Results: tools return Pydantic models. They are converted to plain JSON data
  so the model receives JSON, and /chat can hand the same data to the
  frontend (tables, order cards, policy sources).
- Errors: a ToolError, or arguments that fail validation, comes back to the
  model as an error message instead of crashing the request, so the model can
  explain it or retry with corrected arguments.
"""

import functools
from typing import Any, Callable

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from app.tools.errors import ToolError


def as_langchain_tool(fn: Callable[..., Any]) -> BaseTool:
    """Wrap one tool function for a LangChain agent."""

    # functools.wraps keeps the name, docstring and signature, which LangChain
    # reads to describe the tool to the model.
    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            result = fn(*args, **kwargs)
        except ToolError as exc:
            # LangChain only turns ToolException into a message for the model.
            raise ToolException(str(exc)) from exc
        return result.model_dump(mode="json") if hasattr(result, "model_dump") else result

    return StructuredTool.from_function(
        func=run,
        handle_tool_error=True,  # ToolError -> error message to the model
        # Bad arguments -> the validation details go to the model, so it can
        # see which argument was wrong (e.g. top_k above 5) and fix it.
        handle_validation_error=lambda exc: f"Invalid arguments for {fn.__name__}: {exc}",
    )


def as_langchain_tools(fns: list[Callable[..., Any]]) -> list[BaseTool]:
    return [as_langchain_tool(fn) for fn in fns]
