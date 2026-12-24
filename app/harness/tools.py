"""Tools: plain Python functions turned into something the LLM can call.

The LLM never runs a function. It reads a description of each tool (name,
what it does, its parameters as JSON Schema) and replies with a request:
"call get_stock_level with {"sku": "PAL-STD-001"}". The harness then checks
and runs it.

Tool.from_function() builds that description from the function itself:

    name         <- the function's name
    description  <- its docstring (the only thing the LLM knows about the tool,
                    so write it for that reader)
    parameters   <- its typed arguments, incl. Field(description=..., ge=..., le=...)

The parameters become a small Pydantic model. The same model later validates
the LLM's arguments before the function runs, so the schema the LLM sees and
the validation can never disagree.

    Tool          one function, described for the LLM (a menu entry)
    ToolRegistry  every tool of the application, labelled with its permission
    ToolBox       the tools one agent may use: registry.toolbox({READ}) (+ single
                  extra tools), and the only way to run one: box.execute(name, arguments)
"""

import inspect
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError, create_model

from app.harness.types import Permission, ToolError, ToolResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    permission: Permission
    fn: Callable[..., Any]
    args_model: type[BaseModel]  # built from the function's arguments

    @classmethod
    def from_function(cls, fn: Callable[..., Any], permission: Permission) -> "Tool":
        if not fn.__doc__ or not fn.__doc__.strip():
            raise ValueError(
                f"Tool {fn.__name__} has no docstring: the LLM needs it to know "
                "what the tool does."
            )
        fields: dict[str, Any] = {}
        for name, param in inspect.signature(fn).parameters.items():
            # No default -> required ("..." is Pydantic's marker for required).
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[name] = (param.annotation, default)
        return cls(
            name=fn.__name__,
            # One line: the docstring's line breaks are only source formatting.
            description=" ".join(fn.__doc__.split()),
            permission=permission,
            fn=fn,
            args_model=create_model(f"{fn.__name__}_args", **fields),
        )

    def schema(self) -> dict:
        """The tool in the format the OpenAI chat API expects in `tools=[...]`."""
        parameters = self.args_model.model_json_schema()
        # Pydantic adds titles ("Sku", "Days") -- noise for the LLM.
        parameters.pop("title", None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


class ToolBox:
    """The tools one agent may use -- the permission system.

    Two layers:
      1. Hide:    schemas() only describes allowed tools, so the LLM never
                  learns that the others exist.
      2. Enforce: execute() refuses any tool not in the box, even if the LLM
                  names it anyway.
    """

    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        """The tool with this name, or None if it is not in the box."""
        return self._tools.get(name)

    def schemas(self) -> list[dict]:
        """What the LLM is shown: the allowed tools only."""
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: str) -> ToolResult:
        """Run the tool the LLM asked for. Never raises: every outcome is a ToolResult.

        `arguments` is the JSON text from the LLM's tool call. Checks in order:
        permission (is it in this box?), JSON, argument validation; then runs.
        A failure becomes an error result the LLM can read and react to.
        """
        # 1. Permission -- the enforce layer.
        tool = self.get(name)
        if tool is None:
            return _failed(name, {}, f"Tool '{name}' is not available to this agent.")

        # 2. JSON -- the LLM sends the arguments as text.
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return _failed(name, {}, f"Arguments are not valid JSON: {exc}")
        if not isinstance(args, dict):
            return _failed(name, {}, "Arguments must be a JSON object, e.g. {\"sku\": \"...\"}.")

        # 3. Validation -- the same model the schema was built from.
        try:
            checked = tool.args_model.model_validate(args)
        except ValidationError as exc:
            return _failed(name, args, f"Invalid arguments for {name}: {_explain(exc)}")

        # 4. Run the real function.
        try:
            output = tool.fn(**{field: getattr(checked, field) for field in type(checked).model_fields})
        except ToolError as exc:
            # Expected: the request cannot be served (e.g. unknown SKU).
            return _failed(name, args, str(exc))
        except Exception as exc:
            # A bug or an outage: full traceback for the developer, short note for the LLM.
            logger.exception("Tool %s crashed", name)
            return _failed(name, args, f"{name} failed: {type(exc).__name__}: {exc}")

        data = output.model_dump(mode="json") if isinstance(output, BaseModel) else output
        return ToolResult(
            name=name,
            args=args,
            content=json.dumps(data, ensure_ascii=False, default=str),
            data=data,
            error=False,
        )


def _failed(name: str, args: dict[str, Any], message: str) -> ToolResult:
    return ToolResult(name=name, args=args, content=message, data=None, error=True)


def _explain(exc: ValidationError) -> str:
    """Pydantic's errors as one short line, e.g. "days: must be <= 28"."""
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"]) or "arguments"
        parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


class ToolRegistry:
    """Every tool of the application, each labelled with its permission.

    Built once at startup; each agent then asks it for a ToolBox.
    """

    def __init__(self, tools: list[Tool]) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            if t.name in self._tools:
                # The LLM asks for tools by name, so names must be unique.
                raise ValueError(f"Two tools are named '{t.name}'.")
            self._tools[t.name] = t

    @classmethod
    def from_groups(cls, groups: dict[Permission, list[Callable[..., Any]]]) -> "ToolRegistry":
        """Build from {permission: [functions]}, e.g. {READ: READ_TOOLS, WRITE: WRITE_TOOLS}."""
        return cls(
            [Tool.from_function(fn, permission) for permission, fns in groups.items() for fn in fns]
        )

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def toolbox(self, permissions: set[Permission], extra: list[Tool] | tuple[Tool, ...] = ()) -> ToolBox:
        """The tools an agent with these permissions may use, plus `extra`.

        extra: single tools granted by name, outside the groups -- e.g. a
        workflow tool only the orchestrator gets (READ + plan_orders, no WRITE).
        """
        tools = [t for t in self._tools.values() if t.permission in permissions]
        for t in extra:
            if t.name in {x.name for x in tools}:
                raise ValueError(f"Two tools are named '{t.name}'.")
            tools.append(t)
        return ToolBox(tools)
