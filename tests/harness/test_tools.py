"""Tests for app/harness/tools.py, with small test tools (no database)."""

import json
import logging
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from app.harness.tools import Tool, ToolRegistry
from app.harness.types import Permission, ToolError


class Stock(BaseModel):
    sku: str
    quantity: int


def get_stock(
    sku: Annotated[str, Field(description="Product SKU.")],
    days: Annotated[int, Field(description="Days ahead.", ge=1, le=28)] = 7,
) -> Stock:
    """Get the stock of one product."""
    return Stock(sku=sku, quantity=days)


# -- A1: from function to schema ------------------------------------------------


def test_tool_takes_name_description_and_permission_from_function():
    tool = Tool.from_function(get_stock, Permission.READ)
    assert tool.name == "get_stock"
    assert tool.description == "Get the stock of one product."
    assert tool.permission is Permission.READ


def test_schema_is_openai_function_format():
    schema = Tool.from_function(get_stock, Permission.READ).schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_stock"
    assert schema["function"]["description"] == "Get the stock of one product."


def test_schema_parameters_come_from_typed_arguments():
    params = Tool.from_function(get_stock, Permission.READ).schema()["function"]["parameters"]
    assert params["type"] == "object"
    assert params["required"] == ["sku"]  # no default -> required
    assert params["properties"]["sku"] == {"type": "string", "description": "Product SKU."}
    days = params["properties"]["days"]
    assert (days["type"], days["minimum"], days["maximum"], days["default"]) == ("integer", 1, 28, 7)


def test_multiline_docstring_is_joined_into_one_description():
    def tidy(sku: str) -> Stock:
        """First line
        continues here.
        """
        return Stock(sku=sku, quantity=0)

    assert Tool.from_function(tidy, Permission.READ).description == "First line continues here."


def test_function_without_docstring_is_rejected():
    def bare(sku: str) -> Stock:
        return Stock(sku=sku, quantity=0)

    try:
        Tool.from_function(bare, Permission.READ)
    except ValueError as exc:
        assert "docstring" in str(exc)
    else:
        raise AssertionError("expected ValueError")


# -- A2: registry and toolbox ------------------------------------------------------


class Order(BaseModel):
    order_id: str


def create_order(sku: Annotated[str, Field(description="Product SKU.")]) -> Order:
    """Create an order."""
    return Order(order_id="o-1")


def make_registry() -> ToolRegistry:
    return ToolRegistry.from_groups(
        {Permission.READ: [get_stock], Permission.WRITE: [create_order]}
    )


def test_registry_labels_each_tool_with_its_permission():
    registry = make_registry()
    assert {t.name: t.permission for t in registry.all()} == {
        "get_stock": Permission.READ,
        "create_order": Permission.WRITE,
    }


def test_duplicate_tool_name_is_rejected():
    with pytest.raises(ValueError, match="get_stock"):
        ToolRegistry.from_groups({Permission.READ: [get_stock], Permission.WRITE: [get_stock]})


def test_toolbox_contains_only_allowed_tools():
    box = make_registry().toolbox({Permission.READ})
    assert box.names() == ["get_stock"]
    assert box.get("create_order") is None


def test_toolbox_schemas_hide_tools_the_agent_may_not_use():
    schemas = make_registry().toolbox({Permission.READ}).schemas()
    assert [s["function"]["name"] for s in schemas] == ["get_stock"]  # no create_order


def test_toolbox_with_all_permissions_has_every_tool():
    box = make_registry().toolbox({Permission.READ, Permission.WRITE})
    assert box.names() == ["get_stock", "create_order"]


# -- A3: running a tool safely -----------------------------------------------------


calls: list[str] = []  # which test functions actually ran


def find_stock(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """Find a product; raises ToolError for an unknown SKU."""
    calls.append("find_stock")
    if sku != "PAL-STD-001":
        raise ToolError(f"No product with SKU '{sku}'.")
    return Stock(sku=sku, quantity=15)


def broken(sku: Annotated[str, Field(description="Product SKU.")]) -> Stock:
    """A tool with a bug."""
    raise RuntimeError("database is down")


def place_order(sku: Annotated[str, Field(description="Product SKU.")]) -> Order:
    """Place an order (WRITE)."""
    calls.append("place_order")
    return Order(order_id="o-1")


def read_box():
    calls.clear()
    registry = ToolRegistry.from_groups(
        {
            Permission.READ: [get_stock, find_stock, broken],
            Permission.WRITE: [place_order],
        }
    )
    return registry.toolbox({Permission.READ})


def test_valid_call_returns_json_data():
    result = read_box().execute("get_stock", '{"sku": "PAL-STD-001", "days": 3}')
    assert result.error is False
    assert result.name == "get_stock"
    assert result.args == {"sku": "PAL-STD-001", "days": 3}
    assert result.data == {"sku": "PAL-STD-001", "quantity": 3}
    assert json.loads(result.content) == result.data  # what the LLM reads


def test_default_argument_is_used_when_missing():
    result = read_box().execute("get_stock", '{"sku": "PAL-STD-001"}')
    assert result.data == {"sku": "PAL-STD-001", "quantity": 7}


def test_tool_not_in_box_is_refused_and_never_runs():
    result = read_box().execute("place_order", '{"sku": "PAL-STD-001"}')
    assert result.error is True
    assert "not available to this agent" in result.content
    assert "place_order" not in calls  # the enforce layer: the function never ran


def test_unknown_tool_name_is_refused():
    result = read_box().execute("delete_everything", "{}")
    assert result.error is True
    assert "not available to this agent" in result.content


def test_broken_json_is_an_error_result():
    result = read_box().execute("get_stock", '{"sku": PAL')
    assert result.error is True
    assert "not valid JSON" in result.content
    assert result.args == {}


def test_arguments_that_are_not_an_object_are_an_error_result():
    result = read_box().execute("get_stock", '["PAL-STD-001"]')
    assert result.error is True
    assert "JSON object" in result.content


def test_invalid_arguments_are_an_error_result_with_details():
    box = read_box()
    too_big = box.execute("get_stock", '{"sku": "PAL-STD-001", "days": 99}')
    missing = box.execute("get_stock", "{}")
    wrong_type = box.execute("get_stock", '{"sku": "PAL-STD-001", "days": "soon"}')
    for result in (too_big, missing, wrong_type):
        assert result.error is True
        assert "Invalid arguments for get_stock" in result.content
    assert "days" in too_big.content and "28" in too_big.content
    assert "sku" in missing.content


def test_tool_error_message_goes_to_the_llm():
    result = read_box().execute("find_stock", '{"sku": "XYZ"}')
    assert result.error is True
    assert result.content == "No product with SKU 'XYZ'."


def test_unexpected_exception_is_an_error_result_and_logged(caplog):
    with caplog.at_level(logging.ERROR, logger="app.harness.tools"):
        result = read_box().execute("broken", '{"sku": "PAL-STD-001"}')
    assert result.error is True
    assert "broken failed: RuntimeError: database is down" in result.content
    assert "database is down" in caplog.text  # full traceback for the developer
