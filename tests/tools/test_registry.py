"""The real registry: our 8 tools with the right permissions (no tool is called)."""

from app.harness.types import Permission
from app.tools.registry import registry

READ_NAMES = {
    "list_products",
    "get_stock_level",
    "list_low_stock_items",
    "check_supplier_lead_time",
    "get_demand_forecast",
    "get_replenishment_plan",
    "search_procurement_policy",
}


def test_registry_has_all_tools_with_their_permissions():
    permissions = {t.name: t.permission for t in registry.all()}
    assert permissions == {
        **{name: Permission.READ for name in READ_NAMES},
        "create_purchase_order": Permission.WRITE,
    }


def test_every_tool_has_a_complete_schema():
    for tool in registry.all():
        fn = tool.schema()["function"]
        assert fn["name"] == tool.name
        assert fn["description"], tool.name
        assert fn["parameters"]["type"] == "object", tool.name


def test_read_box_cannot_create_orders():
    box = registry.toolbox({Permission.READ})
    assert set(box.names()) == READ_NAMES
    result = box.execute("create_purchase_order", '{"sku": "PAL-STD-001", "quantity": 37}')
    assert result.error is True
    assert "not available to this agent" in result.content


def test_read_write_box_has_every_tool():
    box = registry.toolbox({Permission.READ, Permission.WRITE})
    assert set(box.names()) == READ_NAMES | {"create_purchase_order"}
