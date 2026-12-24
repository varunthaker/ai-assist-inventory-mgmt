"""create_purchase_order against a fake Supabase client: what is stored."""

from types import SimpleNamespace

from app.tools import write


class FakeTable:
    def __init__(self, name, inserted):
        self.name, self.inserted = name, inserted

    def select(self, _cols):
        return self

    def eq(self, _col, _val):
        return self

    def limit(self, _n):
        return self

    def insert(self, values):
        self.inserted.append(values)
        return self

    def execute(self):
        if self.name == "products":
            return SimpleNamespace(data=[{
                "sku": "PAL-STD-001", "name": "Standard Euro Pallet", "unit": "pcs", "unit_price": 12.5,
                "suppliers": {"name": "PalletCo", "min_order_qty": 20, "status": "approved"},
            }])
        return SimpleNamespace(data=[self.inserted[-1] | {
            "id": "po-1", "status": "draft", "created_at": "2026-12-24T10:00:00+00:00",
        }])


def test_orders_created_by_the_tool_are_marked_agent(monkeypatch):
    inserted: list[dict] = []
    monkeypatch.setattr(write, "get_supabase", lambda: SimpleNamespace(table=lambda n: FakeTable(n, inserted)))

    order = write.create_purchase_order("pal-std-001", 37)

    assert inserted[0]["created_by"] == "agent"
    assert (inserted[0]["sku"], inserted[0]["total_value"], inserted[0]["required_approver"]) == (
        "PAL-STD-001", 462.5, "none",
    )
    assert (order.order_id, order.status) == ("po-1", "draft")
