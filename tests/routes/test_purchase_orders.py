"""Approval inbox, approve, reject -- against an in-memory fake of the Supabase client."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import purchase_orders as service


class FakeQuery:
    """Just enough of the Supabase query builder: select/update, eq, order, execute."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.filters: list[tuple[str, object]] = []
        self.change: dict | None = None
        self.sort: tuple[str, bool] | None = None

    def select(self, _columns):
        return self

    def update(self, change):
        self.change = change
        return self

    def eq(self, column, value):
        self.filters.append((column, value))
        return self

    def order(self, column, desc=False):
        self.sort = (column, desc)
        return self

    def execute(self):
        hits = [r for r in self.rows if all(r[c] == v for c, v in self.filters)]
        if self.change is not None:
            for r in hits:
                r.update(self.change)
        if self.sort:
            hits.sort(key=lambda r: r[self.sort[0]], reverse=self.sort[1])
        return SimpleNamespace(data=[dict(r) for r in hits])


def order(id, value, approver, status="draft", created_at="2026-12-24T10:00:00"):
    return {
        "id": id, "sku": "PAL-STD-001", "quantity": 37, "unit_price": 12.5,
        "total_value": value, "required_approver": approver, "review_notes": "OK",
        "status": status, "created_by": "agent", "created_at": created_at,
        "decided_by": None, "decided_at": None, "reject_reason": None,
        "products": {"name": "Standard Euro Pallet"},
    }


@pytest.fixture
def db(monkeypatch):
    rows = [
        order("small", 462.5, "none", created_at="2026-12-24T09:00:00"),
        order("medium", 3000.0, "warehouse_manager", created_at="2026-12-24T11:00:00"),
        order("large", 9000.0, "operations_director"),
        order("done", 100.0, "none", status="approved"),
    ]
    monkeypatch.setattr(service, "get_supabase", lambda: SimpleNamespace(table=lambda _name: FakeQuery(rows)))
    return {r["id"]: r for r in rows}


client = TestClient(app)


def decide(id, action, role, **extra):
    return client.post(f"/purchase-orders/{id}/{action}", json={"decided_by": "Anna", "role": role, **extra})


def test_inbox_lists_drafts_newest_first(db):
    body = client.get("/purchase-orders").json()
    assert body["status"] == "draft" and body["count"] == 3
    assert [o["order_id"] for o in body["orders"]] == ["medium", "large", "small"]
    assert body["orders"][0]["product_name"] == "Standard Euro Pallet"
    assert body["orders"][0]["review_notes"] == "OK"


def test_inbox_by_status(db):
    body = client.get("/purchase-orders", params={"status": "approved"}).json()
    assert [o["order_id"] for o in body["orders"]] == ["done"]
    assert client.get("/purchase-orders", params={"status": "placed"}).status_code == 422


def test_manager_approves_within_their_limit(db):
    response = decide("medium", "approve", "warehouse_manager")
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["decided_by"]) == ("approved", "Anna")
    assert body["decided_at"]
    assert db["medium"]["status"] == "approved"


def test_role_below_required_approver_gets_403(db):
    response = decide("large", "approve", "warehouse_manager")
    assert response.status_code == 403
    assert "operations_director" in response.json()["detail"]
    assert db["large"]["status"] == "draft"  # unchanged


def test_staff_may_decide_orders_needing_no_approval(db):
    assert decide("small", "approve", "staff").status_code == 200
    assert decide("medium", "approve", "staff").status_code == 403


def test_reject_needs_a_reason_and_stores_it(db):
    assert decide("large", "reject", "operations_director").status_code == 422  # no reason
    response = decide("large", "reject", "operations_director", reason="Too many pallets.")
    assert response.status_code == 200
    assert (response.json()["status"], response.json()["reject_reason"]) == ("rejected", "Too many pallets.")


def test_decided_order_cannot_be_decided_again(db):
    assert decide("done", "approve", "operations_director").status_code == 409
    assert decide("small", "approve", "staff").status_code == 200
    assert decide("small", "reject", "staff", reason="changed my mind").status_code == 409


def test_unknown_order_and_unknown_role(db):
    assert decide("nope", "approve", "operations_director").status_code == 404
    assert decide("small", "approve", "intern").status_code == 422
