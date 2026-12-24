"""Daily spending limit: cost from tokens, today's total, check and record (fake database)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.services import usage


class FakeTable:
    def __init__(self, rows):
        self.rows, self.since = rows, None

    def select(self, _cols):
        return self

    def gte(self, _col, value):
        self.since = value
        return self

    def insert(self, row):
        self.rows.append(row | {"created_at": "now"})
        return self

    def execute(self):
        return SimpleNamespace(data=list(self.rows))


def limit(monkeypatch, usd):
    """Settings are frozen: use a copy with another daily limit."""
    monkeypatch.setattr(usage, "settings", replace(usage.settings, daily_cost_limit_usd=usd))


def fake_client(rows):
    return SimpleNamespace(table=lambda _name: FakeTable(rows))


def test_cost_uses_separate_input_and_output_prices():
    # gpt-5.4-mini: 0.75 / 4.50 USD per 1M tokens
    assert usage.cost_usd(1_000_000, 0) == pytest.approx(0.75)
    assert usage.cost_usd(0, 1_000_000) == pytest.approx(4.50)
    # the live "order what we need" run: ~16,600 in / ~800 out
    assert usage.cost_usd(16_600, 800) == pytest.approx(0.01605)


def test_spent_today_sums_todays_rows():
    rows = [{"cost_usd": "0.016"}, {"cost_usd": "0.003"}]
    assert usage.spent_today(fake_client(rows)) == pytest.approx(0.019)


def test_check_raises_once_the_limit_is_reached(monkeypatch):
    limit(monkeypatch, 0.10)
    usage.check_daily_limit(fake_client([{"cost_usd": "0.0999"}]))  # under: fine
    with pytest.raises(usage.DailyLimitReached, match="USD 0.10"):
        usage.check_daily_limit(fake_client([{"cost_usd": "0.06"}, {"cost_usd": "0.04"}]))


def test_zero_turns_the_limit_off(monkeypatch):
    limit(monkeypatch, 0)
    usage.check_daily_limit(fake_client([{"cost_usd": "99"}]))


def test_unreachable_database_lets_the_request_through(monkeypatch):
    limit(monkeypatch, 0.10)

    def broken(_name):
        raise ConnectionError("database down")

    usage.check_daily_limit(SimpleNamespace(table=broken))  # no exception


def test_record_stores_tokens_and_cost():
    rows: list[dict] = []
    usage.record(3_000, 200, fake_client(rows))
    assert rows[0]["input_tokens"] == 3_000 and rows[0]["output_tokens"] == 200
    assert rows[0]["cost_usd"] == pytest.approx(0.00315)


def test_record_skips_requests_without_tokens():
    rows: list[dict] = []
    usage.record(0, 0, fake_client(rows))
    assert rows == []
