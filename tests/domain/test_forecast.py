from datetime import date, timedelta

import pytest

from app.domain.forecast import forecast

MONDAY = date(2026, 1, 5)
PATTERN = [10, 10, 10, 10, 10, 4, 0]  # Mon .. Sun


def regular_history(weeks: int, start: date = MONDAY) -> dict[date, int]:
    return {start + timedelta(days=i): PATTERN[i % 7] for i in range(weeks * 7)}


def test_forecast_repeats_a_regular_weekly_pattern():
    history = regular_history(weeks=10)
    points = forecast(history, days=7)
    assert [p.quantity for p in points] == PATTERN
    # starts the day after the last sale and continues day by day
    assert points[0].day == max(history) + timedelta(days=1)
    assert points[6].day == points[0].day + timedelta(days=6)


def test_forecast_averages_the_last_8_same_weekdays():
    history = regular_history(weeks=10)
    mondays = sorted(d for d in history if d.weekday() == 0)
    for d in mondays[:2]:
        history[d] = 1000  # old Mondays outside the 8-week window: ignored
    history[mondays[-1]] = 18  # newest Monday: (7 * 10 + 18) / 8 = 11
    assert forecast(history, days=1)[0].quantity == 11


def test_forecast_uses_fewer_weeks_when_history_is_short():
    history = regular_history(weeks=3)
    assert [p.quantity for p in forecast(history, days=7)] == PATTERN


def test_missing_days_count_as_zero_sales():
    history = regular_history(weeks=8)
    last_monday = max(d for d in history if d.weekday() == 0)
    del history[last_monday]  # nothing recorded that day -> 0
    assert forecast(history, days=1)[0].quantity == pytest.approx(70 / 8)


def test_no_history_is_an_error():
    with pytest.raises(ValueError):
        forecast({}, days=7)
