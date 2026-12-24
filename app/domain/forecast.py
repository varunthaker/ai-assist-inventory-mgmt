"""Demand forecast: a weekday-adjusted moving average.

The forecast for a future Monday is the average of the last 8 Mondays, and
the same for every other weekday. That captures the weekly pattern (busy
weekdays, quiet weekends) and is easy to explain. It does not see a seasonal
peak coming (e.g. Nov-Dec for packaging) until it is in the last 8 weeks.

History is a mapping {day: units sold}. Days inside the history's date range
that are missing count as 0 sales (nothing recorded = nothing sold).
"""

from collections.abc import Mapping
from datetime import date, timedelta

from app.domain.types import ForecastPoint

WEEKS = 8  # how many past same-weekdays each forecast averages


def _check(history: Mapping[date, float]) -> tuple[date, date]:
    if not history:
        raise ValueError("No sales history: cannot forecast without past sales.")
    return min(history), max(history)


def _weekday_average(history: Mapping[date, float], weekday: int, weeks: int) -> float:
    """Average of the last `weeks` days with this weekday in the history."""
    first, last = _check(history)
    newest = last - timedelta(days=(last.weekday() - weekday) % 7)
    days = [newest - timedelta(weeks=i) for i in range(weeks)]
    days = [d for d in days if d >= first]  # short history: use what exists
    if not days:
        # History shorter than a week and this weekday never occurred.
        return 0.0
    return sum(history.get(d, 0) for d in days) / len(days)


def forecast(
    history: Mapping[date, float],
    days: int,
    weeks: int = WEEKS,
    start: date | None = None,
) -> list[ForecastPoint]:
    """Forecast `days` days, from `start` (default: the day after the history)."""
    _, last = _check(history)
    start = start or last + timedelta(days=1)
    averages = {wd: _weekday_average(history, wd, weeks) for wd in range(7)}
    return [
        ForecastPoint(day=day, quantity=averages[day.weekday()])
        for day in (start + timedelta(days=i) for i in range(days))
    ]
