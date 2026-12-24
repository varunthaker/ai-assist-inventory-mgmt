"""LLM spending: what a request cost, and the daily limit.

    check_daily_limit()        before a request: raise DailyLimitReached if
                               today's cost has reached DAILY_COST_LIMIT_USD
    record(input, output)      after it: store its tokens and cost

Cost = input tokens x input price + output tokens x output price (per 1M,
from settings): output is about 6x dearer, so tokens alone would be a guess.
"Today" is the UTC day. Each request is one row in token_usage
(sql/token_usage.sql), so concurrent requests never overwrite each other.

If the database cannot be reached, the check lets the request through and the
record is skipped (both logged): the limit protects the budget, it should not
take the demo down with it.
"""

import logging
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.db import get_supabase

logger = logging.getLogger(__name__)


class DailyLimitReached(Exception):
    pass


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * settings.price_input_per_m + output_tokens * settings.price_output_per_m
    ) / 1_000_000


def spent_today(client: Any = None) -> float:
    """Cost of all requests since 00:00 UTC today."""
    client = client or get_supabase()
    start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = (
        client.table("token_usage").select("cost_usd").gte("created_at", start.isoformat()).execute().data
    )
    return sum(float(r["cost_usd"]) for r in rows)


def check_daily_limit(client: Any = None) -> None:
    limit = settings.daily_cost_limit_usd
    if limit <= 0:
        return
    try:
        spent = spent_today(client)
    except Exception:  # noqa: BLE001
        logger.exception("Could not read today's LLM usage; letting the request through")
        return
    if spent >= limit:
        raise DailyLimitReached(
            f"The demo has reached its daily limit (USD {limit:.2f} of AI usage). "
            "Please try again tomorrow."
        )


def record(input_tokens: int, output_tokens: int, client: Any = None) -> None:
    if not input_tokens and not output_tokens:
        return
    cost = cost_usd(input_tokens, output_tokens)
    try:
        (client or get_supabase()).table("token_usage").insert(
            {"input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": round(cost, 6)}
        ).execute()
    except Exception:  # noqa: BLE001
        logger.exception("Could not record LLM usage (%s in / %s out)", input_tokens, output_tokens)
