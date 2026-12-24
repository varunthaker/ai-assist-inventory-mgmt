-- LLM usage per /chat request, for the daily spending limit.
-- Run in the Supabase SQL editor. Safe to re-run.
--
-- One row per request: its input and output tokens (all agents together) and
-- what they cost. The backend sums today's rows before each request and
-- refuses new ones once DAILY_COST_LIMIT_USD is reached. Appending rows (no
-- counter to update) means two requests at once can never lose each other's
-- tokens, and the table doubles as a usage log.

CREATE TABLE IF NOT EXISTS token_usage (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    cost_usd NUMERIC(10, 6) NOT NULL CHECK (cost_usd >= 0)
);

-- "Today's rows" is the only query.
CREATE INDEX IF NOT EXISTS token_usage_created_at_idx ON token_usage (created_at);

-- Check: cost per day.
SELECT created_at::date AS day, count(*) AS requests,
       sum(input_tokens) AS input, sum(output_tokens) AS output, sum(cost_usd) AS usd
FROM token_usage GROUP BY 1 ORDER BY 1 DESC;
