-- Step 2: demand data for forecasting and reorder points.
-- Run in the Supabase SQL editor after sql/schema.sql. Safe to re-run.

-- One row per product per day: how many units left the warehouse.
-- Filled by scripts/seed_sales_history.py (generated data, 12 months).
CREATE TABLE IF NOT EXISTS sales_history (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sale_date DATE NOT NULL,
    sku TEXT NOT NULL REFERENCES products(sku),
    quantity INTEGER NOT NULL CHECK (quantity >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- One row per product per day. The unique index also serves the usual
    -- query "sales of one SKU between two dates".
    UNIQUE (sku, sale_date)
);

-- Forecast demand per product per future day, calculated in Python
-- (app/domain/forecast.py), never by the LLM. A new run for the same day and
-- model replaces the old value (upsert on the unique key).
CREATE TABLE IF NOT EXISTS forecasts (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sku TEXT NOT NULL REFERENCES products(sku),
    forecast_date DATE NOT NULL,
    quantity NUMERIC(10, 2) NOT NULL CHECK (quantity >= 0),
    model TEXT NOT NULL,                 -- e.g. 'weekday_moving_average'
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (sku, forecast_date, model)
);

-- Check
SELECT 'sales_history' AS table_name, count(*) FROM sales_history
UNION ALL
SELECT 'forecasts', count(*) FROM forecasts;
