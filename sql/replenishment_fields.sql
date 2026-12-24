-- Step 2: reorder settings per product, and supplier rules.
-- Run in the Supabase SQL editor after sql/schema.sql. Safe to re-run.

-- products: two values set by hand per product (scripts/seed_demo_data.py
-- sets the demo values):
--   reorder_point -- order when stock on hand + on order falls below this.
--                    Roughly: demand during the lead time + safety stock.
--   safety_stock  -- buffer still in stock when a delivery arrives; added to
--                    every order quantity.
-- How much to order comes from the forecast (app/domain/reorder.py).
ALTER TABLE products ADD COLUMN IF NOT EXISTS reorder_point INTEGER;
ALTER TABLE products ADD COLUMN IF NOT EXISTS safety_stock INTEGER;

ALTER TABLE products DROP CONSTRAINT IF EXISTS products_reorder_values_check;
ALTER TABLE products ADD CONSTRAINT products_reorder_values_check
    CHECK (reorder_point >= 0 AND safety_stock >= 0);

-- Replaced by reorder_point, or from an earlier calculated version of the
-- reorder point -- no longer used.
ALTER TABLE products DROP COLUMN IF EXISTS reorder_threshold;
ALTER TABLE products DROP COLUMN IF EXISTS avg_daily_demand;
ALTER TABLE products DROP COLUMN IF EXISTS demand_std;
ALTER TABLE products DROP COLUMN IF EXISTS calculated_at;

-- suppliers:
--   status -- from supplier-policy.pdf: a supplier on 'trial' may receive
--     orders up to EUR 2,500; on 'probation' no orders above EUR 1,000.
--   review_period_days -- how often stock is reviewed and ordered from this
--     supplier; an order covers lead time + review period.
ALTER TABLE suppliers ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'approved';
ALTER TABLE suppliers ADD COLUMN IF NOT EXISTS review_period_days INTEGER NOT NULL DEFAULT 7;

ALTER TABLE suppliers DROP CONSTRAINT IF EXISTS suppliers_status_check;
ALTER TABLE suppliers ADD CONSTRAINT suppliers_status_check
    CHECK (status IN ('approved', 'trial', 'probation'));
ALTER TABLE suppliers DROP CONSTRAINT IF EXISTS suppliers_review_period_check;
ALTER TABLE suppliers ADD CONSTRAINT suppliers_review_period_check
    CHECK (review_period_days > 0);

-- Check
SELECT p.sku, p.quantity, p.reorder_point, p.safety_stock,
       s.name AS supplier, s.status, s.lead_time_days, s.review_period_days, s.min_order_qty
FROM products p LEFT JOIN suppliers s ON s.id = p.supplier_id
ORDER BY p.sku;
