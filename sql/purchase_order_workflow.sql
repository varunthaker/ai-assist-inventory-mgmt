-- Step 2: purchase orders become drafts that only a person can approve.
-- Run in the Supabase SQL editor after sql/schema.sql and
-- sql/add_unit_price.sql. Safe to re-run.
--
--   draft    -- created by an agent or a user, waiting for a decision
--   approved -- a person approved it (the only path to a real order)
--   rejected -- a person rejected it, with a reason

-- New columns
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS unit_price NUMERIC(10, 2);    -- EUR, price when the order was made
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS total_value NUMERIC(12, 2);   -- quantity * unit_price
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS required_approver TEXT;       -- from the policy's approval limits
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS review_notes TEXT;            -- written by the order review agent
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS created_by TEXT NOT NULL DEFAULT 'user';
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS decided_by TEXT;              -- who approved / rejected
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS decided_at TIMESTAMPTZ;
ALTER TABLE purchase_orders ADD COLUMN IF NOT EXISTS reject_reason TEXT;

-- Existing rows: 'pending' (or no status) becomes 'draft'. Orders approved
-- before this workflow existed get created_at as their decision time.
UPDATE purchase_orders SET status = 'draft' WHERE status IS NULL OR status = 'pending';
UPDATE purchase_orders
SET decided_at = created_at, decided_by = 'before approval workflow'
WHERE status = 'approved' AND decided_at IS NULL;

-- Existing rows: price, value and required approver from today's prices.
-- Approval limits (supplier-policy.pdf, section 4): up to EUR 1,000 none,
-- EUR 1,000-5,000 Warehouse Manager, above EUR 5,000 Operations Director.
UPDATE purchase_orders po
SET unit_price = p.unit_price, total_value = po.quantity * p.unit_price
FROM products p
WHERE p.sku = po.sku AND po.unit_price IS NULL;
UPDATE purchase_orders
SET required_approver = CASE
        WHEN total_value <= 1000 THEN 'none'
        WHEN total_value <= 5000 THEN 'warehouse_manager'
        ELSE 'operations_director'
    END
WHERE required_approver IS NULL AND total_value IS NOT NULL;

-- New orders start as drafts.
ALTER TABLE purchase_orders ALTER COLUMN status SET DEFAULT 'draft';
ALTER TABLE purchase_orders ALTER COLUMN status SET NOT NULL;

-- Rules the database enforces, whatever the app does.
ALTER TABLE purchase_orders DROP CONSTRAINT IF EXISTS purchase_orders_status_check;
ALTER TABLE purchase_orders ADD CONSTRAINT purchase_orders_status_check
    CHECK (status IN ('draft', 'approved', 'rejected'));
ALTER TABLE purchase_orders DROP CONSTRAINT IF EXISTS purchase_orders_created_by_check;
ALTER TABLE purchase_orders ADD CONSTRAINT purchase_orders_created_by_check
    CHECK (created_by IN ('user', 'agent'));
ALTER TABLE purchase_orders DROP CONSTRAINT IF EXISTS purchase_orders_required_approver_check;
ALTER TABLE purchase_orders ADD CONSTRAINT purchase_orders_required_approver_check
    CHECK (required_approver IN ('none', 'warehouse_manager', 'operations_director'));
-- Approved or rejected orders must say when; rejected ones must say why.
ALTER TABLE purchase_orders DROP CONSTRAINT IF EXISTS purchase_orders_decision_check;
ALTER TABLE purchase_orders ADD CONSTRAINT purchase_orders_decision_check
    CHECK (status = 'draft' OR decided_at IS NOT NULL);
ALTER TABLE purchase_orders DROP CONSTRAINT IF EXISTS purchase_orders_reject_reason_check;
ALTER TABLE purchase_orders ADD CONSTRAINT purchase_orders_reject_reason_check
    CHECK (status <> 'rejected' OR reject_reason IS NOT NULL);

-- Fast "approval inbox": drafts, newest first.
CREATE INDEX IF NOT EXISTS purchase_orders_status_created_idx
    ON purchase_orders (status, created_at DESC);

-- Check
SELECT status, required_approver, count(*), sum(total_value) AS total_eur
FROM purchase_orders GROUP BY status, required_approver ORDER BY status, required_approver;
