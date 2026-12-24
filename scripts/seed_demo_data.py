"""Rebuild the demo data: suppliers, products and 12 months of daily sales.

Run from the repository root, after the SQL files in sql/:

    python -m scripts.seed_demo_data

Safe to run again: suppliers are matched by name and products by SKU and
updated in place; the sales history of these SKUs is deleted and generated
again. Nothing else is touched (purchase orders, documents, forecasts).

Suppliers and products match sample_docs/supplier-policy.pdf, so the data
agrees with the policy the agent cites.

The sales are generated, not real: each product has its own typical weekday
demand, less on weekends, a busier Nov-Dec for packaging, and day-to-day
noise (Poisson). A fixed seed makes the numbers repeatable for the same end
date. Stock levels are set so that boxes, pallets and vests are below their
reorder point -- work for the planner agent later.

Reorder point and safety stock are set by hand per product (roughly: demand
during the lead time + safety stock).
"""

import math
import random
from datetime import date, timedelta

from app.db import get_supabase

SEED = 42
DAYS = 365  # 12 months, ending yesterday

SUPPLIERS = [
    # name, lead_time_days, min_order_qty, contact_email
    ("PackRight GmbH", 5, 50, "orders@packright.de"),
    ("PalletCo", 10, 20, "sales@palletco.com"),
    ("SafeGear Supplies", 7, 30, "contact@safegear.io"),
]

PRODUCTS = [
    # sku, name, category, unit, unit_price (EUR), stock on hand,
    # reorder_point, safety_stock, supplier
    ("PKG-TAPE-001", "Packing Tape 48mm", "packaging", "rolls", 2.50, 120, 105, 20, "PackRight GmbH"),
    ("PKG-BOX-002", "Corrugated Box Medium", "packaging", "pcs", 1.20, 40, 120, 20, "PackRight GmbH"),
    ("PAL-STD-001", "Standard Euro Pallet", "pallets", "pcs", 12.50, 15, 35, 10, "PalletCo"),
    ("SAF-GLV-001", "Safety Gloves L", "safety", "pairs", 4.80, 200, 90, 15, "SafeGear Supplies"),
    ("SAF-VST-001", "Hi-Vis Safety Vest", "safety", "pcs", 6.90, 8, 16, 6, "SafeGear Supplies"),
]

# Typical units sold on a normal weekday, per SKU.
WEEKDAY_DEMAND = {
    "PKG-TAPE-001": 15,
    "PKG-BOX-002": 20,
    "PAL-STD-001": 3,
    "SAF-GLV-001": 12,
    "SAF-VST-001": 2,
}

# Monday .. Sunday: the warehouse ships little at weekends.
DAY_OF_WEEK_FACTOR = [1.1, 1.0, 1.0, 1.0, 1.1, 0.4, 0.1]

# Packaging sells more in the shipping season (Nov-Dec) and less in January.
PACKAGING_MONTH_FACTOR = {1: 0.85, 11: 1.3, 12: 1.4}


def poisson(rng: random.Random, mean: float) -> int:
    """A random whole number of units with the given mean (Knuth's method).

    Poisson fits counts of independent sales: small means give mostly 0-4,
    larger means spread out by about sqrt(mean).
    """
    if mean <= 0:
        return 0
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def expected_demand(sku: str, category: str, day: date) -> float:
    mean = WEEKDAY_DEMAND[sku] * DAY_OF_WEEK_FACTOR[day.weekday()]
    if category == "packaging":
        mean *= PACKAGING_MONTH_FACTOR.get(day.month, 1.0)
    return mean


def generate_sales(end: date) -> list[dict]:
    """Daily sales rows for every product, for the DAYS days up to `end`."""
    start = end - timedelta(days=DAYS - 1)
    rows = []
    for sku, _name, category, *_ in PRODUCTS:
        rng = random.Random(f"{SEED}-{sku}")  # own stream per SKU: stable if products change
        for offset in range(DAYS):
            day = start + timedelta(days=offset)
            rows.append(
                {
                    "sale_date": day.isoformat(),
                    "sku": sku,
                    "quantity": poisson(rng, expected_demand(sku, category, day)),
                }
            )
    return rows


def upsert_suppliers(client) -> dict[str, str]:
    """Create or update the suppliers; return {name: id}."""
    ids = {}
    for name, lead_time, min_qty, email in SUPPLIERS:
        values = {
            "name": name,
            "lead_time_days": lead_time,
            "min_order_qty": min_qty,
            "contact_email": email,
            "status": "approved",
            "review_period_days": 7,
        }
        # suppliers.name has no unique constraint, so look it up first.
        found = client.table("suppliers").select("id").eq("name", name).limit(1).execute().data
        if found:
            client.table("suppliers").update(values).eq("id", found[0]["id"]).execute()
            ids[name] = found[0]["id"]
        else:
            ids[name] = client.table("suppliers").insert(values).execute().data[0]["id"]
    return ids


def upsert_products(client, supplier_ids: dict[str, str]) -> None:
    rows = [
        {
            "sku": sku,
            "name": name,
            "category": category,
            "unit": unit,
            "unit_price": price,
            "quantity": stock,
            "reorder_point": reorder_point,
            "safety_stock": safety_stock,
            "supplier_id": supplier_ids[supplier],
        }
        for sku, name, category, unit, price, stock, reorder_point, safety_stock, supplier in PRODUCTS
    ]
    client.table("products").upsert(rows, on_conflict="sku").execute()


def replace_sales(client, rows: list[dict]) -> None:
    skus = [p[0] for p in PRODUCTS]
    client.table("sales_history").delete().in_("sku", skus).execute()
    for i in range(0, len(rows), 500):  # keep each request small
        client.table("sales_history").insert(rows[i : i + 500]).execute()


def main() -> None:
    client = get_supabase()
    end = date.today() - timedelta(days=1)

    supplier_ids = upsert_suppliers(client)
    print(f"suppliers: {len(supplier_ids)}")
    upsert_products(client, supplier_ids)
    print(f"products:  {len(PRODUCTS)}")
    sales = generate_sales(end)
    replace_sales(client, sales)
    print(f"sales:     {len(sales)} rows, {sales[0]['sale_date']} .. {end.isoformat()}")


if __name__ == "__main__":
    main()
