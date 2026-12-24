"""READ tools: products, stock levels, low-stock report, suppliers, forecasts,
replenishment plan.

They look at data and change nothing. A failure raises ToolError, whose
message goes back to the model.
"""

from dataclasses import asdict
from datetime import date
from typing import Annotated

from pydantic import Field

from app.db import get_supabase
from app.services.replenishment import plan_replenishment
from app.tools.errors import ToolError
from app.tools.types import (
    DemandForecast,
    ForecastDay,
    LowStockItem,
    LowStockReport,
    Product,
    ProductList,
    ReplenishmentLine,
    ReplenishmentPlan,
    SupplierInfo,
)

# Columns exposed to the agent. Kept explicit rather than "*" so internal
# fields (id, supplier_id, timestamps) stay out of the LLM's context.
PRODUCT_COLUMNS = (
    "sku, name, category, quantity, reorder_point, safety_stock, unit, unit_price"
)

FORECAST_MODEL = "weekday_moving_average"  # as saved by app/services/replenishment.py




def list_products() -> ProductList:
    """List every product in the warehouse inventory. Returns each product's SKU, name,
    category, current quantity on hand, its reorder point (restock below this) and
    safety stock, its unit of measure and its unit price in EUR. Use this for questions
    about the whole inventory; prefer get_stock_level for one product and
    list_low_stock_items for what needs restocking.
    """
    try:
        result = (
            get_supabase()
            .table("products")
            .select(PRODUCT_COLUMNS)
            .order("name")
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not query products: {type(exc).__name__}: {exc}") from exc

    products = [Product(**row) for row in result.data or []]
    return ProductList(count=len(products), products=products)


def get_stock_level(
    sku: Annotated[str, Field(description="Product SKU, e.g. 'PKG-BOX-002'.")],
) -> Product:
    """Get one product by its SKU: name, quantity on hand, unit of measure, reorder
    threshold and unit price in EUR. Use this when the user asks how many of a specific
    item are in stock or what it costs. If you only know the product name, call
    list_products first to find its SKU.
    """
    sku = sku.strip().upper()
    try:
        result = (
            get_supabase()
            .table("products")
            .select(PRODUCT_COLUMNS)
            .eq("sku", sku)
            .limit(1)
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not query product {sku}: {type(exc).__name__}: {exc}") from exc

    if not result.data:
        raise ToolError(f"No product with SKU '{sku}'.")
    return Product(**result.data[0])


def list_low_stock_items(
    category: Annotated[
        str | None,
        Field(description="Only include this category. Omit for all categories."),
    ] = None,
) -> LowStockReport:
    """List products that are low on stock, i.e. whose quantity on hand is below their
    reorder point, optionally filtered to one category (e.g. 'packaging', 'pallets',
    'safety'). Each item includes the shortfall (reorder point minus quantity) and its
    unit price in EUR. Products without a reorder point are listed in not_set and are
    not judged. Use this for questions like 'what needs reordering?' or 'what is
    running low?'.
    """
    try:
        query = get_supabase().table("products").select(PRODUCT_COLUMNS)
        if category:
            # Case-insensitive exact match: categories are stored lowercase.
            query = query.ilike("category", category.strip())
        result = query.order("name").execute()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not query products: {type(exc).__name__}: {exc}") from exc

    # PostgREST cannot compare two columns in a filter, so the
    # quantity < reorder_point check happens here. Fine at this scale;
    # move it into a SQL view or function if the catalogue grows large.
    rows = result.data or []
    items = [
        LowStockItem(**row, shortfall=row["reorder_point"] - row["quantity"])
        for row in rows
        if row["reorder_point"] is not None and row["quantity"] < row["reorder_point"]
    ]
    not_set = [row["sku"] for row in rows if row["reorder_point"] is None]
    return LowStockReport(category=category, count=len(items), items=items, not_set=not_set)


def check_supplier_lead_time(
    sku: Annotated[str, Field(description="Product SKU, e.g. 'PAL-STD-001'.")],
) -> SupplierInfo:
    """Look up the supplier of a product by its SKU. Returns the supplier's name, lead
    time in days (how long a new order takes to arrive), minimum order quantity, and
    contact email. Use this for questions about who supplies an item, how long
    restocking takes, or the minimum amount that can be ordered.
    """
    sku = sku.strip().upper()
    try:
        # Embedded select: follows products.supplier_id -> suppliers.id.
        result = (
            get_supabase()
            .table("products")
            .select("sku, name, suppliers(name, lead_time_days, min_order_qty, contact_email)")
            .eq("sku", sku)
            .limit(1)
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(
            f"Could not query supplier for {sku}: {type(exc).__name__}: {exc}"
        ) from exc

    if not result.data:
        raise ToolError(f"No product with SKU '{sku}'.")

    product = result.data[0]
    supplier = product["suppliers"]
    if not supplier:
        raise ToolError(f"Product {sku} has no supplier assigned.")

    return SupplierInfo(
        sku=product["sku"],
        product_name=product["name"],
        supplier_name=supplier["name"],
        lead_time_days=supplier["lead_time_days"],
        min_order_qty=supplier["min_order_qty"],
        contact_email=supplier["contact_email"],
    )


def get_demand_forecast(
    sku: Annotated[str, Field(description="Product SKU, e.g. 'PAL-STD-001'.")],
    days: Annotated[
        int, Field(description="How many days ahead, starting today (1-28).", ge=1, le=28)
    ] = 7,
) -> DemandForecast:
    """Get the demand forecast for one product: expected units sold per day for the
    next days (default 7, up to 28) and the total. The forecast is calculated from sales
    history (average of the same weekday over the last 8 weeks), not estimated by you.
    Use this for questions like 'how many pallets will we need next week?' or 'what
    demand do we expect for boxes?'.
    """
    sku = sku.strip().upper()
    client = get_supabase()
    try:
        product = (
            client.table("products").select("name, unit").eq("sku", sku).limit(1).execute()
        )
        if not product.data:
            raise ToolError(f"No product with SKU '{sku}'.")
        rows = (
            client.table("forecasts")
            .select("forecast_date, quantity")
            .eq("sku", sku)
            .eq("model", FORECAST_MODEL)
            .gte("forecast_date", date.today().isoformat())
            .order("forecast_date")
            .limit(days)
            .execute()
            .data
        )
    except ToolError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"Could not load forecast for {sku}: {type(exc).__name__}: {exc}") from exc

    if not rows:
        raise ToolError(
            f"No forecast stored for {sku} from today on. The forecasts are created by "
            "python -m scripts.update_forecasts."
        )
    daily = [ForecastDay(day=r["forecast_date"], quantity=float(r["quantity"])) for r in rows]
    return DemandForecast(
        sku=sku,
        product_name=product.data[0]["name"],
        unit=product.data[0]["unit"],
        model=FORECAST_MODEL,
        days=len(daily),
        total=round(sum(d.quantity for d in daily), 2),
        daily=daily,
    )


def get_replenishment_plan() -> ReplenishmentPlan:
    """Get what to order now, per product, calculated by the ordering rules (never
    estimate these numbers yourself). For each product: stock on hand, units already on
    order, reorder point, whether an order is needed, the quantity to order (forecast
    over lead time + review period, plus safety stock, minus stock and open orders, at
    least the supplier minimum), its value in EUR, the required approver, and whether the
    order is allowed (with reasons when not). Only suggests: creates no orders. Use this
    to decide which purchase orders to create, or to answer 'what should we order?'.
    """
    try:
        plans = plan_replenishment()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(
            f"Could not calculate the replenishment plan: {type(exc).__name__}: {exc}"
        ) from exc

    lines = [ReplenishmentLine(**asdict(plan)) for plan in plans]
    return ReplenishmentPlan(
        to_order=sum(1 for line in lines if line.needs_order and line.allowed and line.quantity > 0),
        lines=lines,
    )
