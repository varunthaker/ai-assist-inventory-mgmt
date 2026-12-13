"""READ tools: products, stock levels, low-stock report, suppliers.

They look at data and change nothing. A failure raises ToolError, whose
message goes back to the model.
"""

from typing import Annotated

from pydantic import Field

from app.db import get_supabase
from app.tools.errors import ToolError
from app.tools.types import Product, ProductList, LowStockItem, LowStockReport, SupplierInfo

# Columns exposed to the agent. Kept explicit rather than "*" so internal
# fields (id, supplier_id, timestamps) stay out of the LLM's context.
PRODUCT_COLUMNS = "sku, name, category, quantity, reorder_threshold, unit, unit_price"




def list_products() -> ProductList:
    """List every product in the warehouse inventory. Returns each product's SKU, name,
    category, current quantity on hand, the reorder threshold at which it should be
    restocked, its unit of measure and its unit price in EUR. Use this for questions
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
    reorder threshold, optionally filtered to one category (e.g. 'packaging', 'pallets',
    'safety'). Each item includes the shortfall (threshold minus quantity) and its unit
    price in EUR. Use this for questions like 'what needs reordering?' or 'what is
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
    # quantity < reorder_threshold check happens here. Fine at this scale;
    # move it into a SQL view or function if the catalogue grows large.
    items = [
        LowStockItem(**row, shortfall=row["reorder_threshold"] - row["quantity"])
        for row in result.data or []
        if row["quantity"] < row["reorder_threshold"]
    ]
    return LowStockReport(category=category, count=len(items), items=items)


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
