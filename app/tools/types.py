"""Data shapes the tools return.

The agent receives these as JSON, and /chat passes the same JSON to the
frontend in `tool_calls` (tables, order cards, policy sources). Field
descriptions tell the model what each value means.
"""

from pydantic import BaseModel, Field


class Product(BaseModel):
    sku: str = Field(description="Stock keeping unit, e.g. 'PAL-STD-001'.")
    name: str
    category: str | None = None
    quantity: int = Field(description="Units currently on hand.")
    reorder_point: int | None = Field(
        default=None,
        description="Set per product: restock when quantity falls below this. Null if not set.",
    )
    safety_stock: int | None = Field(
        default=None,
        description="Set per product: buffer still in stock when a delivery arrives.",
    )
    unit: str | None = Field(default=None, description="Unit of measure, e.g. 'pcs', 'rolls'.")
    unit_price: float | None = Field(
        default=None, description="Price per unit in EUR; null if unknown."
    )


class ProductList(BaseModel):
    count: int
    products: list[Product]


class LowStockItem(Product):
    shortfall: int = Field(description="reorder_point minus quantity.")


class LowStockReport(BaseModel):
    category: str | None = Field(description="The category filter used, or null for all.")
    count: int
    items: list[LowStockItem]
    not_set: list[str] = Field(
        default_factory=list,
        description="SKUs with no reorder point set; not judged low or ok.",
    )


class SupplierInfo(BaseModel):
    sku: str
    product_name: str
    supplier_name: str
    lead_time_days: int | None = Field(
        default=None, description="Days from placing an order to delivery."
    )
    min_order_qty: int | None = Field(
        default=None, description="Smallest quantity this supplier accepts per order."
    )
    contact_email: str | None = None


class ForecastDay(BaseModel):
    day: str = Field(description="Date, YYYY-MM-DD.")
    quantity: float = Field(description="Expected units sold that day.")


class DemandForecast(BaseModel):
    sku: str
    product_name: str
    unit: str | None = None
    model: str = Field(description="Forecast method, e.g. 'weekday_moving_average'.")
    days: int
    total: float = Field(description="Expected units sold over all the days.")
    daily: list[ForecastDay]


class PolicyPassage(BaseModel):
    source: str = Field(description="File name of the document the passage comes from.")
    pages: str = Field(description="Page or page range, e.g. '2' or '1-2'.")
    similarity: float = Field(description="Cosine similarity to the query, 0-1 (higher is closer).")
    text: str = Field(description="The passage text.")


class PolicySearchResult(BaseModel):
    query: str
    count: int
    # `results: [{source, pages, text}]` is also the shape the chat UI turns
    # into source chips -- keep the field names stable.
    results: list[PolicyPassage]
    message: str | None = Field(
        default=None, description="Set when nothing relevant was found."
    )


class PurchaseOrder(BaseModel):
    order_id: str
    sku: str
    product_name: str
    quantity: int
    unit: str | None = None
    unit_price: float | None = Field(
        default=None, description="Price per unit in EUR; null if unknown."
    )
    total_value: float | None = Field(default=None, description="quantity x unit_price, EUR.")
    required_approver: str | None = Field(
        default=None,
        description="'none', 'warehouse_manager' or 'operations_director', from the policy.",
    )
    status: str = Field(
        description="'draft' (waiting for a person to approve), 'approved' or 'rejected'."
    )
    supplier_name: str | None = None
    created_at: str


class ReplenishmentLine(BaseModel):
    sku: str
    name: str
    supplier: str | None = None
    on_hand: int = Field(description="Units in stock now.")
    on_order: int = Field(description="Units already on draft or recent approved orders.")
    reorder_point: int | None = Field(
        default=None, description="Order when on hand + on order falls below this."
    )
    needs_order: bool = Field(description="True when on hand + on order is below the reorder point.")
    quantity: int = Field(description="Units to order now (calculated); 0 when nothing is needed.")
    unit_price: float | None = Field(default=None, description="Price per unit in EUR.")
    total_value: float | None = Field(default=None, description="quantity x unit_price, EUR.")
    required_approver: str | None = Field(
        default=None,
        description="'none', 'warehouse_manager' or 'operations_director', from the policy.",
    )
    allowed: bool = Field(
        description="False when the order may not be created (e.g. a supplier limit, no price)."
    )
    reasons: list[str] = Field(
        default_factory=list, description="Why an order is not allowed or not possible."
    )


class ReplenishmentPlan(BaseModel):
    to_order: int = Field(description="Products that need an order and may get one now.")
    lines: list[ReplenishmentLine] = Field(description="One line per product.")
