"""Tools the agents can call: plain Python functions, grouped by permission.

- READ  -- look at data or documents, change nothing (read.py, policy.py)
- WRITE -- change data (write.py)

A permission says what can go wrong: reading is harmless, writing (e.g.
creating an order) is not. Each agent is given only the groups it needs, e.g.
a review agent gets READ_TOOLS only and so can never write. A tool's docstring is the
description the model sees, and its typed arguments (with Field descriptions)
become the parameters.

Adding a tool: write the function in the module for its topic and add it to
the list for its permission below.
"""

from app.tools.policy import search_procurement_policy
from app.tools.read import (
    check_supplier_lead_time,
    get_demand_forecast,
    get_replenishment_plan,
    get_stock_level,
    list_low_stock_items,
    list_products,
)
from app.tools.write import create_purchase_order

READ_TOOLS = [
    list_products,
    get_stock_level,
    list_low_stock_items,
    check_supplier_lead_time,
    get_demand_forecast,
    get_replenishment_plan,
    search_procurement_policy,
]
WRITE_TOOLS = [create_purchase_order]

ALL_TOOLS = READ_TOOLS + WRITE_TOOLS
