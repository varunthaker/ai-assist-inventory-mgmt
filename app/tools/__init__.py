"""Tools the agents can call: plain Python functions, grouped by permission.

- READ   -- look at data, change nothing (read.py)
- POLICY -- search the uploaded policy documents (policy.py)
- WRITE  -- change data (write.py)

Each agent is given only the groups it needs, e.g. a review agent gets
READ_TOOLS + POLICY_TOOLS and so can never write. A tool's docstring is the
description the model sees, and its typed arguments (with Field descriptions)
become the parameters.

Adding a tool: write the function in the module for its permission and add it
to that module's list below.
"""

from app.tools.policy import search_procurement_policy
from app.tools.read import (
    check_supplier_lead_time,
    get_demand_forecast,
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
]
POLICY_TOOLS = [search_procurement_policy]
WRITE_TOOLS = [create_purchase_order]

ALL_TOOLS = READ_TOOLS + POLICY_TOOLS + WRITE_TOOLS
