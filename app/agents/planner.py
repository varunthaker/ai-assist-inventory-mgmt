"""Replenishment planner agent: turns the replenishment plan into draft orders.

A sub-agent, started by the plan_orders workflow (step G4), never by the user
directly. Configuration of the harness Agent, like the orchestrator:

    permissions  READ + WRITE  -- it must create orders (drafts only: a person
                                  approves them later, through an endpoint)
    memory       none          -- every run is a fresh task (context isolation)

The numbers come from code: get_replenishment_plan calculates what to order,
create_purchase_order checks the supplier minimum and limits and calculates
value and approver. The planner decides nothing numeric; it acts on the plan
and explains it.
"""

from app.harness.agent import Agent
from app.harness.llm import LLM
from app.harness.tools import ToolRegistry
from app.harness.types import Permission
from app.observability import LogListener
from app.tools.registry import registry as default_registry

PROMPT = (
    "You are the replenishment planner of a warehouse. Your job: create draft "
    "purchase orders for the products that need restocking now.\n"
    "1. Call get_replenishment_plan once. Its numbers are calculated by the "
    "ordering rules; never change or estimate them.\n"
    "2. For every line with needs_order true, allowed true and quantity above 0, "
    "call create_purchase_order with exactly that sku and quantity. Create no "
    "other orders and never order a product twice.\n"
    "3. Answer with a short summary: each draft created (order id, SKU, "
    "quantity, total value in EUR, required approver) and each product that "
    "needs an order but got none, with the reason. If no product needs an "
    "order, say so.\n"
    "If a tool returns an error, do not retry with other numbers; report it. "
    "The orders are drafts: a person approves them later. Never call an order "
    "approved or placed."
)

PERMISSIONS = {Permission.READ, Permission.WRITE}
MAX_STEPS = 6  # plan, orders (may come in one step), answer -- with room for an error
# Own budget when run alone. Run from plan_orders, it shares the request's budget.
MAX_TOKENS = 30_000


def make_planner(llm: LLM, registry: ToolRegistry = default_registry) -> Agent:
    return Agent(
        name="planner",
        prompt=PROMPT,
        permissions=PERMISSIONS,
        registry=registry,
        llm=llm,
        max_steps=MAX_STEPS,
        max_tokens=MAX_TOKENS,
        listeners=[LogListener()],
    )
