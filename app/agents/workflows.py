"""Workflows: fixed steps in code that run agents.

An agent decides its next step itself (the LLM picks the tools). A workflow
does not: the code below always runs planner -> reviewer -> save notes, so the
review can never be skipped. To the orchestrator the workflow is just a tool
(agent-as-tool); the LLM decides *whether* to call it, the code decides *how*.

    plan_orders()
      1. planner agent    creates the draft orders (READ + WRITE)
      2. reviewer agent   once per draft, from a short brief (READ only)
      3. code             saves the reviewer's notes as review_notes
      4. code             returns drafts + notes to the orchestrator

Sub-agents run as children of the run that called the tool: same token
budget, and its run id as their parent_run_id (app/harness/context.py).
"""

import json
import logging

from app.agents.llm import make_llm
from app.agents.planner import make_planner
from app.agents.reviewer import make_reviewer
from app.agents.types import OrderPlanResult, ReviewedDraft
from app.db import get_supabase
from app.harness.context import current_run
from app.harness.tools import Tool
from app.harness.types import Permission, RunResult
from app.tools.registry import registry

logger = logging.getLogger(__name__)

PLANNER_BRIEF = "Create the draft purchase orders needed now."

# The facts of a draft the reviewer gets -- nothing from the planner's chat.
_BRIEF_FIELDS = (
    "order_id", "sku", "product_name", "quantity", "unit", "unit_price",
    "total_value", "required_approver", "supplier_name",
)


def plan_orders() -> OrderPlanResult:
    """Create draft purchase orders for every product that needs restocking now, each
    reviewed against the procurement policies. Runs the replenishment planner (which
    orders exactly what the ordering rules calculate) and then the order review agent
    on each draft. Returns the drafts with value, required approver and review notes,
    and the planner's summary (incl. products that need an order but got none). Only
    call it when the user asks to order or restock. The orders are drafts: a person
    must approve each one before it is placed.
    """
    run = current_run()  # the orchestrator's run, or None if called directly
    parent_run_id = run.run_id if run else None
    budget = run.budget if run else None
    llm = make_llm()

    # 1. Plan: the planner creates the drafts.
    planner = make_planner(llm, registry=registry)
    planned = planner.run(PLANNER_BRIEF, parent_run_id=parent_run_id, budget=budget)
    drafts = created_drafts(planned)

    # 2 + 3. Review each draft, save the notes.
    reviewer = make_reviewer(llm, registry=registry)
    reviewed = []
    for draft in drafts:
        if budget is not None and budget.exhausted:
            notes = "Not reviewed: the request's token budget was used up."
        else:
            review = reviewer.run(
                review_brief(draft), parent_run_id=parent_run_id, budget=budget
            )
            notes = review_notes(review)
        reviewed.append(
            ReviewedDraft(
                order_id=draft["order_id"],
                sku=draft["sku"],
                product_name=draft["product_name"],
                quantity=draft["quantity"],
                total_value=draft.get("total_value"),
                required_approver=draft.get("required_approver"),
                review_notes=notes,
                notes_saved=save_review_notes(draft["order_id"], notes),
            )
        )

    # 4. Report.
    return OrderPlanResult(drafts=reviewed, planner_summary=planned.answer)


def created_drafts(planned: RunResult) -> list[dict]:
    """The orders the planner really created: from its tool results, not its text."""
    return [
        r.data
        for r in planned.tool_results
        if r.name == "create_purchase_order" and not r.error and r.data
    ]


def review_brief(draft: dict) -> str:
    facts = {k: draft.get(k) for k in _BRIEF_FIELDS}
    return "Review this draft purchase order:\n" + json.dumps(facts, ensure_ascii=False)


def review_notes(review: RunResult) -> str:
    if review.stopped == "answer" and review.answer.strip():
        return review.answer.strip()
    if review.stopped == "budget":
        return "Not reviewed: the request's token budget was used up."
    return "Not reviewed: the review did not finish."


def save_review_notes(order_id: str, notes: str) -> bool:
    """Store the notes on the draft. Code writes them; the reviewer cannot write."""
    try:
        (
            get_supabase()
            .table("purchase_orders")
            .update({"review_notes": notes})
            .eq("id", order_id)
            .eq("status", "draft")  # never touch an order a person already decided
            .execute()
        )
    except Exception:  # noqa: BLE001 -- the draft exists; report, don't lose the rest
        logger.exception("Could not save review notes for order %s", order_id)
        return False
    return True


# The orchestrator gets this one tool by name (extra_tools), not the WRITE group.
plan_orders_tool = Tool.from_function(plan_orders, Permission.WRITE)
