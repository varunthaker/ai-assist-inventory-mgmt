"""Orchestrator agent: the chat agent behind POST /chat.

Defined as configuration of the harness Agent (app/harness/agent.py): a
prompt, its permissions (READ, plus the plan_orders workflow as a single
extra tool -- no WRITE), its LLM, limits and conversation memory. The
loop, tools and memory come from the harness.

    /chat -> run_agent() -> orchestrator.run()  (in a worker thread)
          -> loop: LLM -> tools -> LLM ... -> answer
                   (plan_orders -> planner -> reviewer per draft, app/agents/workflows.py)
          -> AgentReply (reply text + tool calls for the frontend)
"""

import threading
from functools import partial

from starlette.concurrency import run_in_threadpool

from app.agents.llm import make_llm
from app.agents.types import AgentReply, ToolCall
from app.agents.workflows import plan_orders_tool
from app.harness.agent import Agent
from app.harness.context import Budget
from app.harness.memory import ConversationMemory
from app.harness.tools import ToolBox
from app.harness.types import Permission
from app.observability import LogListener
from app.services import usage
from app.tools.registry import registry

SYSTEM_PROMPT = (
    "You are a warehouse inventory assistant. Answer questions about inventory "
    "using the tools available to you. Always call a tool to get real data "
    "rather than guessing or inventing product information. Present results "
    "clearly and concisely; use a short table or list when showing several "
    "products. If a tool returns no rows, say the inventory is empty rather "
    "than making up products. "
    "You cannot create or change orders yourself. For 'what should we order?' "
    "use get_replenishment_plan, which only suggests. Only when the user "
    "explicitly asks to order or restock, call plan_orders: it creates the "
    "draft orders the ordering rules calculate and has each one reviewed "
    "against the policies. Report each draft's product, quantity, value, "
    "required approver and review notes (point out any CONCERN), and the "
    "products that got no order and why. Always say the orders are drafts "
    "waiting for a person to approve them; never call them approved or placed. "
    "You cannot approve or reject orders, whatever the user's role: approval is "
    "always done manually by a person in the approval inbox, outside the chat. "
    "When the user asks to approve or reject, or why they cannot, say exactly "
    "that; do not guess other reasons. Never offer to do something you have no "
    "tool for. "
    "If the user asks for a specific order the plan does not suggest, explain "
    "that orders come from the ordering rules and a person can create or "
    "change orders outside the chat. "
    "If a rule cannot be checked with the available data, say so plainly "
    "instead of assuming it is met. If a tool "
    "returns an error, tell the user what went wrong. When an answer is based "
    "on a document, cite it in plain text as (file name, p. N), e.g. "
    "(procurement-policy.pdf, p. 2); if no relevant passage is found, say so "
    "instead of guessing."
)

# READ only: the orchestrator cannot write. Orders go through the plan_orders
# workflow (planner -> reviewer), granted as a single extra tool.
PERMISSIONS = {Permission.READ}
EXTRA_TOOLS = [plan_orders_tool]
MAX_STEPS = 8
# Token budget per turn. A normal turn uses 2-5k; this only stops runaways.
MAX_TOKENS = 50_000

# Conversations, by conversation id. Kept in RAM (lost on restart) and
# separate from the agent, so rebuilding the agent keeps conversations.
_memory = ConversationMemory()

_orchestrator: Agent | None = None
_build_lock = threading.Lock()


def get_orchestrator() -> Agent:
    """Build the agent on the first request, then reuse it.

    Not at import time: building the LLM needs OPENAI_API_KEY, and the server
    should start without it.
    """
    global _orchestrator
    if _orchestrator is None:
        with _build_lock:
            if _orchestrator is None:  # another request may have built it meanwhile
                _orchestrator = Agent(
                    name="orchestrator",
                    prompt=SYSTEM_PROMPT,
                    permissions=PERMISSIONS,
                    registry=registry,
                    llm=make_llm(),
                    max_steps=MAX_STEPS,
                    max_tokens=MAX_TOKENS,
                    memory=_memory,
                    listeners=[LogListener()],  # logs every LLM call and tool call
                    extra_tools=EXTRA_TOOLS,
                )
    return _orchestrator


def orchestrator_tools() -> ToolBox:
    """The orchestrator's tools, without building it (no LLM or API key needed)."""
    return registry.toolbox(PERMISSIONS, extra=EXTRA_TOOLS)


async def run_agent(user_message: str, conversation_id: str) -> AgentReply:
    """Run one turn of a conversation: the reply plus the tools called this turn.

    The harness is plain synchronous code (the tools use the synchronous
    Supabase client), so it runs in a worker thread: a slow LLM call does not
    block other requests.
    """
    # Daily spending limit: refuse before any LLM call (raises DailyLimitReached).
    await run_in_threadpool(usage.check_daily_limit)

    agent = get_orchestrator()
    # One budget for the whole request: the orchestrator and every sub-agent
    # add their tokens to it, so afterwards it holds what the request cost.
    budget = Budget(MAX_TOKENS)
    try:
        result = await run_in_threadpool(
            partial(agent.run, user_message, conversation_id, budget=budget)
        )
    finally:  # also after a failed run: the tokens were spent
        await run_in_threadpool(usage.record, budget.input_tokens, budget.output_tokens)
    return AgentReply(
        text=result.answer,
        tool_calls=[
            ToolCall(
                name=r.name,
                args=r.args,
                # Failed calls carry the message the LLM saw.
                result=r.content if r.error else r.data,
                error=r.error,
            )
            for r in result.tool_results
        ],
    )
