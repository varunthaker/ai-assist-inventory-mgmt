"""Orchestrator agent: the chat agent behind POST /chat.

Defined as configuration of the harness Agent (app/harness/agent.py): a
prompt, its permissions, its LLM, a step limit and conversation memory. The
loop, tools and memory are the harness's; nothing here is LangChain.

    /chat -> run_agent() -> orchestrator.run()  (in a worker thread)
          -> loop: LLM -> tools -> LLM ... -> answer
          -> AgentReply (reply text + tool calls for the frontend)
"""

import logging
import threading
import time

from starlette.concurrency import run_in_threadpool

from app.agents.llm import make_llm
from app.agents.types import AgentReply, ToolCall
from app.harness.agent import Agent
from app.harness.memory import ConversationMemory
from app.harness.types import Permission, RunResult
from app.tools.registry import registry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a warehouse inventory assistant. Answer questions about inventory "
    "using the tools available to you. Always call a tool to get real data "
    "rather than guessing or inventing product information. Present results "
    "clearly and concisely; use a short table or list when showing several "
    "products. If a tool returns no rows, say the inventory is empty rather "
    "than making up products. Never create, change or delete anything (such "
    "as placing an order) unless the user explicitly asks for it. Before "
    "creating or changing anything, first search the company policies for the "
    "rules that apply (for orders: minimum quantities, approval limits, "
    "approved suppliers, emergency rules), follow them, and tell the user which "
    "rules apply. If a rule cannot be checked with the available data (for "
    "example an approval limit based on order value when prices are unknown), "
    "say so plainly instead of assuming it is met. If a tool "
    "returns an error, tell the user what went wrong. When an answer is based "
    "on a document, cite it in plain text as (file name, p. N), e.g. "
    "(procurement-policy.pdf, p. 2); if no relevant passage is found, say so "
    "instead of guessing."
)

PERMISSIONS = {Permission.READ, Permission.WRITE}
MAX_STEPS = 8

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
                    memory=_memory,
                )
    return _orchestrator


def _run(user_message: str, conversation_id: str) -> RunResult:
    agent = get_orchestrator()
    started = time.perf_counter()
    try:
        result = agent.run(user_message, conversation_id=conversation_id)
    except Exception as exc:
        logger.error(
            "[%s] conv=%s failed after %.1fs: %s: %s",
            agent.name, conversation_id, time.perf_counter() - started, type(exc).__name__, exc,
        )
        raise
    # One summary line per turn; step-by-step detail comes back with harness events.
    errors = sum(r.error for r in result.tool_results)
    logger.info(
        "[%s] conv=%s steps=%d tools=%d (%d errors) tokens=%d in / %d out %.1fs stopped=%s",
        agent.name, conversation_id, result.steps, len(result.tool_results), errors,
        result.input_tokens, result.output_tokens, time.perf_counter() - started, result.stopped,
    )
    return result


async def run_agent(user_message: str, conversation_id: str) -> AgentReply:
    """Run one turn of a conversation: the reply plus the tools called this turn.

    The harness is plain synchronous code (the tools use the synchronous
    Supabase client), so it runs in a worker thread: a slow LLM call does not
    block other requests.
    """
    result = await run_in_threadpool(_run, user_message, conversation_id)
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
