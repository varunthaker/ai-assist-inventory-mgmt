"""Chat route: POST /chat -> orchestrator agent -> tools -> reply.

This route knows nothing about which tools exist. It passes the message to
run_agent() and returns whatever the agent says, so new tools need no change
here either.
"""

import uuid

from fastapi import APIRouter, HTTPException, status

from app.agents.orchestrator import run_agent
from app.tools import POLICY_TOOLS, READ_TOOLS, WRITE_TOOLS
from app.routes.types import ChatRequest, ToolCallInfo, ChatResponse

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message to the warehouse agent and get its reply.

    Messages with the same conversation_id share history (kept in server
    memory until restart), so follow-ups like "order 20 of those" work.
    """
    conversation_id = request.conversation_id or str(uuid.uuid4())
    try:
        answer = await run_agent(request.message, conversation_id)
    except Exception as exc:  # noqa: BLE001 - surface the cause to the caller
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"{type(exc).__name__}: {exc} "
                "(is OPENAI_API_KEY set?)"
            ),
        ) from exc
    return ChatResponse(
        conversation_id=conversation_id,
        reply=answer.text,
        tool_calls=[
            ToolCallInfo(name=c.name, args=c.args, result=c.result, error=c.error)
            for c in answer.tool_calls
        ],
    )


@router.get("/chat/tools")
def tools() -> dict:
    """List the tools the chat agent can use, with their permission group.

    Useful for checking a newly added tool without spending an LLM call.
    """
    groups = {"read": READ_TOOLS, "policy": POLICY_TOOLS, "write": WRITE_TOOLS}
    listed = [
        {
            "name": fn.__name__,
            "permission": group,
            "description": " ".join((fn.__doc__ or "").split()),
        }
        for group, fns in groups.items()
        for fn in fns
    ]
    return {"count": len(listed), "tools": listed}
