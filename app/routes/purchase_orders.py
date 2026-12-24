"""Purchase orders: approval inbox, approve, reject.

The only way an order is approved: a person calls this API. Agents create
drafts (plan_orders) but have no tool to decide them.

    GET  /purchase-orders?status=draft      approval inbox
    POST /purchase-orders/{id}/approve      draft -> approved
    POST /purchase-orders/{id}/reject       draft -> rejected, with a reason

Who may decide: role at least the order's required approver (403 otherwise).
The role is sent in the request for now -- there is no login yet.
"""

from fastapi import APIRouter, HTTPException
from fastapi import status as http
from starlette.concurrency import run_in_threadpool

from app.routes.types import ApproveRequest, OrderList, OrderStatus, PurchaseOrderOut, RejectRequest
from app.services import purchase_orders as orders

router = APIRouter(prefix="/purchase-orders", tags=["purchase orders"])


@router.get("")
async def list_orders(status: OrderStatus = "draft") -> OrderList:
    """Orders with this status, newest first. Default: the drafts waiting for a decision."""
    rows = await run_in_threadpool(orders.list_orders, status)
    return OrderList(status=status, count=len(rows), orders=[PurchaseOrderOut(**r) for r in rows])


@router.post("/{order_id}/approve")
async def approve(order_id: str, body: ApproveRequest) -> PurchaseOrderOut:
    """Approve a draft. 403 if the role is below the order's required approver."""
    return await _decide(orders.approve, order_id, body.decided_by, body.role)


@router.post("/{order_id}/reject")
async def reject(order_id: str, body: RejectRequest) -> PurchaseOrderOut:
    """Reject a draft with a reason. Same role rule as approving."""
    return await _decide(orders.reject, order_id, body.decided_by, body.role, body.reason)


async def _decide(action, order_id: str, *args) -> PurchaseOrderOut:
    try:
        row = await run_in_threadpool(action, order_id, *args)
    except orders.OrderNotFound as exc:
        raise HTTPException(http.HTTP_404_NOT_FOUND, str(exc)) from exc
    except orders.NotAllowed as exc:
        raise HTTPException(http.HTTP_403_FORBIDDEN, str(exc)) from exc
    except orders.OrderNotDraft as exc:
        raise HTTPException(http.HTTP_409_CONFLICT, str(exc)) from exc
    return PurchaseOrderOut(**row)
