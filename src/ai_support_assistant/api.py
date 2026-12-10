import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from ai_support_assistant.config import customer_keys, operator_key
from ai_support_assistant.database import (
    create_ticket,
    get_order,
    get_ticket,
    get_tickets,
    init_db,
    update_ticket,
)
from ai_support_assistant.schemas import (
    Category,
    ReviewAction,
    TicketCreate,
    TicketStatus,
)
from ai_support_assistant.workflow import process_support_request

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="AI Customer Support Assistant", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


def role(authorization: str = Header(default="")) -> tuple[str, str]:
    token = (
        authorization.removeprefix("Bearer ")
        if authorization.startswith("Bearer ")
        else ""
    )
    if not token:
        raise HTTPException(401, "Authentication required")
    if operator_key() and token == operator_key():
        return ("operator", "operator")
    identity = customer_keys().get(token)
    if identity:
        return ("customer", identity)
    raise HTTPException(401, "Invalid credentials")


def customer(principal: tuple[str, str] = Depends(role)) -> str:
    if principal[0] != "customer":
        raise HTTPException(403, "Customer access required")
    return principal[1]


def operator(principal: tuple[str, str] = Depends(role)) -> str:
    if principal[0] != "operator":
        raise HTTPException(403, "Operator access required")
    return principal[1]


def public_ticket(ticket: dict) -> dict:
    return {
        key: ticket[key]
        for key in (
            "id",
            "message",
            "category",
            "status",
            "created_at",
            "approved_response",
        )
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/customer/tickets", status_code=201)
def submit_ticket(payload: TicketCreate, customer_id: str = Depends(customer)):
    started = time.perf_counter()
    ticket = create_ticket(customer_id, customer_id.title(), payload.message)
    update_ticket(ticket["id"], status="processing")
    metrics = {}
    try:
        result = process_support_request(payload.message, customer_id)
        metrics = {
            "retrieval_ms": result.get("retrieval_ms"),
            "generation_ms": result.get("generation_ms"),
            "tokens": result.get("tokens"),
            "tool_calls": len(result.get("tool_log", [])),
        }
        ticket = update_ticket(
            ticket["id"],
            category=result.get("category", "general"),
            order_id=result.get("order_id"),
            summary=result.get("summary"),
            draft_response=result.get("draft_response"),
            sources_json=json.dumps(result.get("sources", [])),
            tool_log_json=json.dumps(result.get("tool_log", [])),
            status=result.get("status", "failed"),
            error_code=result.get("error_code"),
        )
    except Exception:
        log.exception("workflow_failed")
        ticket = update_ticket(
            ticket["id"], status="failed", error_code="workflow_unavailable"
        )
    log.info(
        json.dumps(
            {
                "event": "ticket_processed",
                "ticket_id": ticket["id"],
                "status": ticket["status"],
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                **metrics,
            }
        )
    )
    return public_ticket(ticket)


@app.get("/customer/tickets")
def customer_tickets(customer_id: str = Depends(customer)):
    return [public_ticket(ticket) for ticket in get_tickets(customer_id=customer_id)]


@app.get("/customer/tickets/{ticket_id}")
def customer_ticket(ticket_id: int, customer_id: str = Depends(customer)):
    ticket = get_ticket(ticket_id)
    if ticket is None or ticket["customer_id"] != customer_id:
        raise HTTPException(404, "Ticket not found")
    return public_ticket(ticket)


@app.get("/customer/orders/{order_id}")
def customer_order(order_id: str, customer_id: str = Depends(customer)):
    order = get_order(order_id, customer_id)
    if order is None:
        raise HTTPException(404, "Order not found")
    return {
        key: order[key]
        for key in ("id", "product_name", "amount_cents", "status", "created_at")
    }


@app.get("/operator/tickets")
def operator_tickets(
    status: TicketStatus | None = Query(default=None),
    category: Category | None = Query(default=None),
    _: str = Depends(operator),
):
    return get_tickets(status=status, category=category)


@app.get("/operator/tickets/{ticket_id}")
def operator_ticket(ticket_id: int, _: str = Depends(operator)):
    ticket = get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(404, "Ticket not found")
    order = (
        get_order(ticket["order_id"], ticket["customer_id"])
        if ticket["order_id"]
        else None
    )
    ticket["order"] = order
    return ticket


@app.post("/operator/tickets/{ticket_id}/review")
def review(ticket_id: int, action: ReviewAction, _: str = Depends(operator)):
    ticket = get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(404, "Ticket not found")
    if ticket["status"] not in {"pending_review", "escalated", "failed"}:
        raise HTTPException(409, "Ticket cannot be reviewed in this state")
    if action.action == "approve":
        response = action.response or ticket["draft_response"]
        if not response or len(response.strip()) < 3:
            raise HTTPException(422, "A response is required")
        return update_ticket(
            ticket_id, status="approved", approved_response=response.strip()
        )
    if action.action == "reject":
        return update_ticket(ticket_id, status="rejected", approved_response=None)
    return update_ticket(ticket_id, status="escalated", approved_response=None)
