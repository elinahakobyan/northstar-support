from pydantic import BaseModel, ConfigDict, Field

from ai_support_assistant.database import get_order


class OrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^\d{5}$")


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3, max_length=500)


def authorized_order(order_id: str, customer_id: str) -> dict | None:
    args = OrderArgs(order_id=order_id)
    return get_order(args.order_id, customer_id)


def order_status(order_id: str, customer_id: str) -> dict | None:
    order = authorized_order(order_id, customer_id)
    return {"id": order["id"], "status": order["status"]} if order else None


def search_knowledge(query: str) -> list[dict]:
    args = SearchArgs(query=query)
    from ai_support_assistant.vector_database import search_documents

    return search_documents(args.query, top_k=3)
