from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Category = Literal["refund", "delivery", "payment", "general"]
TicketStatus = Literal["pending", "processing", "pending_review", "approved", "rejected", "escalated", "failed"]


class TicketCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    message: str = Field(min_length=3, max_length=5000)


class ReviewAction(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    action: Literal["approve", "reject", "escalate"]
    response: str | None = Field(default=None, max_length=5000)


class TicketAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Category
    order_id: str | None
    summary: str
