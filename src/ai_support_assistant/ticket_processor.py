import re
from ai_support_assistant.llm_service import analyze_ticket
from ai_support_assistant.database import get_order


def classify_ticket(message: str) -> str:
    message = message.lower()

    if "refund" in message or "return" in message:
        return "refund"

    if "delivery" in message:
        return "delivery"

    if "payment" in message:
        return "payment"

    return "general"


def extract_order_id(message: str) -> str | None:
    match = re.search(r"\b\d{5}\b", message)
    return match.group() if match else None


def process_ticket(message: str) -> dict:
    return {
        "message": message,
        "category": classify_ticket(message),
        "order_id": extract_order_id(message),
        "status": "pending_review",
    }


def process_ticket_ai(message: str, customer_id: str | None = None) -> dict:
    analysis = analyze_ticket(message)

    order_id = analysis.order_id

    # Business validation
    if order_id and order_id != extract_order_id(message):
        order_id = None

    order = get_order(order_id, customer_id) if order_id and customer_id else None

    return {
        "message": message,
        "category": analysis.category,
        "order_id": order_id,
        "summary": analysis.summary,
        "order": order,
        "status": "pending_review",
    }


if __name__ == "__main__":
    import json

    result = process_ticket_ai("Where is my order 15490?")

    print(json.dumps(result, indent=4))
