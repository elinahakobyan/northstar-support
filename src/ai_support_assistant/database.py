import json
import sqlite3
from contextlib import closing

from ai_support_assistant.config import DB_PATH

SEED_ORDERS = [
    ("15482", "anna", "Anna", "Headphones", 12999, "delivered", "2026-12-01"),
    ("15490", "david", "David", "Keyboard", 8999, "in_transit", "2026-12-02"),
    ("15501", "maria", "Maria", "Monitor", 29999, "processing", "2026-12-03"),
]


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with closing(get_connection()) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT,
            customer_name TEXT NOT NULL, message TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general', order_id TEXT,
            status TEXT NOT NULL DEFAULT 'pending', created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS orders (
            id TEXT PRIMARY KEY, customer_id TEXT, customer_name TEXT NOT NULL,
            product_name TEXT NOT NULL, amount_cents INTEGER NOT NULL,
            status TEXT NOT NULL, created_at TEXT NOT NULL
        )""")
        for table in ("tickets", "orders"):
            columns = {
                row[1] for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if "customer_id" not in columns:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN customer_id TEXT")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(tickets)")}
        for name in (
            "summary",
            "draft_response",
            "approved_response",
            "sources_json",
            "tool_log_json",
            "error_code",
            "updated_at",
        ):
            if name not in columns:
                connection.execute(f"ALTER TABLE tickets ADD COLUMN {name} TEXT")
        connection.executemany(
            """INSERT INTO orders
            (id, customer_id, customer_name, product_name, amount_cents, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING""",
            SEED_ORDERS,
        )
        for _, customer_id, name, *_ in SEED_ORDERS:
            connection.execute(
                "UPDATE orders SET customer_id=? WHERE id IN (SELECT id FROM orders WHERE customer_name=? AND customer_id IS NULL)",
                (customer_id, name),
            )
        connection.execute(
            "UPDATE tickets SET status='failed', error_code='interrupted' WHERE status IN ('pending', 'processing')"
        )
        connection.commit()


def create_ticket(customer_id: str, customer_name: str, message: str) -> dict:
    with closing(get_connection()) as connection:
        cursor = connection.execute(
            "INSERT INTO tickets (customer_id, customer_name, message, category, status) VALUES (?, ?, ?, 'general', 'pending')",
            (customer_id, customer_name, message),
        )
        connection.commit()
        return get_ticket(cursor.lastrowid)


def update_ticket(ticket_id: int, **fields) -> dict:
    allowed = {
        "category",
        "order_id",
        "status",
        "summary",
        "draft_response",
        "approved_response",
        "sources_json",
        "tool_log_json",
        "error_code",
    }
    if not fields or fields.keys() - allowed:
        raise ValueError("Invalid ticket update")
    assignments = ", ".join(f"{key}=?" for key in fields)
    with closing(get_connection()) as connection:
        connection.execute(
            f"UPDATE tickets SET {assignments}, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (*fields.values(), ticket_id),
        )
        connection.commit()
    return get_ticket(ticket_id)


def get_ticket(ticket_id: int) -> dict | None:
    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT * FROM tickets WHERE id=?", (ticket_id,)
        ).fetchone()
        return _ticket(row) if row else None


def get_tickets(
    customer_id: str | None = None,
    status: str | None = None,
    category: str | None = None,
) -> list[dict]:
    clauses, params = [], []
    for field, value in (
        ("customer_id", customer_id),
        ("status", status),
        ("category", category),
    ):
        if value is not None:
            clauses.append(f"{field}=?")
            params.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(get_connection()) as connection:
        return [
            _ticket(row)
            for row in connection.execute(
                "SELECT * FROM tickets" + where + " ORDER BY id DESC", params
            )
        ]


def get_order(order_id: str, customer_id: str | None = None) -> dict | None:
    query = "SELECT * FROM orders WHERE id=?"
    params = (order_id,)
    if customer_id is not None:
        query += " AND customer_id=?"
        params = (order_id, customer_id)
    with closing(get_connection()) as connection:
        row = connection.execute(query, params).fetchone()
        return dict(row) if row else None


def _ticket(row: sqlite3.Row) -> dict:
    result = dict(row)
    result["sources"] = json.loads(result.pop("sources_json") or "[]")
    result["tool_log"] = json.loads(result.pop("tool_log_json") or "[]")
    return result
