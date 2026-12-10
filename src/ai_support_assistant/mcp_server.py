"""Local stdio MCP server. Customer identity comes from the trusted client."""

from mcp.server.fastmcp import FastMCP

from ai_support_assistant.business_tools import authorized_order, order_status

mcp = FastMCP("support-business-tools")


@mcp.tool()
def get_authorized_order(order_id: str, customer_id: str) -> dict:
    """Get an order for an authenticated customer, or an empty result."""
    return authorized_order(order_id, customer_id) or {}


@mcp.tool()
def check_order_status(order_id: str, customer_id: str) -> dict:
    """Get an order status for an authenticated customer, or an empty result."""
    return order_status(order_id, customer_id) or {}


if __name__ == "__main__":
    mcp.run(transport="stdio")
