import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def _call_order_tool(name: str, order_id: str, customer_id: str) -> dict:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "ai_support_assistant.mcp_server"]
    )
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            result = await session.call_tool(
                name, {"order_id": order_id, "customer_id": customer_id}
            )
            if result.isError:
                raise RuntimeError("MCP tool failed")
            if result.structuredContent:
                return result.structuredContent.get("result", result.structuredContent)
            return json.loads(result.content[0].text)


def call_order_tool(name: str, order_id: str, customer_id: str) -> dict:
    if name not in {"get_authorized_order", "check_order_status"}:
        raise ValueError("Unknown MCP tool")
    return asyncio.run(_call_order_tool(name, order_id, customer_id))
