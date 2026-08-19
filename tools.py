"""
FR-4 — tool surface.

Real tools come from the hosted Glific MCP over streamable HTTP, loaded once
at startup and reused. `langchain-mcp-adapters` converts every MCP tool the
server exposes into a LangChain tool, so the service gets the whole read
surface (get_flow, list_templates, get_contact, search_conversations, ...)
without naming them one by one.

If MCP isn't configured the mock stays in place, so the service still runs
and the demo degrades to something rather than nothing.
"""
import logging

from langchain_core.tools import tool

import config

logger = logging.getLogger(__name__)

_cached_tools: list | None = None


@tool
def get_flow_mock(flow_id: int) -> dict:
    """Fetch a flow's structure by ID. Returns nodes and their exits. MOCK DATA."""
    return {
        "flow_id": flow_id,
        "name": "Sandbox test flow",
        "nodes": [
            {"uuid": "n1", "type": "send_msg", "text": "Welcome!", "exits": ["n2"]},
            {"uuid": "n2", "type": "wait_for_response", "exits": ["n3", None]},
            {"uuid": "n3", "type": "send_msg", "text": "Thanks!", "exits": []},
        ],
    }


async def load_tools() -> list:
    """Load the MCP tool surface once; fall back to the mock if unconfigured."""
    global _cached_tools
    if _cached_tools is not None:
        return _cached_tools

    if not config.mcp_configured():
        logger.warning("MCP not configured (GLIFIC_MCP_URL/BASE_URL/PHONE/PASSWORD) — using mock tools")
        _cached_tools = [get_flow_mock]
        return _cached_tools

    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            "glific": {
                "url": config.MCP_URL,
                "transport": "streamable_http",
                "headers": config.mcp_headers(),
            }
        }
    )
    _cached_tools = await client.get_tools()
    logger.info("Loaded %d tools from Glific MCP: %s",
                len(_cached_tools), [t.name for t in _cached_tools])
    return _cached_tools


def tool_names(tools: list) -> list[str]:
    return [t.name for t in tools]


def select(tools: list, allowed: list[str] | None) -> list:
    """
    FR-1 — a skill declares which tools it may call, by name. An empty or
    missing list means "every read tool", which is what a general-purpose
    copilot skill wants. Unknown names are ignored rather than fatal, so a
    skill definition written against a newer MCP still runs.
    """
    if not allowed:
        return tools
    return [t for t in tools if t.name in allowed] or tools
