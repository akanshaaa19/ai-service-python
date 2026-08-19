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
from contextlib import AsyncExitStack

from langchain_core.tools import tool

import config

logger = logging.getLogger(__name__)

_cached_tools: list | None = None
_exit_stack: AsyncExitStack | None = None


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
    from langchain_mcp_adapters.tools import load_mcp_tools

    global _exit_stack

    client = MultiServerMCPClient(
        {
            "glific": {
                "url": config.MCP_URL,
                "transport": "streamable_http",
                "headers": config.mcp_headers(),
            }
        }
    )

    # Deliberately NOT client.get_tools(): its own docstring notes "a new
    # session will be created for each tool call". That means every single tool
    # call re-runs the whole MCP handshake -- initialize, SSE stream open,
    # tools/list, tools/call, DELETE -- and because the Glific MCP server
    # authenticates per session, it also re-logs-in to api.prod.glific.com
    # every time. On a multi-tool answer that is several redundant logins.
    #
    # Binding the tools to one long-lived session instead means one handshake
    # and one login for the life of the process.
    _exit_stack = AsyncExitStack()
    session = await _exit_stack.enter_async_context(client.session("glific"))
    _cached_tools = await load_mcp_tools(session)

    logger.info("Loaded %d tools from Glific MCP over one persistent session: %s",
                len(_cached_tools), [t.name for t in _cached_tools])
    return _cached_tools


async def close_tools() -> None:
    """Tear the persistent MCP session down on shutdown."""
    global _exit_stack, _cached_tools
    if _exit_stack is not None:
        await _exit_stack.aclose()
        _exit_stack = None
    _cached_tools = None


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
