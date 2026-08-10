"""
Mock MCP tools, standing in for real Glific MCP calls until the real
endpoint/auth details (api.<shortcode>.<base_domain>, staff creds) are wired
in. Same function signature/shape the real tool will have, so swapping the
body for a real HTTP call later doesn't change the tool-calling graph at all.
"""
from langchain_core.tools import tool


@tool
def get_flow(flow_id: int) -> dict:
    """Fetch a flow's structure by ID. Returns nodes and their exits."""
    return {
        "flow_id": flow_id,
        "name": "Sandbox test flow",
        "nodes": [
            {"uuid": "n1", "type": "send_msg", "text": "Welcome!", "exits": ["n2"]},
            {"uuid": "n2", "type": "wait_for_response", "exits": ["n3", None]},
            {"uuid": "n3", "type": "send_msg", "text": "Thanks!", "exits": []},
        ],
    }


TOOLS = [get_flow]
