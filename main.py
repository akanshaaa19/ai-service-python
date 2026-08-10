"""
AI Service — Python/LangGraph sandbox variant.

Step 3 scope: real LangGraph agent loop with tool-calling (graph.py), against
a mock get_flow tool (tools.py) standing in for the real MCP call until its
endpoint/auth details are wired in. No MCP call yet, no LangFuse tracing yet.
"""
import os

from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from graph import graph

app = FastAPI(title="Glific AI Service (Python/LangGraph sandbox)")

MCP_BASE_DOMAIN = os.environ.get("MCP_BASE_DOMAIN", "")
MCP_STAFF_USERNAME = os.environ.get("MCP_STAFF_USERNAME", "")
MCP_STAFF_PASSWORD = os.environ.get("MCP_STAFF_PASSWORD", "")


def mcp_url_for(shortcode: str) -> str:
    """MCP is per-org, not one fixed endpoint: api.<shortcode>.<base_domain>."""
    return f"https://api.{shortcode}.{MCP_BASE_DOMAIN}"


class RunRequest(BaseModel):
    job_id: str
    skill_name: str
    content: dict
    org_shortcode: str | None = None


class RunResponse(BaseModel):
    job_id: str
    result: dict
    cost_tokens: int = 0


@app.get("/health")
def health():
    return {"status": "ok", "mcp_configured": bool(MCP_BASE_DOMAIN)}


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest):
    flow_id = req.content.get("flow_id")
    prompt = (
        f"Review flow {flow_id}. Call get_flow to read its structure, "
        "then summarize what it does and flag anything that looks wrong."
    )
    final_state = graph.invoke({"messages": [HumanMessage(content=prompt)]})
    answer = final_state["messages"][-1].content

    tool_calls_made = [
        m.name for m in final_state["messages"] if getattr(m, "type", None) == "tool"
    ]

    return RunResponse(
        job_id=req.job_id,
        result={"skill_name": req.skill_name, "answer": answer, "tools_called": tool_calls_made},
        cost_tokens=0,
    )
