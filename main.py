"""
AI Service — Python/LangGraph sandbox variant.

Step 2 scope only (per the integration kickoff plan): prove the wire between
Glific and this service. Echoes back what it's given — no LangGraph, no model
call, no MCP call yet. Those land once this round-trip is confirmed working.
"""
import os

from fastapi import FastAPI
from pydantic import BaseModel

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
    return RunResponse(
        job_id=req.job_id,
        result={"echo": req.content, "skill_name": req.skill_name},
        cost_tokens=0,
    )
