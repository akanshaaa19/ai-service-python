"""
AI Service — Python/LangGraph.

A generic skill runner. Glific owns the skill definitions and the audit trail;
this service interprets whatever definition it's handed, grounds it in the
org's real Glific data over MCP, and keeps the conversation in a durable
thread that Glific refers to by id.

Implements FR-1 (skill as data), FR-3 (externalised transcript), FR-4 (real
MCP reads), FR-5 (multi-step tool loop) and FR-12 (single entry point).
See plans/ai-orchestration/substrate-decision.md for the full requirement list.
"""
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
import graph as graph_mod
import router
import skills
import tools as tools_mod

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_tools: list = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Both of these are startup-once: the MCP tool list and the durable
    # thread store. Doing them per request would re-login to Glific and
    # re-run the checkpointer migration on every call.
    await graph_mod.init_checkpointer()
    global _tools
    _tools = await tools_mod.load_tools()
    yield
    await tools_mod.close_tools()
    await graph_mod.close_checkpointer()


app = FastAPI(title="Glific AI Service (Python/LangGraph)", lifespan=lifespan)

# Wide open on purpose: this is a sandbox reached from a local HTML demo page
# and from Bunnyshell, so the origin varies. Tighten before anything real.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Skill(BaseModel):
    """FR-1 — a skill definition, as stored in ai_skills and sent per call."""

    name: str
    description: str | None = None
    prompt: str | None = None
    tools: list[str] | None = None
    context: list[dict] | None = None
    output_schema: dict | None = None


class RunRequest(BaseModel):
    job_id: str
    content: dict = Field(default_factory=dict)
    # FR-3: absent on the first turn, then Glific sends back what we returned.
    thread_id: str | None = None
    # FR-1: the definition travels with the request. Null means "you decide".
    skill: Skill | None = None
    # FR-12: the menu the router picks from, straight from ai_skills.
    skills_menu: list[dict] = Field(default_factory=list)
    org: dict | None = None


class RunResponse(BaseModel):
    job_id: str
    thread_id: str
    skill_name: str | None
    routed: bool
    result: dict
    cost_tokens: int = 0


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "mcp_configured": config.mcp_configured(),
        "mcp_tools": tools_mod.tool_names(_tools),
        "durable_threads": bool(config.DATABASE_URL),
        "tracing": config.tracing_enabled(),
        "model": config.MODEL,
        "implements": ["FR-1", "FR-3", "FR-4", "FR-5", "FR-12"],
    }


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str):
    """
    FR-3 proof endpoint. Glific stores only this id; the transcript is
    recoverable here. Used in the demo to show the messages are real and
    persisted without Glific holding them.
    """
    return {"thread_id": thread_id, "messages": await graph_mod.history(thread_id)}


@app.post("/run", response_model=RunResponse)
async def run(req: RunRequest):
    # FR-3 — one durable thread per conversation. Generated once, then owned
    # by Glific as an opaque pointer.
    thread_id = req.thread_id or f"glific-{uuid.uuid4()}"

    # FR-12 — no skill supplied means the person just typed into the chat box.
    skill_dict, routed = await _resolve_skill(req)

    active_tools = tools_mod.select(_tools, skill_dict.get("tools"))
    context_blocks = await skills.prefetch_context(skill_dict, req.content, active_tools)
    system_prompt = skills.build_system_prompt(skill_dict, context_blocks)

    compiled = graph_mod.build(active_tools, system_prompt)

    # Only the new user turn is passed in. Everything earlier is already in
    # the checkpoint under this thread_id -- that is the whole point of FR-3.
    # The system prompt is applied inside the graph, not stored in state.
    final_state = await compiled.ainvoke(
        {"messages": [HumanMessage(content=skills.user_text(req.content))]},
        config={
            "configurable": {"thread_id": thread_id},
            # Carry Glific's own identifiers into the trace so a run can be
            # found from a message in ai_messages, and vice versa. Without
            # this, traces are anonymous and correlating one to a complaint
            # ("this answer was wrong") means guessing by timestamp.
            "metadata": {
                "glific_job_id": req.job_id,
                "glific_thread_id": thread_id,
                "glific_org_id": (req.org or {}).get("id"),
                "skill_name": skill_dict.get("name"),
                "routed": routed,
            },
            "tags": ["glific", skill_dict.get("name") or "general-turn"],
        },
    )

    messages = final_state["messages"]
    answer = graph_mod._text(messages[-1])
    tools_called = [m.name for m in messages if getattr(m, "type", None) == "tool"]

    return RunResponse(
        job_id=req.job_id,
        thread_id=thread_id,
        skill_name=skill_dict.get("name"),
        routed=routed,
        result={
            "skill_name": skill_dict.get("name"),
            "answer": answer,
            "tools_called": tools_called,
            "context_prefetched": len(context_blocks),
            "turns_in_thread": len(messages),
        },
        cost_tokens=_tokens(messages),
    )


async def _resolve_skill(req: RunRequest) -> tuple[dict, bool]:
    """Return (skill definition, whether the router chose it)."""
    if req.skill is not None:
        return req.skill.model_dump(), False

    text = req.content.get("text") or skills.user_text(req.content)
    decision = await router.route(text, req.skills_menu)

    if decision.skill_name:
        chosen = next(s for s in req.skills_menu if s["name"] == decision.skill_name)
        # The menu carries name + description only. The full definition lives
        # in Glific; the menu entry is enough to run when Glific inlines it,
        # and otherwise this degrades to a described general turn.
        return chosen, True

    return {
        "name": None,
        "prompt": "You are the Glific copilot, helping staff at an NGO that uses "
                  "Glific for WhatsApp programs. Answer their question directly. "
                  "Use the available read tools to ground anything specific to "
                  "their account -- never guess at their real data.",
    }, True


def _tokens(messages: list) -> int:
    total = 0
    for m in messages:
        usage = getattr(m, "usage_metadata", None) or {}
        total += usage.get("total_tokens", 0)
    return total
