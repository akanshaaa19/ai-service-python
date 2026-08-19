# AI Service — Python / LangGraph

Generic skill runner for the Glific AI framework. Glific owns skill definitions,
sessions and audit; this service interprets a definition it is handed, grounds it
in the org's real Glific data over MCP, and keeps conversation state in a durable
thread that Glific refers to by id.

Substrate comparison counterpart: `../ai-service-elixir` (elixir-langchain).
Decision and requirement list: `../plans/ai-orchestration/substrate-decision.md`.
Build record: `../plans/ai-orchestration/experiment-build-log.md`.

## What it implements

| FR | Status | How |
|---|---|---|
| FR-1 skill-as-data | ✅ | `skills.py` interprets the definition from the `/run` body — no per-skill code |
| FR-3 externalised transcript | ✅ | LangGraph `AsyncPostgresSaver` keyed by `thread_id`; Glific stores only the id |
| FR-4 real MCP reads | ✅ | `tools.py` loads all read tools from the hosted Glific MCP via `langchain-mcp-adapters` |
| FR-5 multi-step tool loop | ✅ | `graph.py` — agent ⇄ tools until done |
| FR-12 single entry point | ✅ | `router.py` picks the skill from the menu; falls back to a general turn |
| FR-7 confirm gate | ⬜ | out of demo scope — LangGraph `interrupt()` is the intended mechanism |
| FR-11 tracing | ⬜ | LangFuse is in requirements.txt but not wired |

## Environment

```
ANTHROPIC_API_KEY=...           # required
DATABASE_URL=postgres://...     # FR-3. Unset = in-memory, threads die on restart
GLIFIC_MCP_URL=https://glific-mcp-177198611015.asia-south1.run.app/mcp
GLIFIC_BASE_URL=https://api.prod.glific.com
GLIFIC_PHONE=...
GLIFIC_PASSWORD=...             # unset MCP vars = mock tool fallback
AI_MODEL=claude-opus-5          # optional
```

## Run locally

```
pip install -r requirements.txt
uvicorn main:app --reload --port 8001
```

## Endpoints

- `GET /health` — reports whether MCP is configured, which tools loaded, and whether threads are durable
- `POST /run` — run a skill (or route free text to one)
- `GET /threads/{thread_id}` — read a thread's transcript back, proving FR-3

```bash
# FR-12: no skill supplied, router decides
curl -s -X POST localhost:8001/run -H 'content-type: application/json' -d '{
  "job_id": "1",
  "content": {"text": "which of my flows have dead ends?"},
  "skills_menu": [{"name": "flow-review", "description": "Review a flow for structural problems"}]
}'

# FR-3: pass the returned thread_id back to continue the same conversation
curl -s -X POST localhost:8001/run -H 'content-type: application/json' \
  -d '{"job_id":"2","thread_id":"glific-...","content":{"text":"and the first one?"}}'
```
