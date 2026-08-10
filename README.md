# AI Service — Python sandbox (LangGraph)

Isolated capability test for LangGraph/LangChain/LangFuse — the currently documented AI Service design.

Comparison counterpart: the Elixir sandbox testing `elixir-langchain` in isolation (separate repo). Full writeup of both, plus why they ended up as isolated repos rather than living inside Glific, is in `plans/ai-orchestration/sandbox-testing-log.md` in the main `glific` repo.

## Status

Step 2 scope only (prove the wire): `/health` and `/run` (echo), no real LangGraph graph run yet.

## Run locally

```
pip install -r requirements.txt
uvicorn main:app --reload --port 8001
```
