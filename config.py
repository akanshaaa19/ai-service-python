"""
Runtime configuration. Everything the service needs comes from env vars so
the same image runs locally, on Bunnyshell, and against either a mock or
the real Glific MCP without a code change.
"""
import os

# FR-4 — the real hosted Glific MCP ("Model B"): one multi-tenant service that
# holds no credentials and authenticates per request from these headers.
MCP_URL = os.environ.get("GLIFIC_MCP_URL", "")
MCP_BASE_URL = os.environ.get("GLIFIC_BASE_URL", "")
MCP_PHONE = os.environ.get("GLIFIC_PHONE", "")
MCP_PASSWORD = os.environ.get("GLIFIC_PASSWORD", "")

# FR-3 — where the transcript actually lives. Unset falls back to in-process
# memory so the service still boots, but threads then die with the process.
DATABASE_URL = os.environ.get("DATABASE_URL", "")

MODEL = os.environ.get("AI_MODEL", "claude-opus-5")


def mcp_configured() -> bool:
    return bool(MCP_URL and MCP_BASE_URL and MCP_PHONE and MCP_PASSWORD)


def mcp_headers() -> dict:
    return {
        "X-Glific-Base-Url": MCP_BASE_URL,
        "X-Glific-Phone": MCP_PHONE,
        "X-Glific-Password": MCP_PASSWORD,
    }


# FR-11 -- tracing. LangSmith needs no code: langchain traces automatically when
# these are set, so this only reports whether it is on. Note the current env var
# names are LANGSMITH_*; the older LANGCHAIN_* names still work as aliases but
# should not be relied on.
def tracing_enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes")
