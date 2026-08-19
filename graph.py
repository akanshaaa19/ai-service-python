"""
The generic agent loop -- one graph, every skill.

FR-1: the graph structure never changes per skill. flow-review, flow-tester
and a general copilot turn all run this same graph; they differ only in the
system prompt and tool subset the interpreter hands it.

FR-3: the graph is compiled with a durable checkpointer, so conversation state
lives in Postgres keyed by `thread_id`. Glific stores that id and nothing else
-- resuming a conversation means passing the id back, not replaying messages.
"""
import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import config

logger = logging.getLogger(__name__)

_checkpointer = None
_pool = None


async def init_checkpointer():
    """
    Set up the durable thread store. Called once at startup.

    Falls back to in-process memory when DATABASE_URL is unset so the service
    still boots for a local smoke test -- but that fallback loses every thread
    on restart, which is exactly the property FR-3 exists to avoid, so it logs
    loudly rather than silently degrading.
    """
    global _checkpointer, _pool

    if not config.DATABASE_URL:
        from langgraph.checkpoint.memory import MemorySaver

        logger.warning(
            "DATABASE_URL unset — using in-memory checkpointer. Threads will "
            "NOT survive a restart; FR-3 is not actually satisfied in this mode."
        )
        _checkpointer = MemorySaver()
        return _checkpointer

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg_pool import AsyncConnectionPool

    _pool = AsyncConnectionPool(
        conninfo=config.DATABASE_URL,
        max_size=10,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    await _pool.open()
    _checkpointer = AsyncPostgresSaver(_pool)
    await _checkpointer.setup()
    logger.info("Postgres checkpointer ready — threads are durable")
    return _checkpointer


async def close_checkpointer():
    if _pool is not None:
        await _pool.close()


def build(tools: list, system_prompt: str):
    """
    Compile the agent graph for a given tool subset and system prompt.

    The system prompt is injected at model-call time and deliberately NOT
    stored in graph state. Persisting it would append a fresh system message
    to the checkpoint on every turn, and the second turn then fails with
    "Received multiple non-consecutive system messages" -- the transcript
    would carry N system messages interleaved with the conversation. Keeping
    it out of state also means a skill's prompt can be edited between turns
    and the next turn picks it up.
    """
    model = ChatAnthropic(model=config.MODEL).bind_tools(tools)

    def call_model(state: MessagesState):
        messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
        return {"messages": [model.invoke(messages)]}

    def should_continue(state: MessagesState):
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.set_entry_point("agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=_checkpointer)


async def history(thread_id: str) -> list:
    """
    FR-3 read-back: the transcript, fetched from the checkpointer by pointer.
    This is what proves Glific doesn't need to store messages -- the whole
    conversation is recoverable from the thread id alone.
    """
    if _checkpointer is None:
        return []

    from langgraph.graph import MessagesState  # noqa: F811

    state = await _checkpointer.aget({"configurable": {"thread_id": thread_id}})
    if not state:
        return []

    messages = (state.get("channel_values") or {}).get("messages") or []
    return [
        {"type": getattr(m, "type", "?"), "content": _text(m), "name": getattr(m, "name", None)}
        for m in messages
    ]


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        # Claude returns content as a list of blocks; keep only the text ones.
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)
