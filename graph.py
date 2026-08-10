"""
Minimal LangGraph agent loop: model decides whether to call a tool, tool
runs, result goes back to the model, model answers. This is the shape every
skill will reuse — flow-review and flow-tester differ only in their prompt
and tools, not in this graph structure.
"""
from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from tools import TOOLS

model = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0).bind_tools(TOOLS)


def call_model(state: MessagesState):
    return {"messages": [model.invoke(state["messages"])]}


def should_continue(state: MessagesState):
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("agent", call_model)
graph_builder.add_node("tools", ToolNode(TOOLS))
graph_builder.set_entry_point("agent")
graph_builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "agent")

graph = graph_builder.compile()
