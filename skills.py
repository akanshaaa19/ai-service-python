"""
FR-1 — the skill interpreter.

The AI Service never knows what "flow-review" means. Glific sends the skill's
current definition inside the /run request and this module executes whatever
it's handed. Adding a skill is an `ai_skills` row; nothing here changes.

Definition shape (mirrors the ai_skills table):

    {
      "name": "flow-review",
      "description": "Review a flow and flag structural problems",
      "prompt": "You are reviewing a Glific flow ...",
      "tools": ["get_flow", "list_templates"],       # optional; omit = all
      "context": [                                   # optional prefetch
        {"tool": "get_flow", "params": {"name": "$input.flow_name",
                                        "include_definition": true}}
      ],
      "output_schema": {...}                         # optional, advisory
    }
"""
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def resolve_params(params: dict, content: dict) -> dict:
    """
    Substitute `$input.<key>` references against the message content. A
    reference to a key the caller didn't send resolves to None rather than
    raising -- a skill may declare optional context.
    """
    out = {}
    for key, value in (params or {}).items():
        if isinstance(value, str) and value.startswith("$input."):
            out[key] = content.get(value[len("$input."):])
        else:
            out[key] = value
    return out


async def prefetch_context(skill: dict, content: dict, tools: list) -> list[str]:
    """
    Run the skill's declared `context` entries before the model sees anything.
    This is the grounding step: the model starts with the org's real data in
    hand instead of having to think to ask for it.

    A failing context call is reported into the context rather than aborting
    the run -- a review that says "I couldn't read the flow" is more useful
    than a 500, and it keeps one bad reference from taking down the demo.
    """
    by_name = {t.name: t for t in tools}
    blocks: list[str] = []

    for entry in skill.get("context") or []:
        name = entry.get("tool")
        tool = by_name.get(name)
        if tool is None:
            blocks.append(f"[context] tool {name!r} is not available on this MCP server")
            continue

        args = resolve_params(entry.get("params", {}), content)
        try:
            result = await tool.ainvoke(args)
        except Exception as exc:  # noqa: BLE001 - deliberate: see docstring
            logger.exception("context prefetch failed for %s", name)
            blocks.append(f"[context] {name}({args}) failed: {exc}")
            continue

        blocks.append(f"[context] {name}({args}) returned:\n{_stringify(result)}")

    return blocks


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


def build_system_prompt(skill: dict, context_blocks: list[str]) -> str:
    """The skill's own prompt, plus whatever its context declarations fetched."""
    parts = [skill.get("prompt") or "You are a helpful assistant for Glific staff."]

    if context_blocks:
        parts.append(
            "You have been given the following data from this organisation's "
            "live Glific account. Ground your answer in it. Do not invent flow "
            "names, node ids, or template names that do not appear in it or in "
            "a tool result."
        )
        parts.extend(context_blocks)

    if schema := skill.get("output_schema"):
        parts.append(f"Shape your final answer to this output schema:\n{_stringify(schema)}")

    return "\n\n".join(parts)


def user_text(content: dict) -> str:
    """
    What the person actually asked. A free-text copilot turn carries `text`;
    a structured skill invocation carries fields instead, so fall back to
    rendering the content so the model always has something concrete.
    """
    if text := content.get("text"):
        return text
    return f"Run this skill against the following input:\n{_stringify(content)}"
