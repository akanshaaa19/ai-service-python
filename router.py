"""
FR-12 — the single conversational entry point.

There is no skill picker. A person writes anything into one chat box; this
module reads the skills menu Glific sent and decides which skill should
answer. If nothing fits, it returns None and the caller runs a plain
general-purpose turn instead of forcing a bad match -- that fallback is what
makes it a copilot rather than a menu.

This is the piece that replaces Dify-as-router: the menu is passed in from
`ai_skills` on every call, so it can never drift out of sync the way Dify's
hand-maintained workflow config does.
"""
import logging

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

import config

logger = logging.getLogger(__name__)


class Route(BaseModel):
    """The router's decision."""

    skill_name: str | None = Field(
        description="Name of the skill that should handle this message, "
        "exactly as given in the menu. Null if no skill is a good fit."
    )
    reasoning: str = Field(description="One short sentence on why.")


ROUTER_PROMPT = """You route a Glific staff member's message to the right skill.

Available skills:
{menu}

Pick the single skill whose description best matches what the person is asking \
for. If none of them genuinely fit -- the person is asking a general question, \
saying hello, or asking something no skill covers -- return null for \
skill_name. Do not force a match; a general answer is better than the wrong \
skill."""


async def route(text: str, menu: list[dict]) -> Route:
    if not menu:
        return Route(skill_name=None, reasoning="no skills registered")

    rendered = "\n".join(
        f"- {s['name']}: {s.get('description') or '(no description)'}" for s in menu
    )
    model = ChatAnthropic(model=config.MODEL).with_structured_output(Route)

    decision = await model.ainvoke(
        [
            ("system", ROUTER_PROMPT.format(menu=rendered)),
            ("human", text),
        ]
    )

    # A model can name a skill that isn't on the menu. Treat that as "no
    # match" rather than passing an unknown name downstream.
    valid = {s["name"] for s in menu}
    if decision.skill_name and decision.skill_name not in valid:
        logger.warning("router picked unknown skill %r; falling back to general",
                       decision.skill_name)
        return Route(skill_name=None,
                     reasoning=f"router named unknown skill {decision.skill_name!r}")

    logger.info("routed to %r: %s", decision.skill_name, decision.reasoning)
    return decision
