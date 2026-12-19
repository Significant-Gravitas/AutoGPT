"""Per-turn ``<page_suggestion>`` block: workflows the user keeps checking that no page shows.

Otto answers a repeated ask and stops; told which workflows qualify, it can answer
and then offer a page. Derived every turn from the user's reads and runs and the
session's own ``design_page`` calls, and never persisted.
"""

import json
import logging
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone

from backend.api.features.pages.db import RepeatedWorkflow
from backend.copilot.expert_context import escape_prompt_xml_tags
from backend.copilot.model import ChatSession
from backend.copilot.permissions import denied_tool_names
from backend.copilot.service import PAGE_SUGGESTION_TAG
from backend.copilot.session_permissions import resolve_session_permissions
from backend.data.collections.tenancy import acting_tenancy
from backend.data.db_accessors import pages_db

from .design_page import DESIGN_PAGE_TOOL, pages_disabled_tools
from .seen_capabilities import _call_name_and_args

logger = logging.getLogger(__name__)

WINDOW = timedelta(days=14)
# Two earlier reads or runs make the ask that repeats them the third.
EARLIER_USES = 2


async def build_page_suggestion_notice(
    user_id: str | None, session: ChatSession
) -> str:
    """The block for this turn, or ``""``. Never raises: a failed read is no block."""
    if not user_id:
        return ""
    try:
        # An onboarding interview's allowlist withholds it too.
        hidden = denied_tool_names(resolve_session_permissions(session))
        if DESIGN_PAGE_TOOL in hidden | await pages_disabled_tools(session):
            return ""
        since = datetime.now(timezone.utc) - WINDOW
        tenancy = await acting_tenancy(
            user_id, session.organization_id, session.team_id
        )
        found = await pages_db().repeated_workflows(
            user_id, since, EARLIER_USES, organization_id=tenancy.organization_id
        )
    except Exception:
        logger.warning("Could not count the user's repeated workflows", exc_info=True)
        return ""
    offered = _design_page_calls(session)
    return render_page_suggestion(
        [w for w in found if not any(w.library_agent_id in call for call in offered)]
    )


def render_page_suggestion(workflows: list[RepeatedWorkflow]) -> str:
    if not workflows:
        return ""
    # A name is the user's text: a tag in it would cut the block short.
    lines = [
        f"- {escape_prompt_xml_tags(w.name)} (library workflow "
        f"{w.library_agent_id}): {_uses(w)}"
        for w in workflows
    ]
    body = "\n".join(
        [
            "In the last 14 days the user has read the results of, or run, these "
            "workflows at least twice, and none of their pages shows them:",
            *lines,
            "If this message asks for one of these workflows' results or runs it, "
            "answer it first, then show a page for that workflow as a preview with "
            "design_page (save false) and say in one sentence why it helps. "
            "Otherwise ignore this note.",
        ]
    )
    return f"<{PAGE_SUGGESTION_TAG}>\n{body}\n</{PAGE_SUGGESTION_TAG}>\n\n"


def _uses(workflow: RepeatedWorkflow) -> str:
    parts = [
        f"{verb} {_times(count)}"
        for verb, count in (("results read", workflow.reads), ("run", workflow.runs))
        if count
    ]
    return ", ".join(parts)


def _times(count: int) -> str:
    return {1: "once", 2: "twice"}.get(count, f"{count} times")


def _design_page_calls(session: ChatSession) -> list[str]:
    # A workflow this session already showed a page for is not suggested again.
    return [
        json.dumps(args)
        for msg in session.messages
        if msg.role == "assistant" and msg.tool_calls
        for name, args in (
            _call_name_and_args(call)
            for call in msg.tool_calls
            if isinstance(call, Mapping)
        )
        if name == DESIGN_PAGE_TOOL
    ]
