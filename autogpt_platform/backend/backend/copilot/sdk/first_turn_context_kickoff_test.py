"""A compaction on a hire's kickoff turn re-sends only the kickoff's blocks.

The first message of a hire's kickoff turn carries no ``<user_context>`` and
no teammates roster (``<team_context>``): ``first_turn_context_blocks``
(``kickoff_turn``) leaves out one and ``first_message_expert_context``
(``include_teammates``) the other. The re-send after a compaction rebuilds
that message for the turn being served, so on the kickoff turn it leaves both
out too, and on any later turn it brings both back. This runs the real
rebuild and fit and patches only the reads, so either flag going wrong fails
it.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.context_blocks import ContextBlock
from backend.copilot.expert_kickoff import expert_kickoff_metadata
from backend.copilot.model import ChatMessage, ChatSession

from .first_turn_context import context_after_compaction

_EXPERT = "expert-1"
_READS = "backend.copilot.sdk.first_turn_context"
_TAGS = ("expert_workflows", "team_context", "user_context")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later_turn, resent",
    [
        (False, {"expert_workflows"}),
        (True, {"expert_workflows", "team_context", "user_context"}),
    ],
    ids=["kickoff", "a later turn"],
)
async def test_the_resend_matches_the_turn_it_serves(
    later_turn: bool, resent: set[str]
):
    session = ChatSession.new("u1", dry_run=False, expert_id=_EXPERT)
    session.messages.append(
        ChatMessage(
            role="user",
            content="Get started.",
            metadata=expert_kickoff_metadata(_EXPERT),
        )
    )
    if later_turn:
        session.messages += [
            ChatMessage(role="assistant", content="Hello, I'm on it."),
            ChatMessage(role="user", content="Now the weekly report."),
        ]

    with (
        patch(f"{_READS}.build_session_context", AsyncMock(return_value="")),
        patch(f"{_READS}.skills_context_block", AsyncMock(return_value=None)),
        patch(
            f"{_READS}.fetch_business_understanding",
            AsyncMock(return_value=MagicMock()),
        ),
        patch("backend.copilot.service.build_expert_context", _expert_context),
        patch(
            "backend.copilot.service.format_understanding_for_prompt",
            return_value="Industry: retail",
        ),
        patch(
            "backend.copilot.rate_limit.get_user_tier",
            AsyncMock(return_value=MagicMock(value="PRO")),
        ),
    ):
        parts = await context_after_compaction(
            session,
            "u1",
            env_ctx="",
            hidden_tools=frozenset(),
            log_prefix="[test]",
        )

    sent = "".join(parts)
    assert {tag for tag in _TAGS if f"<{tag}>" in sent} == resent


async def _expert_context(
    user_id: str | None, expert_id: str | None, *, include_teammates: bool
) -> list[ContextBlock]:
    """The expert's workflows, and the roster only when asked for."""
    blocks = [ContextBlock(tag="expert_workflows", head="Weekly report workflow")]
    if include_teammates:
        blocks.append(ContextBlock(tag="team_context", head="Teammate: Ada"))
    return blocks
