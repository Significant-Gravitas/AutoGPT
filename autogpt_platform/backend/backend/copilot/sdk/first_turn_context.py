"""A new chat's first-message context, read beside the turn's setup, and
read again for a conversation that has lost it.

A session's first user message carries three blocks the SDK engine reads
from other services: the session block (the session's pending follow-ups,
``build_session_context``), the skills index (``skills_context_block``) and
the expert or team blocks (``first_message_expert_context``). They need only
the turn's ids, not anything setup produces, so they start before the setup
gather and the first turn awaits them where it builds its message, instead of
reading them one after another once setup has finished.

The CLI's compaction replaces that message with a summary, and the blocks go
with it for the rest of the turn and every turn that resumes the session.
``context_after_compaction`` rebuilds them from the same builders for the
``SessionStart`` hook to hand back (``after_compaction.py``).
"""

import asyncio
import logging
from collections.abc import Collection, Coroutine
from typing import Any

from backend.copilot.context_blocks import ContextBlock
from backend.copilot.expert_kickoff import is_expert_kickoff_turn
from backend.copilot.expert_reach import own_team_only
from backend.copilot.model import ChatSession
from backend.copilot.service import (
    fetch_business_understanding,
    first_message_expert_context,
    first_turn_context_blocks,
)
from backend.copilot.tools.session_context import build_session_context
from backend.copilot.tools.skills import skills_context_block

from .after_compaction import fit_after_compaction

logger = logging.getLogger(__name__)

# Leads the blocks the ``SessionStart`` hook hands back after a compaction, so
# the model reads them as the first message's blocks, not as something new.
AFTER_COMPACTION_LEAD = (
    "The conversation was just compacted, and the summary does not carry the "
    "server-injected blocks from the start of its first user message. Here "
    "they are again, rebuilt now, so they show the current state; treat "
    "them as that message's blocks:"
    "\n\n"
)


class FirstTurnContext:
    """The three reads, started; ``results`` awaits them, ``close`` stops
    whatever a turn that ends early never awaited."""

    def __init__(
        self,
        session_ctx: Coroutine[Any, Any, str] | None,
        skills: Coroutine[Any, Any, ContextBlock | None],
        expert: Coroutine[Any, Any, list[ContextBlock]],
    ) -> None:
        self._session_ctx = (
            asyncio.create_task(session_ctx) if session_ctx is not None else None
        )
        self._skills = asyncio.create_task(skills)
        self._expert = asyncio.create_task(expert)

    async def results(
        self,
    ) -> tuple[str, ContextBlock | None, list[ContextBlock]]:
        """Await the blocks in their original order. Skills failures leave no
        index; the session and expert builders handle their own fallbacks."""
        session_ctx = await self._session_ctx if self._session_ctx is not None else ""
        try:
            skills = await self._skills
        except Exception:
            logger.exception(
                "[skills] failed to build skills_ctx — proceeding without it"
            )
            skills = None
        return session_ctx, skills, await self._expert

    def close(self) -> None:
        """Cancel the reads without waiting for them, so it adds no await to
        the turn's cleanup, where a second cancellation could cut the rest
        of it short."""
        for task in (self._session_ctx, self._skills, self._expert):
            if task is not None:
                # cancel() also suppresses asyncio's unretrieved-exception
                # report for a task that finished before cleanup.
                task.cancel()


async def context_after_compaction(
    session: ChatSession,
    user_id: str | None,
    *,
    env_ctx: str,
    hidden_tools: Collection[str],
    log_prefix: str,
) -> list[str]:
    """What the ``SessionStart`` hook hands the model after the CLI compacts.

    The parts one hook callback each delivers, every one within the CLI's
    hook-output cap (``fit_after_compaction``); ``[]`` when there is nothing
    to re-send or the rebuild fails, and the turn goes on without them.
    ``env_ctx`` is the turn's ``<env_context>`` body; ``hidden_tools`` are
    the tools the turn does not offer, so no shortened block points at one.
    """
    try:
        blocks = await rebuild_first_turn_context(session, user_id, env_ctx=env_ctx)
    except Exception:
        logger.exception(
            "%s Could not rebuild the first-turn context after compaction — "
            "going on without it",
            log_prefix,
        )
        return []
    fitted = fit_after_compaction(
        AFTER_COMPACTION_LEAD, blocks, hidden_tools=hidden_tools
    )
    if fitted.dropped or fitted.shortened:
        logger.warning(
            "%s First-turn context re-sent after compaction was cut to fit the"
            " CLI hook-output cap: %d of %d chars in %d parts; dropped=%s,"
            " shortened=%s",
            log_prefix,
            fitted.delivered_chars,
            fitted.rebuilt_chars,
            len(fitted.parts),
            fitted.dropped,
            fitted.shortened,
        )
    else:
        logger.info(
            "%s Re-sending the first-turn context after compaction: %d chars in"
            " %d parts",
            log_prefix,
            fitted.delivered_chars,
            len(fitted.parts),
        )
    return fitted.parts


async def rebuild_first_turn_context(
    session: ChatSession, user_id: str | None, *, env_ctx: str
) -> list[ContextBlock]:
    """The first user message's blocks again, from the builders the first
    turn used: skills index, expert or team blocks, follow-ups, working
    directory, the company's text and user context. Graphiti memory is not
    among them: it was never on that message, and the next turn's own refresh
    brings it back.

    The kickoff check reads the turn being served, as the first turn's did.
    A compaction during a hire's kickoff turn gets the kickoff's narrower
    blocks; one on any later turn gets the full set, with the user context
    and the teammates, which suits the conversation that has begun by then.
    """
    reads = FirstTurnContext(
        (
            # The follow-ups set in the chat's own scope, as on the first turn.
            build_session_context(
                session_id=session.session_id,
                user_id=user_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                expert_id=session.expert_id,
            )
            if user_id
            else None
        ),
        skills_context_block(user_id, expert_id=session.expert_id),
        first_message_expert_context(
            user_id,
            session.expert_id,
            session.messages,
            organization_id=session.organization_id,
            team_id=session.team_id,
            others_read=own_team_only(session),
        ),
    )
    try:
        understanding = await fetch_business_understanding(
            None if session.metadata.team_expert else user_id
        )
        session_ctx, skills, expert_blocks = await reads.results()
    finally:
        reads.close()
    return await first_turn_context_blocks(
        understanding,
        kickoff_turn=is_expert_kickoff_turn(session),
        user_id=user_id,
        expert_blocks=expert_blocks,
        # The plan the user context names is the one that applies in the
        # chat's organization, as on the first turn.
        organization_id=session.organization_id,
        company_organization_id=session.company_organization_id,
        skills=skills,
        session_ctx=session_ctx,
        env_ctx=env_ctx,
    )
