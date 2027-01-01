"""The scheduler's idle sweep: start an expert's idle instructions when due.

Every minute the sweep asks the database which idle instructions are due
(``idle_instructions.is_due``) and starts each as one unattended turn in a fresh
chat of its expert, so the owner finds what it did in an ordinary chat.

Before a run starts, in order:

1. the expert's spend gate (``enforce_expert_run_budget``): archived, paused, or
   over its weekly budget means no run, and the reason is written on the row;
2. the owner's own usage and plan (``turn_refusal``);
3. a compare-and-set claim on the row, so overlapping sweeps start one run.

A refused run puts ``lastRunAt`` back (only if the row still carries this
sweep's claim), so it does not start the cooldown. A run whose publication is
unconfirmed keeps its claim: the turn may be running, and a second one in the
same quiet spell is worse than a missed one.
Idle runs never get the scheduling tools: nobody watches them read a page that
might ask them to schedule more work.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from time import monotonic
from typing import Literal

from backend.api.features.experts import scheduling as experts_scheduling
from backend.api.features.experts.idle_admit_lock import (
    IdleDueSnapshot,
    reset_idle_due_snapshot,
    set_idle_due_snapshot,
)
from backend.api.features.experts.idle_instructions import (
    SKIP_BUDGET,
    SKIP_BUSY,
    SKIP_ORGANIZATION,
    SKIP_UNAVAILABLE,
    SKIP_UNCHECKED,
    SKIP_USAGE,
    DueIdleInstruction,
    idle_turn_message,
)
from backend.api.org_rollout import background_start_refusal
from backend.copilot import stream_registry
from backend.copilot.active_turns import ConcurrentTurnLimitError, SessionNotIdle
from backend.copilot.executor.utils import (
    IDLE_SCHEDULE_PREFIX,
    ScheduledTurnOrigin,
    TurnPublishUnconfirmed,
    schedule_turn,
)
from backend.copilot.model import create_chat_session, delete_chat_session
from backend.copilot.permissions import CopilotPermissions, routine_disabled_tools
from backend.copilot.transports import resolve_default_chat_route
from backend.copilot.turn_queue import turn_refusal
from backend.data.db import prisma
from backend.data.db_accessors import experts_db
from backend.util.clients import get_database_manager_async_client
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
    ExpertRunPausedError,
)

logger = logging.getLogger(__name__)

IdleRunOutcome = Literal["started", "unconfirmed", "skipped", "lost_claim", "failed"]

# Where the next sweep resumes, when the last one ran out of time part-way
# through the instructions. Process-local, like the sweep itself.
_resume_after_id: str | None = None

# How long a sweep reads due instructions before it stops asking for more.
_LISTING_SECONDS = 35


def idle_turn_permissions(*, granted: bool) -> CopilotPermissions:
    """The filter an idle turn runs under.

    *granted* is the owner's answer to "may idle runs use my connected
    services", off until they say so: nobody watches an idle run read a page or
    an inbox. No idle run gets the tools that schedule more standing work.
    """
    return CopilotPermissions(tools=sorted(routine_disabled_tools(granted=granted)))


async def _enforce_expert_run_budget(user_id: str, expert_id: str) -> None:
    """The expert's spend gate, in process when the database is connected and
    over the database manager otherwise (the scheduler's case)."""
    if prisma.is_connected():
        await experts_scheduling.enforce_expert_run_budget(user_id, expert_id)
    else:
        await get_database_manager_async_client().enforce_expert_run_budget(
            user_id, expert_id
        )


async def _live_turn_running(due: DueIdleInstruction) -> bool:
    """Whether a turn is really still going in a chat that looks stale.

    A chat quiet for hours can be a long command (a test suite) still running,
    or a turn that was lost. The turn registry knows which: a live turn keeps
    its entry fresh. If it cannot be asked, assume the turn is live.
    """
    for session_id in due.stale_in_flight_session_ids:
        try:
            active = await stream_registry.get_session(session_id)
        except Exception:
            logger.warning(
                f"Idle run for expert {due.expert_id[:12]}: could not check "
                f"chat {session_id[:12]}, treating it as busy",
                exc_info=True,
            )
            return True
        if active is not None and active.status == "running":
            return True
    return False


async def start_idle_run(
    due: DueIdleInstruction, *, now: datetime | None = None
) -> IdleRunOutcome:
    now = now or datetime.now(timezone.utc)
    db = experts_db()

    async def skip(reason: str) -> IdleRunOutcome:
        """A refusal before the claim: only the reason is written."""
        await db.record_idle_skip(due.id, reason)
        return "skipped"

    async def release(reason: str) -> None:
        """A refusal after the claim: hand it back, unless it is no longer ours."""
        await db.release_idle_claim(due.id, now, due.observed_last_run_at, reason)

    try:
        await _enforce_expert_run_budget(due.user_id, due.expert_id)
    except ExpertRunPausedError as e:
        logger.info(
            f"Idle run for expert {due.expert_id[:12]} not started: {e}",
        )
        # Archived and paused experts are filtered out before this point, so
        # what is left here is the budget, or an expert that just went away.
        return await skip(SKIP_BUDGET if e.spend_limit else SKIP_UNAVAILABLE)

    if due.organization_id is not None:
        # As a routine's turn does when it fires: organizations switched off
        # for the owner, or their access gone, stop it starting there.
        try:
            scope_refusal = await background_start_refusal(
                due.user_id, due.organization_id, due.team_id
            )
        except Exception:
            logger.warning(
                f"Idle run for expert {due.expert_id[:12]}: could not read the "
                "organization's rollout, not starting",
                exc_info=True,
            )
            return await skip(SKIP_UNCHECKED)
        if scope_refusal == "off":
            return await skip(SKIP_ORGANIZATION)
        if scope_refusal is not None:
            return await skip(SKIP_UNCHECKED)

    llm_auth_provider, llm_credential_id = await resolve_default_chat_route(
        due.user_id, organization_id=due.organization_id
    )
    check = await turn_refusal(due.user_id, llm_auth_provider, due.organization_id)
    refusal = check.refusal
    if refusal is not None:
        logger.info(
            f"Idle run for expert {due.expert_id[:12]} not started: "
            f"owner {refusal.reason}"
        )
        return await skip(SKIP_USAGE)

    if await _live_turn_running(due):
        return await skip(SKIP_BUSY)

    # A turn can have started since the due list was read; look again now.
    if await db.expert_is_busy(due.user_id, due.expert_id, now=now):
        return await skip(SKIP_BUSY)

    claim = asyncio.ensure_future(
        db.claim_idle_instruction(
            due.id,
            due.observed_last_run_at,
            now,
            due.observed_updated_at,
            due.observed_workflow_id,
        )
    )
    try:
        claimed = await asyncio.shield(claim)
    except asyncio.CancelledError:
        # The claim RPC keeps running after the sweep is cancelled. Wait for
        # it, so the release sees whether the claim committed.
        await asyncio.gather(claim, return_exceptions=True)
        await _release_after_cancel(release, due)
        raise
    if not claimed:
        return "lost_claim"

    return await _dispatch_claimed_run(
        db,
        due,
        release,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
    )


async def _dispatch_claimed_run(
    db,
    due: DueIdleInstruction,
    release,
    *,
    llm_auth_provider,
    llm_credential_id,
) -> IdleRunOutcome:
    # Once the turn is being published, the claim is kept whatever happens.
    publishing = False
    session = None

    def mark_publishing() -> None:
        nonlocal publishing
        publishing = True

    try:
        session = await create_chat_session(
            due.user_id,
            dry_run=False,
            expert_id=due.expert_id,
            origin="automation",
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
        )
        if session.expert_id is None:
            # The expert went away between the checks and the chat: run
            # nothing in Otto's scope in its place.
            await _discard_unpublished_chat(session, due)
            await release(SKIP_UNAVAILABLE)
            return "skipped"
        await _schedule_idle_turn(due, session, mark_publishing)
    except asyncio.CancelledError:
        # The sweep's deadline. A claim whose turn was never published goes
        # back, so the run is tried again rather than lost.
        if not publishing:
            await _discard_unpublished_chat(session, due)
            await _release_after_cancel(release, due)
        raise
    except TurnPublishUnconfirmed:
        # The broker may hold the turn: keep the claim and the chat, so the
        # same quiet spell does not start a second run.
        logger.warning(
            f"Idle run for expert {due.expert_id[:12]}: publication unconfirmed, "
            "keeping the claim",
            exc_info=True,
        )
        await _remember_session(db, due, session)
        return "unconfirmed"
    except (ConcurrentTurnLimitError, SessionNotIdle):
        await _discard_unpublished_chat(session, due)
        await release(SKIP_BUSY)
        return "skipped"
    except (ExpertPrivateTenancyNotFoundError, ExpertNotFoundError):
        await _discard_unpublished_chat(session, due)
        await release(SKIP_UNAVAILABLE)
        return "skipped"
    except Exception:
        logger.warning(
            f"Idle run for expert {due.expert_id[:12]} failed to start",
            exc_info=True,
        )
        await _discard_unpublished_chat(session, due)
        await release("The run could not start.")
        return "failed"
    # The turn is on its way: from here nothing may take the claim back.
    await _remember_session(db, due, session)
    logger.info(
        f"Started idle run for expert {due.expert_id[:12]} "
        f"(instruction {due.id[:12]}) in chat {session.session_id[:12]}"
    )
    return "started"


async def _schedule_idle_turn(due: DueIdleInstruction, session, on_publishing) -> None:
    """Publish the idle turn while the due snapshot is visible to admission."""
    snapshot = set_idle_due_snapshot(
        IdleDueSnapshot(
            instruction_id=due.id,
            user_id=due.user_id,
            expert_id=due.expert_id,
            observed_last_run_at=due.observed_last_run_at,
        )
    )
    try:
        await schedule_turn(
            session_id=session.session_id,
            user_id=due.user_id,
            turn_id=str(uuid.uuid4()),
            message=idle_turn_message(
                idle_minutes=due.idle_minutes,
                prompt=due.prompt,
                workflow_name=due.workflow_name,
                workflow_library_agent_id=due.workflow_library_agent_id,
            ),
            is_user_message=True,
            tool_call_id="idle_instructions",
            tool_name="idle_instructions",
            unattended=True,
            organization_id=session.organization_id,
            team_id=session.team_id,
            llm_auth_provider=session.metadata.llm_auth_provider,
            llm_credential_id=session.metadata.llm_credential_id,
            permissions=idle_turn_permissions(granted=due.use_connected_services),
            scheduled=ScheduledTurnOrigin(
                schedule_id=f"{IDLE_SCHEDULE_PREFIX}{due.id}"
            ),
            expert_id=due.expert_id,
            refuse_if_expert_busy=True,
            on_publishing=on_publishing,
        )
    finally:
        reset_idle_due_snapshot(snapshot)


async def _discard_unpublished_chat(session, due: DueIdleInstruction) -> None:
    """Drop a chat that never received a turn, so it is not later activity."""
    if session is None:
        return
    try:
        await delete_chat_session(session.session_id, due.user_id)
    except Exception:
        logger.warning(
            f"Idle run for expert {due.expert_id[:12]}: could not delete chat "
            f"{session.session_id[:12]}",
            exc_info=True,
        )


async def _remember_session(db, due: DueIdleInstruction, session) -> None:
    """Link the owner's view to the chat the run started in. The run is already
    dispatched, so a failure here is logged and nothing more."""
    if session is None:
        return
    try:
        await db.record_idle_run_session(due.id, session.session_id)
    except Exception:
        logger.warning(
            f"Idle run for expert {due.expert_id[:12]}: could not record chat "
            f"{session.session_id[:12]}",
            exc_info=True,
        )


async def _release_after_cancel(release, due: DueIdleInstruction) -> None:
    try:
        await asyncio.shield(release("The sweep ran out of time."))
    except Exception:
        logger.warning(
            f"Idle instruction {due.id[:12]}: could not release the claim after "
            "a cancelled sweep",
            exc_info=True,
        )


async def run_idle_sweep(now: datetime | None = None) -> dict[str, int]:
    """One pass: start every idle instruction that is due. One failing row
    never stops the rest. Returns how many ended each way.

    The instructions are read a few pages at a time and each page is run before
    the next is read. If the scheduler's deadline stops the pass part-way, the
    next one resumes after the last page read, so rows past the front of the
    table are still reached."""
    global _resume_after_id
    now = now or datetime.now(timezone.utc)
    counts: dict[str, int] = {}
    # Stop listing well before the scheduler's 55-second cancel, so there is
    # time left to start what was found and to move the cursor past it.
    deadline = monotonic() + _LISTING_SECONDS
    while True:
        page = await experts_db().list_due_idle_instructions(
            now, _resume_after_id, budget_seconds=max(0.0, deadline - monotonic())
        )
        for due in page.due:
            try:
                outcome = await start_idle_run(due, now=now)
            except Exception:
                logger.warning(
                    f"Idle instruction {due.id[:12]} failed during the sweep",
                    exc_info=True,
                )
                outcome = "failed"
            counts[outcome] = counts.get(outcome, 0) + 1
            # A cancel during the next run leaves this one behind the cursor.
            _resume_after_id = due.id
        # Moved once the page has been run, including rows that were not due.
        _resume_after_id = page.next_after_id
        if page.next_after_id is None:
            return counts
        if monotonic() >= deadline:
            return counts
