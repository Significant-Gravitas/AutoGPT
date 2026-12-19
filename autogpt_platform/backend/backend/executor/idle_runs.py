"""The scheduler's idle sweep: start an expert's idle instructions when due.

Every minute the sweep asks the database which idle instructions are due
(``idle_instructions.is_due``) and starts each as one unattended turn in a fresh
chat of its expert, so the owner finds what it did in an ordinary chat.

Before a run starts, in order:

1. the expert's spend gate (``enforce_expert_run_budget``): archived, paused, or
   over its weekly budget means no run, and the reason is written on the row;
2. the owner's own usage and plan (``turn_refusal``);
3. a compare-and-set claim on the row, so overlapping sweeps start one run.

A refused run puts ``lastRunAt`` back, so it does not start the cooldown.
Idle runs never get the scheduling tools: nobody watches them read a page that
might ask them to schedule more work.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Literal

from backend.api.features.experts import scheduling as experts_scheduling
from backend.api.features.experts.idle_instructions import (
    SKIP_BUDGET,
    SKIP_BUSY,
    SKIP_UNAVAILABLE,
    SKIP_USAGE,
    DueIdleInstruction,
    idle_turn_message,
)
from backend.copilot import stream_registry
from backend.copilot.active_turns import ConcurrentTurnLimitError, SessionNotIdle
from backend.copilot.executor.utils import ScheduledTurnOrigin, schedule_turn
from backend.copilot.model import create_chat_session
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

IdleRunOutcome = Literal["started", "skipped", "lost_claim", "failed"]


def idle_turn_permissions() -> CopilotPermissions:
    """The filter an idle turn runs under.

    The owner wrote the instruction themselves, so it keeps the reach their own
    chat has (it may run an installed workflow), minus the tools that schedule
    more standing work.
    """
    return CopilotPermissions(tools=sorted(routine_disabled_tools(granted=True)))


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
        await db.record_idle_skip(due.id, due.observed_last_run_at, reason)
        return "skipped"

    try:
        await _enforce_expert_run_budget(due.user_id, due.expert_id)
    except ExpertRunPausedError as e:
        logger.info(
            f"Idle run for expert {due.expert_id[:12]} not started: {e}",
        )
        # Archived and paused experts are filtered out before this point, so
        # what is left here is the budget, or an expert that just went away.
        return await skip(SKIP_BUDGET if "budget" in str(e) else SKIP_UNAVAILABLE)

    llm_auth_provider, llm_credential_id = await resolve_default_chat_route(due.user_id)
    refusal = await turn_refusal(due.user_id, llm_auth_provider)
    if refusal is not None:
        logger.info(
            f"Idle run for expert {due.expert_id[:12]} not started: "
            f"owner {refusal.reason}"
        )
        return await skip(SKIP_USAGE)

    if await _live_turn_running(due):
        return await skip(SKIP_BUSY)

    if not await db.claim_idle_instruction(due.id, due.observed_last_run_at, now):
        return "lost_claim"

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
            return await skip(SKIP_UNAVAILABLE)
        await db.record_idle_run_session(due.id, session.session_id)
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
            permissions=idle_turn_permissions(),
            scheduled=ScheduledTurnOrigin(schedule_id=f"idle-{due.id}"),
        )
    except (ConcurrentTurnLimitError, SessionNotIdle):
        return await skip(SKIP_BUSY)
    except (ExpertPrivateTenancyNotFoundError, ExpertNotFoundError):
        return await skip(SKIP_UNAVAILABLE)
    except Exception:
        logger.warning(
            f"Idle run for expert {due.expert_id[:12]} failed to start",
            exc_info=True,
        )
        await db.record_idle_skip(
            due.id, due.observed_last_run_at, "The run could not start."
        )
        return "failed"
    logger.info(
        f"Started idle run for expert {due.expert_id[:12]} "
        f"(instruction {due.id[:12]}) in chat {session.session_id[:12]}"
    )
    return "started"


async def run_idle_sweep(now: datetime | None = None) -> dict[str, int]:
    """One pass: start every idle instruction that is due. One failing row
    never stops the rest. Returns how many ended each way."""
    now = now or datetime.now(timezone.utc)
    counts: dict[str, int] = {}
    due_rows = await experts_db().list_due_idle_instructions(now)
    for due in due_rows:
        try:
            outcome = await start_idle_run(due, now=now)
        except Exception:
            logger.warning(
                f"Idle instruction {due.id[:12]} failed during the sweep",
                exc_info=True,
            )
            outcome = "failed"
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts
