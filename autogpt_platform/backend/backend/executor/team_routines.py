"""Starts the runs of team experts' routines that are due, a few at a time.

The scheduler asks once a minute. Which are due, and what each needs first, is the
database manager's to say (`backend.api.features.experts.team_routine_runs`). Each run
gets a chat of its own and one turn in it, on the usage of whoever is responsible for
the routine, and that turn may do only what `backend.copilot.gate.unwatched` lets it.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from backend.api.features.experts.team_routine_runs import TeamRoutineRun
from backend.copilot.active_turns import ConcurrentTurnLimitError
from backend.copilot.executor.utils import ScheduledTurnOrigin
from backend.copilot.model import (
    ChatSession,
    create_chat_session,
    delete_chat_session,
)
from backend.copilot.scheduled_chats.notices import (
    plan_organization,
    post_notice,
    skip_notice,
)
from backend.copilot.scheduled_chats.run_log import finished_event
from backend.copilot.turn_queue import TurnRefusal, turn_refusal
from backend.util.clients import get_database_manager_async_client

if TYPE_CHECKING:
    from backend.data.db_manager import DatabaseManagerAsyncClient

logger = logging.getLogger(__name__)

# What is due beyond these starts with the next checks, longest due first.
MOST_AT_ONCE = 20
_START_TIMEOUT_SECONDS = 20


async def start_due_team_routines() -> None:
    db = get_database_manager_async_client()
    for routine_id in await db.claim_due_team_routines(MOST_AT_ONCE):
        try:
            async with asyncio.timeout(_START_TIMEOUT_SECONDS):
                await _start(routine_id)
        except Exception:
            # The next one is another team's. This one has its next time already.
            logger.exception(
                f"Could not start routine #{routine_id} of a team's expert"
            )


async def _start(routine_id: str) -> None:
    db = get_database_manager_async_client()
    run = (await db.team_routine_to_run(routine_id)).run
    if run is None:
        return
    # A team's expert thinks with the platform's model, whatever its person signed in to.
    check = await turn_refusal(run.user_id, "platform", run.organization_id)
    if check.refusal is not None:
        await _skipped(run, check.refusal)
        return
    chat = await create_chat_session(
        run.user_id,
        dry_run=False,
        expert_id=run.expert_id,
        origin="automation",
        team_routine_id=run.routine_id,
        team_routine_connection_ids=run.connection_ids,
    )
    if not await db.start_team_routine_once(run.routine_id, run.run_at):
        await delete_chat_session(chat.session_id, run.user_id)
        return
    try:
        started = await _queue(db, run, chat)
    except ConcurrentTurnLimitError:
        # Its person's last free place went to another chat meanwhile. Nothing was queued.
        started = False
    if not started:
        logger.warning(f"Routine #{routine_id} didn't start: its turn was refused")
        await db.team_routine_not_started(routine_id, run.run_at)
        # Nothing was said in it, so the team has nothing to read there.
        await delete_chat_session(chat.session_id, run.user_id)


async def _queue(
    db: "DatabaseManagerAsyncClient", run: TeamRoutineRun, chat: ChatSession
) -> bool:
    """False when its person may no longer work there."""
    return await db.schedule_turn_if_live(
        session_id=chat.session_id,
        user_id=run.user_id,
        turn_id=str(uuid.uuid4()),
        message=run.prompt,
        # The chat is new and takes nobody's message, so this one stands for none.
        is_user_message=True,
        tool_call_id="team_routine",
        tool_name="team_routine",
        unattended=True,
        organization_id=chat.organization_id,
        team_id=chat.team_id,
        llm_auth_provider="platform",
        llm_credential_id=None,
        scheduled=ScheduledTurnOrigin(
            routine_id=run.routine_id,
            team_expert_id=run.expert_id,
            last_result=run.last_result,
        ),
    )


async def _skipped(run: TeamRoutineRun, refusal: TurnRefusal) -> None:
    """Keep that it didn't run, and tell whoever is responsible why."""
    logger.info(f"Routine #{run.routine_id} is skipped: its person {refusal.reason}")
    if refusal.transient:
        why = "something went wrong on our side."
    elif refusal.kind == "usage":
        why = "the usage it runs on was used up."
    else:
        why = "the plan it runs on doesn't allow it now."
    await get_database_manager_async_client().create_activity_event(
        run.user_id,
        finished_event(
            routine_id=run.routine_id,
            team_expert_id=run.expert_id,
            turn_id=str(uuid.uuid4()),
            session_id=None,
            title=run.title,
            status="failed",
            reason=f"It didn't run: {why}",
        ),
    )
    if refusal.transient:
        return
    notice = skip_notice(
        refusal,
        title=run.title,
        now=datetime.now(UTC),
        run="recurring" if run.repeats else "dropped",
        organization=await plan_organization(refusal, run.organization_id),
    )
    if notice is not None:
        # Into a chat of theirs in the organization, one for each reset: the expert's
        # may be a run's, which nobody looks for a note in.
        await post_notice(
            notice,
            user_id=run.user_id,
            schedule_key=run.routine_id,
            title=run.title,
            session_id=None,
            expert_id=None,
            organization_id=run.organization_id,
            team_id=run.team_id,
        )
    if not run.repeats:
        # Its person has been told that it was left out, so it isn't tried again.
        await get_database_manager_async_client().give_up_team_routine(
            run.routine_id, run.run_at
        )
