"""Recover accepted work and wake the chat once to carry on with the result."""

import logging
from collections.abc import Awaitable
from datetime import UTC, datetime, timedelta
from typing import cast

from backend.api.org_rollout import (
    RefusalReason,
    background_start_refusal,
    count_refused_background_start,
)
from backend.copilot import stream_registry
from backend.copilot.active_turns import ORPHAN_RUNNING_RESET_SECONDS
from backend.copilot.background_task import (
    BACKGROUND_NOTICE_KEY,
    BackgroundTask,
    task_metadata,
)
from backend.copilot.executor.utils import enqueue_cancel_task, get_session_lock_key
from backend.copilot.model import (
    ChatSessionInfo,
    _get_session_lock,
    invalidate_session_cache,
)
from backend.copilot.tree import TurnEnvelope, keep_tree_alive
from backend.copilot.turn_queue import cancel_queued_turn, dispatch_next_for_user
from backend.data.acting_for import acting_for
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    background_task_db,
    chat_db,
    credit_db,
)
from backend.data.redis_client import get_redis_async
from backend.data.user import is_user_refused

logger = logging.getLogger(__name__)

# The follow-ups the organization rollout is refusing now, by task id, and
# why, so each refusal is counted and logged once per reason, not on every
# sweep it waits through. Kept in this process, oldest first: one let through
# is forgotten, and past the bound the oldest goes (a restart, or one dropped,
# is counted again when next refused).
_REFUSED_FOLLOWUPS_KEPT = 10_000
_refused_followups: dict[str, RefusalReason] = {}

# How long a follow-up the organization rollout refused is left out of the
# sweep before it is asked again (`defer_background_followup`), so refused
# ones leave the sweep's batch to follow-ups that may go now: an hour for an
# answer that holds until someone changes it, as a held one-shot turn checks
# again hourly, and a minute for one that couldn't be had just then.
_ASK_AGAIN_AFTER: dict[RefusalReason, timedelta] = {
    "off": timedelta(hours=1),
    "flag_unconfigured": timedelta(hours=1),
    "flag_unanswered": timedelta(minutes=1),
    "unreadable": timedelta(minutes=1),
}


async def reconcile_background_subtasks() -> None:
    tasks = await background_task_db().list_background_tasks()
    for task in tasks:
        try:
            await _reconcile(task)
        except Exception:
            logger.exception(f"Background subtask recovery failed for {task.id}")


async def cancel_background_subtasks(
    user_id: str,
    session_id: str,
    launch_turn_id: str | None = None,
) -> None:
    try:
        tasks = await background_task_db().cancel_background_tasks(
            user_id, session_id, launch_turn_id
        )
    except Exception:
        logger.exception(f"Could not persist background cancellation for {session_id}")
        return
    await stop_cancelled_subtasks(tasks)


async def stop_cancelled_subtasks(tasks: list[BackgroundTask]) -> None:
    """Stop the children of handoffs just recorded as cancelled, and refresh
    their chats."""
    for task in tasks:
        await _stop_child(task)
        await invalidate_session_cache(task.child_session_id)


async def cancel_orphaned_background_subtasks(
    user_id: str, session_id: str, expected_updated_at: datetime
) -> bool:
    tasks = await background_task_db().cancel_orphaned_background_tasks(
        user_id, session_id, expected_updated_at
    )
    if tasks is None:
        return False
    await stop_cancelled_subtasks(tasks)
    await invalidate_session_cache(session_id)
    return True


async def _reconcile(task: BackgroundTask) -> None:
    if await is_user_refused(task.user_id):
        # Closed (or banned): nothing it started carries on, now or after the
        # owner keeps the account, as closing promises. The child is stopped
        # and its follow-up suppressed for good instead of left queued.
        await _stop_child(task)
        await background_task_db().suppress_background_followup(task.id, task.user_id)
        return
    status = await chat_db().get_chat_session_status(task.child_session_id)
    if task.wake_suppressed:
        await _stop_child(task)
        if await chat_db().get_chat_session_status(task.child_session_id) == "idle":
            await background_task_db().suppress_background_followup(
                task.id, task.user_id
            )
        return
    # Open work keeps its tree, and the counts the tree holds, from expiring.
    await keep_tree_alive(task.context.child_envelope)
    if task.outcome is None:
        settled = await _settle_child(task, status)
        if settled is None:
            return
        task = settled
    if task.outcome in ("cancelled", "timed_out"):
        await _stop_child(task)
    if task.followup_state == "queued":
        await _recover_followup(task)
    elif task.followup_state == "waiting":
        # Read once, for the gate and the delivery alike.
        chat = await chat_db().get_chat_session_metadata(task.parent_session_id)
        if await _organizations_allow(task, chat):
            await _deliver(task, chat)


async def _organizations_allow(
    task: BackgroundTask, chat: ChatSessionInfo | None
) -> bool:
    """Whether a follow-up may start in its chat's scope, where it runs: the
    answer a signed-in request there gets (`background_start_refusal`). A
    refused one stays waiting, left out of the sweep until it is asked again
    (`_ASK_AGAIN_AFTER`), so it is delivered once its owner may start work
    there again. So does one whose answer couldn't be read ("unreadable"),
    as a scheduled turn's does. It waits with no bound, unlike a held
    one-shot's 90 days: it is the end of work already done, its subtask's
    tree open meanwhile, and it goes only as its chat or owner does. A
    follow-up already queued or running carries on. A chat that names no
    scope is its owner's own, and one that is gone is left to the delivery,
    which stops at it."""
    if chat is None or chat.organization_id is None:
        return True
    unread: Exception | None = None
    refusal: RefusalReason | None
    try:
        refusal = await background_start_refusal(
            task.user_id, chat.organization_id, chat.team_id
        )
    except Exception as e:
        refusal, unread = "unreadable", e
    if refusal is None:
        _refused_followups.pop(task.id, None)
        return True
    if _refused_followups.get(task.id) != refusal:
        _refused_followups.pop(task.id, None)
        _refused_followups[task.id] = refusal
        if len(_refused_followups) > _REFUSED_FOLLOWUPS_KEPT:
            del _refused_followups[next(iter(_refused_followups))]
        count_refused_background_start("otto_followup", refusal)
        where = f"{chat.organization_id}/{chat.team_id}"
        if unread is not None:
            logger.warning(
                f"Follow-up of background subtask {task.id} waits: could not "
                f"read whether its owner may start work in {where}",
                exc_info=unread,
            )
        else:
            logger.info(
                f"Follow-up of background subtask {task.id} waits: the "
                f"organization rollout refused it for its owner in {where} "
                f"({refusal})"
            )
    await _ask_again_later(task, refusal)
    return False


async def _ask_again_later(task: BackgroundTask, refusal: RefusalReason) -> None:
    """Leave a refused follow-up out of the sweep until it is worth asking
    again (`_ASK_AGAIN_AFTER`). Best effort: a write that fails leaves it in
    the sweep, asked each time until one succeeds."""
    # Outside the `try`: a reason with no wait of its own fails loudly rather
    # than leaving every follow-up it refuses in the sweep.
    seconds = _ASK_AGAIN_AFTER[refusal].total_seconds()
    try:
        await background_task_db().defer_background_followup(
            task.id, task.user_id, seconds
        )
    except Exception:
        logger.debug(
            f"Could not put off the follow-up of background subtask {task.id}",
            exc_info=True,
        )


async def _settle_child(
    task: BackgroundTask, status: str | None
) -> BackgroundTask | None:
    """Record how a child without a recorded outcome ended, from what its
    chat and stream show, and return the refreshed record; None while the
    child is still queued or running, or once its record is gone."""
    if status == "idle" and await background_task_db().has_open_handoffs(
        task.user_id, task.child_session_id
    ):
        # The child handed work off itself: its record waits for the last of
        # that work to come back to it, and its chat carries on meanwhile.
        await dispatch_next_for_user(task.user_id)
        return None
    completion = (
        await stream_registry.get_session(task.child_session_id)
        if status == "idle" and task.started_at is not None
        else None
    )
    if completion and (
        completion.user_id,
        completion.turn_id,
        completion.status,
    ) == (task.user_id, task.child_turn_id, "completed"):
        await background_task_db().finish_background_turn(
            task.user_id, task.child_session_id, task.child_turn_id, None
        )
    elif status == "idle":
        # The chat went idle without the worker recording an outcome: the
        # turn was interrupted, so the parent carries on from that.
        await background_task_db().complete_background_task(
            task.id, task.user_id, "failed"
        )
    elif (
        status == "queued"
        and task.deadline is not None
        and datetime.now(UTC) >= task.deadline
    ):
        # Only a deadline the launching turn already had: a child still
        # queued past it would be refused at pickup, so close it here
        # instead of nudging the queue forever. Once promoted, the
        # worker's own clock bounds it.
        await background_task_db().complete_background_task(
            task.id, task.user_id, "timed_out"
        )
        await _stop_child(task)
    else:
        if status == "running" and task.started_at is not None:
            await _release_if_abandoned(task, task.child_session_id, task.child_turn_id)
        await dispatch_next_for_user(task.user_id)
        return None
    return await background_task_db().get_background_task(task.id, task.user_id)


async def _deliver(task: BackgroundTask, parent: ChatSessionInfo | None) -> None:
    """Queue the follow-up into its chat, *parent* as the sweep read it."""
    if parent is None:
        return
    # Queued as every queued turn is (``enqueue_turn``): checked first, then
    # in the call that queues it, acting for the owner in the chat's scope,
    # which the database manager checks as the scheduler's sweep writes
    # through it.
    # While its owner may not run work there, the continuation waits for the
    # next sweep. A chat whose scope no longer matches the task's is closed by
    # the enqueue below.
    if not await credit_db().has_live_resource_access(
        task.user_id, parent.organization_id, parent.team_id, "execute"
    ):
        return
    async with _get_session_lock(task.parent_session_id) as locked:
        if not locked:
            return
        status = await chat_db().get_chat_session_status(task.parent_session_id)
        if status != "idle":
            return
        envelope = continuation_envelope(task)
        metadata = task_metadata(task, "followup", envelope)
        metadata[BACKGROUND_NOTICE_KEY] = task.id
        metadata["display_content"] = (
            f"Background subtask {outcome_label(task)}. Otto is following up."
        )
        try:
            with acting_for(
                task.user_id, parent.organization_id, parent.team_id, "execute"
            ):
                queued = await background_task_db().enqueue_background_followup(
                    task.id, task.user_id, continuation_message(task), metadata
                )
        except LiveResourceAccessRevoked:
            # Refused in its call, its owner's access gone meanwhile or the
            # check unanswered (`LiveResourceAccessUnconfirmed`): it waits for
            # the next sweep, as above.
            return
    if queued in ("queued", "delivered"):
        await invalidate_session_cache(task.parent_session_id)
    if queued == "queued":
        await dispatch_next_for_user(task.user_id)


def outcome_label(task: BackgroundTask) -> str:
    return "timed out" if task.outcome == "timed_out" else task.outcome or "finished"


def continuation_envelope(task: BackgroundTask) -> TurnEnvelope:
    """The launching turn's own envelope: the chat carries on with the tools,
    spawn rights and spend ledger it had, and with no clock of its own."""
    return task.context.envelope


def continuation_message(task: BackgroundTask) -> str:
    """What wakes the chat. The subtask's output stays in its own chat and
    reaches the model as a tool result, as a foreground subtask's does."""
    return (
        f"Background subtask {outcome_label(task)}: "
        f"/copilot?sessionId={task.child_session_id}. Read what it produced with "
        f'get_sub_session_result(sub_session_id="{task.child_session_id}", '
        f'background_task_id="{task.id}") and '
        "carry on with the user's request from where you left off. If it did "
        "not complete, say so rather than claiming a result."
    )


async def _recover_followup(task: BackgroundTask) -> None:
    status = await chat_db().get_chat_session_status(task.parent_session_id)
    if status == "idle":
        # The turn may have answered and only failed to record that, so a
        # completion Redis still holds for the wake counts, as for a child.
        completion = (
            await stream_registry.get_session(task.parent_session_id)
            if task.followup_started_at is not None
            else None
        )
        delivered = completion is not None and (
            completion.user_id,
            completion.turn_id,
            completion.status,
        ) == (task.user_id, task.wake_id, "completed")
        await background_task_db().finish_background_turn(
            task.user_id,
            task.parent_session_id,
            task.wake_id,
            None if delivered else "Follow-up interrupted",
        )
        return
    if status == "running" and task.followup_started_at is not None:
        await _release_if_abandoned(task, task.parent_session_id, task.wake_id)
    await dispatch_next_for_user(task.user_id)


async def _release_if_abandoned(
    task: BackgroundTask, session_id: str, turn_id: str
) -> None:
    """A chat still running the task's turn with no live stream for it lost
    its worker. The chat routes apply this rule when the chat is read; the
    sweep applies it so a chat nobody has open recovers too, and the next
    pass records the interrupted outcome."""
    active, _ = await stream_registry.get_active_session(session_id, task.user_id)
    if active is not None and active.turn_id == turn_id:
        return
    redis = await get_redis_async()
    if await cast(Awaitable[int], redis.exists(get_session_lock_key(session_id))):
        # The worker refreshes the chat's lock while its turn runs, whatever
        # became of the stream metadata; only the lock's expiry says it died.
        return
    before = datetime.now(UTC) - timedelta(seconds=ORPHAN_RUNNING_RESET_SECONDS)
    if await background_task_db().release_abandoned_background_turn(
        task, session_id, turn_id, before
    ):
        await invalidate_session_cache(session_id)


async def _stop_child(task: BackgroundTask) -> None:
    if await cancel_queued_turn(
        user_id=task.user_id,
        session_id=task.child_session_id,
        expected_turn_id=task.child_turn_id,
    ):
        return
    active = await stream_registry.get_session(task.child_session_id)
    if active and active.status == "running" and active.turn_id == task.child_turn_id:
        await enqueue_cancel_task(task.child_session_id, task.child_turn_id)
