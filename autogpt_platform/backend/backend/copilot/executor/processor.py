"""CoPilot execution processor - per-worker execution logic.

This module contains the processor class that handles CoPilot session execution
in a thread-local context, following the graph executor pattern.
"""

import asyncio
import concurrent.futures
import contextlib
import functools
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Callable, cast

from autogpt_libs.auth.closed_accounts import ACCOUNT_CLOSED_DETAIL
from autogpt_libs.auth.dependencies import ACCOUNT_BANNED_DETAIL

from backend.api.features.experts.models import CheckedExpert
from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.copilot import after_turn, stream_registry
from backend.copilot.ai_spans import set_turn_span, trace_id_for
from backend.copilot.autopilot_mode import DEFAULT_MODE, is_looser_than_the_teams
from backend.copilot.background_execution import (
    background_timeout,
    claim_background_execution,
    finish_background_execution,
)
from backend.copilot.background_task import BACKGROUND_TIMEOUT_MESSAGE
from backend.copilot.baseline import stream_chat_completion_baseline
from backend.copilot.budget_gate import record_refusal, refusal_for
from backend.copilot.chats.sessions import A_ROUTINES_RUN
from backend.copilot.config import ChatConfig
from backend.copilot.context import set_current_turn_id, set_turn_unattended
from backend.copilot.credential_selection import set_turn_credential_pins
from backend.copilot.credit_billing import (
    CreditBilledTurn,
    bill_to_credits,
    credit_billing,
)
from backend.copilot.deferred_cancel import DeferredCancel
from backend.copilot.engine import resolve_use_sdk
from backend.copilot.expert_check import (
    checked_expert,
    forget_expert_checks,
    remember_expert_check,
    sharing_expert_checks,
)
from backend.copilot.expert_context import (
    EXPERT_SESSION_MISSING_MESSAGE,
    EXPERT_SESSION_TEMPORARY_MESSAGE,
    ExpertSessionUnavailableError,
    read_private_expert,
)
from backend.copilot.limit_tracking import (
    BlockedSurface,
    executor_turn_surface,
    set_turn_surface,
    track_turn_pause,
)
from backend.copilot.llm_attribution import (
    set_turn_impersonated,
    set_turn_origin,
    set_turn_trace_id,
    start_turn_prompt,
)
from backend.copilot.load_test import LoadTestEngine, load_test_engine
from backend.copilot.model import maybe_append_user_message
from backend.copilot.rate_limit import RateLimitUnavailable
from backend.copilot.reply_timing import describe_chat
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamStart,
    StreamStatus,
    StreamTurnPaused,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.dummy import stream_chat_completion_dummy
from backend.copilot.service import strip_user_context_tags
from backend.copilot.session_permissions import (
    is_unwatched_run,
    resolve_session_permissions,
)
from backend.copilot.stream_heartbeat import wrap_stream_with_heartbeat
from backend.copilot.tasks import whose
from backend.copilot.tasks.early import EarlyTaskStart
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tools.agent_browser import (
    browser_daemon_may_run,
    close_browser_daemon,
)
from backend.copilot.trial_cost_context import trial_cost_context
from backend.copilot.trial_reads import SharedTrialReads, trial_reads_shared
from backend.copilot.turn_pause import TurnPause, pause_from_part
from backend.copilot.turn_tracing import (
    MODEL_OUTPUT_CHUNKS,
    TurnTrace,
    turn_origin,
    turn_transaction,
)
from backend.copilot.unwatched_run import UnwatchedRun, running_unwatched
from backend.data.acting_for import acting_for, set_acting_for
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    credit_db,
    detached_context,
)
from backend.data.user import account_refusal
from backend.executor.cluster_lock import ClusterLock
from backend.integrations.codex.transport import CodexCredentialIntegrityError
from backend.integrations.credential_scope import acting_only_as, credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import team_expert_actor
from backend.integrations.microsoft_365_copilot.service import (
    stream_chat_completion_microsoft_365,
)
from backend.integrations.oauth.microsoft_recovery import MicrosoftAuthError
from backend.integrations.oauth.microsoft_services import (
    is_microsoft_365_copilot_credential,
)
from backend.notifications.push.live_activity_feed import LiveActivityFeed
from backend.util.background import spawn_background_task
from backend.util.decorator import error_logged
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
)
from backend.util.logging import TruncatedLogger, configure_logging
from backend.util.process import set_service_name
from backend.util.retry import func_retry
from backend.util.service import UNANSWERED_CALL_ERRORS
from backend.util.workspace_storage import shutdown_workspace_storage

from .scheduled_turn_alert import ScheduledTurnWatch
from .stopped_reply import StoppedReply
from .utils import CoPilotExecutionEntry, CoPilotLogMetadata

if TYPE_CHECKING:
    from backend.copilot.model import ChatSession
    from backend.copilot.tree import TurnEnvelope

# The error code a turn refused for a closed account is stored with.
ACCOUNT_CLOSED_CODE = "account_closed"

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[CoPilotExecutor]")


SHUTDOWN_ERROR_MESSAGE = (
    "The server running this turn shut down before it finished. Please retry."
)
# A platform turn whose allowance can't be read doesn't run unmetered.
RATE_LIMIT_UNAVAILABLE_CODE = "rate_limit_unavailable"
RATE_LIMIT_UNAVAILABLE_MESSAGE = (
    "Usage limits can't be checked right now, so this didn't start. "
    "Please try again in a moment."
)

# Max time execute() blocks after requesting async turn cancellation. The worker
# waits for normal cleanup so late stream writes do not race the manager, but it
# must still escape to the sync fail-close safety net if cleanup wedges.
_CANCEL_GRACE_SECONDS = 5.0

# How long to wait before logging again that a cancelled turn is still draining.
_CANCEL_DRAIN_LOG_INTERVAL_SECONDS = 1.0

# Max time the sync safety net itself spends on a single Redis CAS. Without
# this bound the whole point of ``sync_fail_close_session`` is defeated —
# ``mark_session_completed`` would hang on the same broken Redis that caused
# the original failure. On timeout we give up silently; worst case the
# session stays ``running`` until the stale-session watchdog reaps it, but
# at least the pool worker thread isn't blocked forever.
_FAIL_CLOSE_REDIS_TIMEOUT = 10.0
_CODEX_CREDENTIAL_ACQUIRE_TIMEOUT_SECONDS = 5.0
# A hire's setup runs after the hire returns (~25 s for 8 skills); its first
# turn waits this long for the skills and workflows the turn is built from.
EXPERT_SETUP_WAIT_SECONDS = 60.0
EXPERT_SETUP_POLL_SECONDS = 1.0


async def _guard_stream_with_live_access(
    stream: AsyncGenerator[StreamBaseResponse, None],
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    on_event: Callable[[StreamBaseResponse], None] | None = None,
) -> AsyncGenerator[StreamBaseResponse, None]:
    """*stream*'s events while the user may still run things in the session's
    workspace: checked before the first, then once a second, and stopped at
    the first check that says no. Checks, not held locks: a turn can wait on
    the model and its tools for minutes, and locks held that long would hold
    up membership changes.

    The stream acts for the user there (`set_acting_for`), its clean-up too: each
    write it makes on the database manager's list, its messages among them,
    is checked in the call that makes it, and refused once that access is
    gone. What it pays for usage already made, its debits, is sent as a
    close-out (`closing_out`), and lands anyway."""
    guard = LiveResourceAccessGuard(
        credit_db(), user_id, organization_id, team_id, "execute"
    )
    provider_context = detached_context()
    set_acting_for(provider_context, user_id, organization_id, team_id, "execute")
    try:
        await guard.validate()
        guard.start_heartbeat()
        while True:
            try:
                event = await guard.run_step(anext(stream), context=provider_context)
            except StopAsyncIteration:
                break
            if on_event is not None:
                on_event(event)
            yield event
    finally:
        await guard.stop_heartbeat()
        with (
            contextlib.suppress(Exception),
            acting_for(user_id, organization_id, team_id, "execute"),
        ):
            await stream.aclose()


# Module-level symbol preserved for backward-compat with callers that import
# ``sync_fail_close_session``; the real implementation now lives on
# ``CoPilotProcessor`` so it can reuse ``self.execution_loop`` (same
# pattern as ``backend.executor.manager``'s ``node_execution_loop`` bridge
# at :meth:`ExecutionProcessor.on_graph_execution`).


def sync_fail_close_session(
    session_id: str,
    turn_id: str,
    log: "CoPilotLogMetadata | TruncatedLogger",
    execution_loop: asyncio.AbstractEventLoop,
    origin: str | None = None,
) -> None:
    """Synchronously mark *session_id* as failed from the pool worker thread.

    Submits the CAS coroutine to the long-lived *execution_loop* via
    ``run_coroutine_threadsafe`` — the same shape agent-executor uses at
    :meth:`backend.executor.manager.ExecutionProcessor.on_graph_execution`
    to reach its ``node_execution_loop`` from the pool worker. Reusing the
    persistent loop means:

    * no fresh TCP connection per turn (the ``@thread_cached``
      ``AsyncRedis`` on the execution thread stays bound to the same loop
      and is reused across every turn);
    * no loop-teardown overhead;
    * no ``clear_cache()`` gymnastics to dodge the "loop is closed" pitfall.

    ``mark_session_completed`` is an atomic CAS on ``status == "running"``,
    so when the async path already wrote a terminal state the sync call is
    a cheap no-op. The inner ``asyncio.wait_for`` bounds the Redis call so
    a wedged Redis can't hang the safety net for the full redis-py default
    TCP timeout; the outer ``.result(timeout=...)`` is a belt-and-braces
    upper bound for the cross-thread wait.
    """

    async def _bounded() -> None:
        await asyncio.wait_for(
            stream_registry.mark_session_completed(
                session_id,
                error_message=SHUTDOWN_ERROR_MESSAGE,
                turn_id=turn_id,
                turn_origin=origin,
            ),
            timeout=_FAIL_CLOSE_REDIS_TIMEOUT,
        )

    coro = _bounded()
    try:
        future = asyncio.run_coroutine_threadsafe(coro, execution_loop)
    except RuntimeError as e:
        coro.close()
        # execution_loop is closed — happens if cleanup() already ran the
        # per-worker teardown. Nothing we can do; let the stale-session
        # watchdog reap it.
        log.warning(f"sync fail-close skipped (execution_loop closed): {e}")
        return
    try:
        future.result(timeout=_FAIL_CLOSE_REDIS_TIMEOUT + 2)
    except concurrent.futures.TimeoutError:
        log.warning(
            f"sync fail-close timed out after {_FAIL_CLOSE_REDIS_TIMEOUT}s "
            f"(session={session_id})"
        )
        future.cancel()
    except Exception as e:
        log.warning(f"sync fail-close mark_session_completed failed: {e}")


def taint_for_source_platform(
    envelope: "TurnEnvelope | None", session: "ChatSession"
) -> "TurnEnvelope | None":
    """Mark a turn tainted when its prompt came from a chat platform.

    Those prompts are authored off-platform by someone who need not be the
    account owner, so anything the turn spawns must inherit the bit. Taint
    only ever rises, and a turn with no envelope stays that way rather than
    having one invented for it.
    """
    if envelope is None or not session.metadata.source_platform or envelope.tainted:
        return envelope
    return envelope.model_copy(update={"tainted": True})


# ============ Mode Routing ============ #


# ============ Module Entry Points ============ #

# Thread-local storage for processor instances
_tls = threading.local()
# The processor of each turn running in this process, by turn, for ``halt_turn``.
_running: dict[str, "CoPilotProcessor"] = {}


def _pin_local_pc_to_sdk(
    session: "ChatSession", use_sdk: bool, *, thinking_available: bool
) -> bool:
    """Run a Local PC chat on the SDK engine, the only one bound to the
    user's machine; the baseline engine would run its tools in a cloud
    sandbox. Where the SDK transport cannot run, the baseline engine
    refuses the turn instead."""
    if use_sdk or not thinking_available:
        return use_sdk
    if session.metadata.execution_target.kind == "local":
        logger.info("Forcing SDK engine: the chat runs on a Local PC")
        return True
    return use_sdk


async def _building_mode_forces_sdk(session_id: str) -> bool:
    """True when the session's history shows it entered agent-building mode.

    Building-mode sessions are pinned to the SDK engine (guide-in-prompt +
    in-turn restart live there) regardless of the requested mode — derived
    from message history, so it survives stale frontend mode pickers.
    ``get_chat_session`` is Redis-cached: one cache hit, not a DB round-trip.
    """
    # Lazy imports: pulling these at module level drags the full tools/model
    # chain into processor import, which reconfigures logging at import time
    # and breaks caplog in tests.
    from backend.copilot.model import get_chat_session
    from backend.copilot.tools.helpers import session_entered_building_mode

    session = await get_chat_session(session_id)
    return session is not None and session_entered_building_mode(session)


async def _as_stored(session: "ChatSession") -> "ChatSession":
    """*session* with its metadata as the database holds it, as turn
    admission reads it: the cached copy can trail a stage a close recorded a
    moment ago."""
    from backend.copilot.model import get_chat_session_metadata

    stored = await get_chat_session_metadata(session.session_id, session.user_id)
    if stored is None:
        return session
    return session.model_copy(update={"metadata": stored.metadata})


def _may_run_in(session: "ChatSession", entry: CoPilotExecutionEntry) -> bool:
    """A chat that is a run of a team expert's routine takes that routine's turn and
    no other, whatever queued it, and that turn runs in no chat that doesn't say so."""
    routine_id, scheduled = session.metadata.team_routine_id, entry.scheduled
    if routine_id is None:
        return scheduled is None or scheduled.team_expert_id is None
    return scheduled is not None and scheduled.routine_id == routine_id


async def _normalize_private_expert_session_tenancy(
    session: "ChatSession",
) -> "ChatSession":
    if session.expert_id is None:
        if session.metadata.team_expert:
            # Its expert is gone. It isn't the person's own chat instead.
            raise ExpertSessionUnavailableError(EXPERT_SESSION_MISSING_MESSAGE)
        return session

    from backend.copilot.model import ChatDeletedError, upsert_chat_session

    check = await _read_expert_check(session, session.expert_id)
    remember_expert_check(session.user_id, session.expert_id, check)
    if session.metadata.team_expert:
        await _keep_to_the_teams_mode(session, check)
    organization_id, team_id = check.organization_id, check.team_id
    if (session.organization_id, session.team_id) == (organization_id, team_id):
        return session

    session.organization_id = organization_id
    session.team_id = team_id
    session.credentials = {}
    try:
        return await upsert_chat_session(session, persist_tenancy=True)
    except ChatDeletedError as error:
        raise RuntimeError("copilot_session_not_found") from error


async def _wait_for_expert_setup(session: "ChatSession") -> bool:
    """Hold a fresh hire's turn until its skills and workflows are installed,
    or give up after ``EXPERT_SETUP_WAIT_SECONDS`` and run without them.

    Returns whether the turn waited."""
    # A team's hire installs nothing that its chats wait for.
    if session.expert_id is None or session.metadata.team_expert:
        return False
    # The turn's expert check read the setup status a moment ago.
    check = checked_expert(session.user_id, session.expert_id)
    if check is not None and check.expert.setup_status != "installing":
        return False
    from backend.data.db_accessors import experts_db

    deadline = time.monotonic() + EXPERT_SETUP_WAIT_SECONDS
    waited = False
    while (
        await experts_db().expert_setup_status(session.user_id, session.expert_id)
        == "installing"
    ):
        if time.monotonic() >= deadline:
            logger.warning(
                f"Expert #{session.expert_id} still setting up after "
                f"{EXPERT_SETUP_WAIT_SECONDS}s; running the turn without waiting"
            )
            return True
        await asyncio.sleep(EXPERT_SETUP_POLL_SECONDS)
        waited = True
    return waited


async def _reauthorize_private_expert_after_setup_wait(
    session: "ChatSession",
) -> None:
    expert_id = session.expert_id
    if expert_id is None:
        return
    intended_scope = session.organization_id, session.team_id
    forget_expert_checks()
    check = await _read_expert_check(session, expert_id)
    if (check.organization_id, check.team_id) != intended_scope:
        raise ExpertSessionUnavailableError(EXPERT_SESSION_TEMPORARY_MESSAGE)
    remember_expert_check(session.user_id, expert_id, check)


async def _keep_to_the_teams_mode(session: "ChatSession", check: CheckedExpert) -> None:
    """The turn runs on the chat's approval mode, or the one the team's managers
    set by now if that is stricter, which the chat then keeps."""
    from backend.copilot.model import keep_session_to_the_teams_mode

    teams = check.expert.autopilot_mode
    if is_looser_than_the_teams(teams, session.metadata.autopilot_mode or DEFAULT_MODE):
        session.metadata.autopilot_mode = await keep_session_to_the_teams_mode(
            session.session_id, session.user_id, teams
        )


async def _read_expert_check(session: "ChatSession", expert_id: str) -> CheckedExpert:
    """By whose expert the chat says it is. A chat that says it wrongly finds no
    expert, since each read asks for its own kind only.

    Where chats with a team's expert aren't on, none of their turns runs, one that
    was waiting included."""
    if not session.metadata.team_expert:
        return await _read_private_expert_check(session.user_id, expert_id)
    if not await team_expert_chats_enabled(session.user_id):
        raise ExpertSessionUnavailableError(EXPERT_SESSION_TEMPORARY_MESSAGE)
    from backend.data.db_accessors import team_expert_chats_db

    try:
        return await team_expert_chats_db().check_team_expert(
            session.user_id, expert_id
        )
    except ExpertNotFoundError as error:
        raise ExpertSessionUnavailableError(EXPERT_SESSION_MISSING_MESSAGE) from error


async def _read_private_expert_check(user_id: str, expert_id: str) -> CheckedExpert:
    from backend.data.db_accessors import expert_check_db

    try:
        return await expert_check_db().check_private_expert(user_id, expert_id)
    except ExpertNotFoundError as error:
        raise ExpertSessionUnavailableError(EXPERT_SESSION_MISSING_MESSAGE) from error
    except ExpertPrivateTenancyNotFoundError as error:
        raise ExpertSessionUnavailableError(EXPERT_SESSION_TEMPORARY_MESSAGE) from error
    except UNANSWERED_CALL_ERRORS as error:
        # A database manager still on the release before check_private_expert
        # has no such route, or the first read got no answer of its own: use
        # the separate reads that every manager serves.
        logger.warning(
            f"Expert #{expert_id} check read separately: {type(error).__name__}"
        )
    expert, (organization_id, team_id) = await read_private_expert(user_id, expert_id)
    return CheckedExpert(
        expert=expert, organization_id=organization_id, team_id=team_id
    )


async def _closing_at_model_output(
    stream: AsyncGenerator[StreamBaseResponse, None], trial_reads: SharedTrialReads
) -> AsyncGenerator[StreamBaseResponse, None]:
    """Pass the engine's stream through, closing ``trial_reads`` at its first
    model output.

    The close happens here, inside the engine's stream, because the heartbeat
    drains that stream ahead of the turn loop: closed from the loop, the
    engine could already be running a tool that reads the trial.
    """
    try:
        async for chunk in stream:
            if isinstance(chunk, MODEL_OUTPUT_CHUNKS):
                trial_reads.close()
            yield chunk
    finally:
        # ``async for`` doesn't close the engine's stream on cancel or
        # GeneratorExit; its cleanup (the SDK stream lock) must still run.
        await stream.aclose()


async def _newer_turn_runs_here(entry: CoPilotExecutionEntry) -> bool:
    """Whether a newer turn of *entry*'s chat runs on this pod, which makes
    the chat's browser daemon here that turn's to close, not *entry*'s.

    A stopped turn's cleanup can outlast the worker's grace, after which the
    chat's next turn may start (#17293). A newer turn on another pod leaves
    this pod's daemon *entry*'s, and skipping its close would leave it
    running. When the chat's turn can't be read, the daemon is closed. A chat
    with no daemon here has nothing to leave, so its turn isn't read at all.
    """
    if not browser_daemon_may_run(entry.session_id):
        return False
    try:
        active = await stream_registry.get_session(entry.session_id)
    except Exception:
        logger.warning("Could not read the chat's current turn", exc_info=True)
        return False
    if active is None or active.turn_id in ("", entry.turn_id):
        return False
    return after_turn.running_here(active.turn_id)


async def _refuse_turn(
    entry: CoPilotExecutionEntry,
    session: "ChatSession",
    pause: TurnPause,
    scheduled_watch: ScheduledTurnWatch | None,
    surface: BlockedSurface,
) -> None:
    """End a turn the allowance can't cover without running it.

    The chat keeps the turn's message, as a turn that ran would, followed by
    a not-started marker; the live stream carries the same pause part the
    engines end a landed turn with. A scheduled turn's watch sees it too, so
    its streak counts the run as not run rather than as one that tried
    nothing. PostHog hears of it as ``chat_blocked`` for *surface*.

    The save acts for the user in the chat's scope, as the turn's own writes
    do (`_guard_stream_with_live_access`), so it is refused once their access
    there is gone: best effort, as the save always is (`record_refusal`).
    """
    track_turn_pause(entry.user_id, pause, surface=surface)
    maybe_append_user_message(
        session, entry.message or None, entry.is_user_message, entry.message_metadata
    )
    with acting_for(
        session.user_id, session.organization_id, session.team_id, "execute"
    ):
        await record_refusal(session, pause)
    for chunk in (
        StreamStart(messageId=str(uuid.uuid4()), sessionId=entry.session_id),
        StreamTurnPaused.of(pause),
    ):
        await stream_registry.publish_chunk(
            entry.turn_id, chunk, session_id=entry.session_id
        )
        if scheduled_watch is not None:
            scheduled_watch.observe(chunk)


def _keeps_tasks(entry: CoPilotExecutionEntry, session: "ChatSession | None") -> bool:
    """Whether the turn's tasks are kept (early start and keeper): never for a
    run of a team expert's routine, else as ``whose.keeps_tasks`` says. With
    the session not loaded yet, only the entry is known."""
    if entry.scheduled is not None and entry.scheduled.team_expert_id is not None:
        return False
    return session is None or whose.keeps_tasks(session, entry.user_id)


def _own_row_id(entry: CoPilotExecutionEntry, session: "ChatSession") -> str | None:
    """The saved user row *entry*'s turn answers, when the chat holds it as
    the turn starts: the route saves it, and so do a turn that waited in the
    queue and a held call's wake (with no author, on a row saved before they
    named their sender). Among the chat's newest user rows that no one else
    sent, the one whose text is the turn's message; None when the engine has
    yet to save it."""
    if not entry.is_user_message or not entry.message:
        return None
    for row in reversed(session.messages):
        if row.role != "user":
            return None
        if row.author_user_id not in (None, entry.user_id):
            continue
        if row.content == entry.message:
            return row.id
    return None


async def _keep_tasks_after(
    entry: CoPilotExecutionEntry,
    log: CoPilotLogMetadata,
    *,
    started_at: datetime,
    ended_at: datetime,
    own_row_id: str | None,
    outcome: str,
    error_message: str | None,
    error_code: str | None,
    paused: bool,
) -> None:
    """Hand the task keeper how the turn ended, to run once the turn has left
    this executor (``after_turn``), or at once on its own when the executor
    has already let it go: a Stop whose cleanup outlived the worker's grace.
    Either way it never runs inside the turn's cleanup. Never raises: the
    keeper never fails a turn, and an anonymous turn has no tasks to keep."""
    if not entry.user_id:
        return
    # A run of a routine or follow-up; a turn put off to a budget reset is
    # the chat's own.
    run = (
        entry.scheduled
        if entry.scheduled and entry.scheduled.purpose == "followup"
        else None
    )
    try:
        turn_end = TurnEnd.model_validate(
            {
                "user_id": entry.user_id,
                "session_id": entry.session_id,
                "turn_id": entry.turn_id,
                "started_at": started_at,
                "ended_at": ended_at,
                "own_row_id": own_row_id,
                "outcome": outcome,
                "error_message": error_message,
                "error_code": error_code,
                "paused": paused,
                "scheduled": entry.scheduled is not None,
                "routine_id": run.routine_id if run else None,
                "schedule_id": run.schedule_id if run else None,
                "team_expert_id": (
                    entry.scheduled.team_expert_id if entry.scheduled else None
                ),
            }
        )
        if not after_turn.defer(entry.turn_id, lambda: keep_tasks_after_turn(turn_end)):
            spawn_background_task(
                keep_tasks_after_turn(turn_end),
                name=f"task-keeper-{entry.turn_id[:8]}",
            )
    except Exception as keeper_err:
        log.error(f"Task keeper was not handed the turn: {keeper_err}")


def _track_paused_part(
    user_id: str | None,
    chunk: StreamTurnPaused,
    surface: BlockedSurface,
    sent: set[str],
) -> None:
    """``chat_blocked`` for a pause the engine streamed: a turn that landed on
    a budget, or one refused before answering messages queued while it ran.

    Once per reason in a turn (*sent* holds those already sent): the engine
    can send the same landing twice, and a landed turn never goes on to an
    auto-continue that could pause again on the same limit."""
    pause = pause_from_part(chunk.pause)
    if pause is None or pause.reason == "steps" or pause.reason in sent:
        return
    sent.add(pause.reason)
    pause = pause.model_copy(update={"reading": chunk.reading})
    track_turn_pause(user_id, pause, surface=surface)


def execute_copilot_turn(
    entry: CoPilotExecutionEntry,
    cancel: threading.Event,
    cluster_lock: ClusterLock,
):
    """Execute a single CoPilot turn (user message → AI response).

    This function is the entry point called by the thread pool executor.

    Args:
        entry: The turn payload
        cancel: Threading event to signal cancellation
        cluster_lock: Distributed lock for this execution
    """
    processor: CoPilotProcessor = _tls.processor
    _running[entry.turn_id] = processor
    try:
        return processor.execute(entry, cancel, cluster_lock)
    finally:
        _running.pop(entry.turn_id, None)


def halt_turn(turn_id: str) -> None:
    """Stop a turn of this process where it stands, for another pod to run again.

    Not by its cancel event: a cancelled turn saves its reply as stopped and
    ends the turn, which would close or drop the one that runs again. This
    leaves what the pod's kill leaves, a turn cut off in the middle.
    """
    processor = _running.get(turn_id)
    if processor is not None:
        processor.halt()


def init_worker():
    """Initialize the processor for the current worker thread.

    This function is called by the thread pool executor when a new worker
    thread is created. It ensures each worker has its own processor instance.
    """
    _tls.processor = CoPilotProcessor()
    _tls.processor.on_executor_start()


def cleanup_worker():
    """Clean up the processor for the current worker thread.

    Should be called before the worker thread's event loop is destroyed so
    that event-loop-bound resources (e.g. ``aiohttp.ClientSession``) are
    closed on the correct loop.
    """
    processor: CoPilotProcessor | None = getattr(_tls, "processor", None)
    if processor is not None:
        processor.cleanup()


# ============ Processor Class ============ #


async def _tag_load_test_account(
    entry: CoPilotExecutionEntry, turn: TurnTrace
) -> tuple[LoadTestEngine | None, bool]:
    """Tag *turn* as a load-test account's before admission can end it, so a
    turn refused there is counted apart from people's. Returns the account's
    load-test engine and whether it is known. A lookup that fails here is
    left unknown rather than raised: before the turn is claimed, raising
    would fail-close a turn another worker owns. The turn looks it up again
    when it runs, and fails if it still can't."""
    config = ChatConfig()
    if config.test_mode:
        return None, True
    try:
        engine = await load_test_engine(entry.user_id, config)
    except Exception:
        logger.debug("Load-test lookup before admission failed", exc_info=True)
        return None, False
    if engine is not None:
        turn.load_test_account(engine)
    return engine, True


def _is_plain_user_turn(entry: CoPilotExecutionEntry, owner_id: str) -> bool:
    """Whether *entry* is a message the chat's owner (*owner_id*) sent: not
    fired by the scheduler, a user message, sent by the owner rather than by
    someone else in the chat, and not sent from another session."""
    sent_from = (entry.message_metadata or {}).get("from_session_id")
    return (
        entry.scheduled is None
        and not entry.unattended
        and entry.is_user_message
        and entry.user_id == owner_id
        and not sent_from
    )


class CoPilotProcessor:
    """Per-worker execution logic for CoPilot sessions.

    This class is instantiated once per worker thread and handles the execution
    of CoPilot chat generation sessions. It maintains an async event loop for
    running the async service code.

    The execution flow:
        1. Session entry is picked from RabbitMQ queue
        2. Manager submits to thread pool
        3. Processor executes in its event loop
        4. Results are published to Redis Streams
    """

    @func_retry
    def on_executor_start(self):
        """Initialize the processor when the worker thread starts.

        This method is called once per worker thread to set up the async event
        loop and initialize any required resources.

        DB operations route through DatabaseManagerAsyncClient (RPC) via the
        db_accessors pattern — no direct Prisma connection is needed here.
        """
        configure_logging()
        set_service_name("CoPilotExecutor")
        self.tid = threading.get_ident()
        self.execution_loop = asyncio.new_event_loop()
        self.execution_thread = threading.Thread(
            target=self.execution_loop.run_forever, daemon=True
        )
        self.execution_thread.start()

        # Skip the SDK's per-request CLI version check — the bundled CLI is
        # already version-matched to the SDK package.
        os.environ.setdefault("CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "1")

        # The CLI binary is warmed once per process at executor start
        # (``cli_warmup``), not here: this runs when a thread takes its
        # first turn, so work here delays that turn.

        logger.info(f"Worker {self.tid} started")

    def cleanup(self):
        """Clean up event-loop-bound resources before the loop is destroyed.

        Shuts down the workspace storage instance that belongs to this
        worker's event loop, ensuring ``aiohttp.ClientSession.close()``
        runs on the same loop that created the session.

        Sub-AutoPilots are enqueued on the copilot_execution queue, so
        rolling deploys survive via RabbitMQ redelivery — no bespoke
        shutdown notifier needed.
        """
        coro = shutdown_workspace_storage()
        try:
            future = asyncio.run_coroutine_threadsafe(coro, self.execution_loop)
            future.result(timeout=5)
        except Exception as e:
            coro.close()  # Prevent "coroutine was never awaited" warning
            error_msg = str(e) or type(e).__name__
            logger.warning(f"Worker {self.tid} cleanup error: {error_msg}")

        self.halt()
        logger.info(f"Worker {self.tid} cleaned up")

    def halt(self) -> None:
        """Stop the event loop, and with it whatever still runs on it."""
        self.execution_loop.call_soon_threadsafe(self.execution_loop.stop)
        self.execution_thread.join(timeout=5)

    @error_logged(swallow=False)
    def execute(
        self,
        entry: CoPilotExecutionEntry,
        cancel: threading.Event,
        cluster_lock: ClusterLock,
    ):
        """Execute a CoPilot turn.

        Thin wrapper around :meth:`_execute`. The ``try/finally`` here
        guarantees :func:`sync_fail_close_session` runs on every exit
        path except an explicitly rejected background pickup.
        ``mark_session_completed`` is an atomic CAS on
        ``status == "running"``, so when the async path already wrote a
        terminal state the sync call is a cheap no-op.
        """
        log = CoPilotLogMetadata(
            logging.getLogger(__name__),
            session_id=entry.session_id,
            user_id=entry.user_id,
        )
        log.info("Starting execution")
        start_time = time.monotonic()
        fail_close = True
        try:
            fail_close = self._execute(entry, cancel, cluster_lock, log) is not False
        finally:
            if fail_close:
                sync_fail_close_session(
                    entry.session_id,
                    entry.turn_id,
                    log,
                    self.execution_loop,
                    turn_origin(entry),
                )
            elapsed = time.monotonic() - start_time
            log.info(f"Execution completed in {elapsed:.2f}s")

    def _execute(
        self,
        entry: CoPilotExecutionEntry,
        cancel: threading.Event,
        cluster_lock: ClusterLock,
        log: CoPilotLogMetadata,
    ) -> bool:
        """Submit the async turn to ``self.execution_loop`` and drive it.

        Handles the sync/async boundary (cancel-event checks, cluster-lock
        refresh, bounded waits) without any Redis-state cleanup logic —
        that lives in :func:`sync_fail_close_session`. Returns False only
        for an explicitly rejected background pickup, which must not
        fail-close another worker's claimed turn.
        """
        task_ready: concurrent.futures.Future[asyncio.Task] = (
            concurrent.futures.Future()
        )

        async def run_async_turn():
            task = asyncio.current_task()
            if task is not None and not task_ready.done():
                task_ready.set_result(task)
            return await self._execute_async(entry, cancel, cluster_lock, log)

        future = asyncio.run_coroutine_threadsafe(
            run_async_turn(),
            self.execution_loop,
        )

        cancel_requested = False
        cancel_started_at: float | None = None
        last_cancel_log_at: float | None = None

        def request_cancel() -> None:
            nonlocal cancel_requested, cancel_started_at, last_cancel_log_at
            log.info("Cancellation requested")
            try:
                task = task_ready.result(timeout=0)
            except concurrent.futures.TimeoutError:
                # Sub-millisecond race: ``run_coroutine_threadsafe`` returned
                # before ``run_async_turn`` actually started, so
                # ``task_ready.set_result`` has not run yet.  ``future.cancel``
                # on a ``concurrent.futures.Future`` whose underlying task may
                # already be picked up by the loop is best-effort — frequently
                # a no-op.  The slow path is intentional: ``cancel.is_set()``
                # is polled inside ``_execute_async`` and the bounded
                # ``_CANCEL_GRACE_SECONDS`` drain below force-cancels and falls
                # through to ``sync_fail_close_session``, so the worst-case
                # observable behaviour is "cancel takes ~5s in this rare race"
                # rather than a stuck session.
                future.cancel()
            else:
                self.execution_loop.call_soon_threadsafe(task.cancel)
            cancel_requested = True
            cancel_started_at = time.monotonic()
            last_cancel_log_at = cancel_started_at

        def log_cancel_wait() -> None:
            nonlocal last_cancel_log_at
            if cancel_started_at is None or last_cancel_log_at is None:
                return
            now = time.monotonic()
            if now - last_cancel_log_at < _CANCEL_DRAIN_LOG_INTERVAL_SECONDS:
                return
            elapsed = now - cancel_started_at
            log.warning(f"Waiting for cancelled turn to drain ({elapsed:.1f}s elapsed)")
            last_cancel_log_at = now

        def cancel_drain_timed_out() -> bool:
            if cancel_started_at is None:
                return False
            elapsed = time.monotonic() - cancel_started_at
            if elapsed < _CANCEL_GRACE_SECONDS:
                return False
            log.warning(
                f"Cancelled turn did not drain within {_CANCEL_GRACE_SECONDS:.1f}s; "
                "falling through to sync fail-close"
            )
            future.cancel()
            return True

        # Wait for completion, checking cancel periodically. A cancellation
        # request waits for normal async cleanup, but remains bounded so the
        # worker does not refresh the per-session lock forever on a wedged turn.
        while True:
            try:
                return future.result(timeout=1.0)
            except concurrent.futures.CancelledError:
                if cancel_requested or cancel.is_set():
                    return True
                raise
            except concurrent.futures.TimeoutError:
                if future.done() and not future.cancelled():
                    return future.result()
                if cancel.is_set() and not cancel_requested:
                    request_cancel()
                elif cancel_requested and cancel_started_at is not None:
                    if cancel_drain_timed_out():
                        return True
                    log_cancel_wait()
                cluster_lock.refresh()

    async def _execute_async(
        self,
        entry: CoPilotExecutionEntry,
        cancel: threading.Event,
        cluster_lock: ClusterLock,
        log: CoPilotLogMetadata,
    ) -> bool:
        """Async execution logic for a CoPilot turn, run as one Sentry
        ``copilot.turn`` transaction.

        Calls the chat completion service (SDK or baseline) and publishes
        results to the stream registry.

        Args:
            entry: The turn payload
            cancel: Threading event to signal cancellation
            cluster_lock: Distributed lock for refresh
            log: Structured logger
        """
        with turn_transaction(entry) as turn, sharing_expert_checks():
            load_test, load_test_known = await _tag_load_test_account(entry, turn)
            if not await claim_background_execution(
                entry, on_claimed_elsewhere=turn.claimed_elsewhere
            ):
                return False
            async with asyncio.timeout(background_timeout(entry)) as deadline:
                await self._run_turn(
                    entry,
                    cancel,
                    cluster_lock,
                    log,
                    turn,
                    deadline,
                    load_test=load_test,
                    load_test_known=load_test_known,
                )
            return True

    async def _run_turn(
        self,
        entry: CoPilotExecutionEntry,
        cancel: threading.Event,
        cluster_lock: ClusterLock,
        log: CoPilotLogMetadata,
        turn: TurnTrace,
        deadline: asyncio.Timeout | None = None,
        load_test: LoadTestEngine | None = None,
        load_test_known: bool = False,
    ):
        last_refresh = time.monotonic()
        refresh_interval = 30.0  # Refresh lock every 30 seconds
        error_msg = None
        # Re-published with the error: the client keys its dialogs on the code.
        error_code: str | None = None
        credential_lease = None
        cost_context_stack = AsyncExitStack()
        scheduled_watch = ScheduledTurnWatch.for_entry(entry)
        credit_turn: CreditBilledTurn | None = None
        # For the task keeper: when the turn began, and whether it paused.
        started_at = datetime.now(UTC)
        paused = False
        keeps_tasks = _keeps_tasks(entry, None)
        own_row_id: str | None = None
        stopped_reply: StoppedReply | None = None

        try:
            from backend.copilot.model import get_chat_session
            from backend.copilot.onboarding_interview import (
                INTERVIEW_CLOSED,
                INTERVIEW_PLAIN_USER_TURNS_ONLY,
                analytics_surface,
                interview_is_over,
                is_onboarding_interview,
            )

            # Known before anything can end the turn, so a load-test
            # account's turn is told apart from people's however it ends.
            # Usually known since admission; looked up here when that lookup
            # failed, and a lookup that fails again fails the turn.
            config = ChatConfig()
            if not load_test_known and not config.test_mode:
                load_test = await load_test_engine(entry.user_id, config)
                if load_test is not None:
                    turn.load_test_account(load_test)

            # Every copilot turn starts here, whatever queued it. The chat
            # keeps the reason, and a closed account can be kept, so it must
            # not read "banned" afterwards.
            refusal = entry.user_id and await account_refusal(entry.user_id)
            if refusal:
                log.info(f"Turn not started: the account is {refusal}")
                if refusal == "banned":
                    error_msg = ACCOUNT_BANNED_DETAIL["message"]
                    error_code = ACCOUNT_BANNED_DETAIL["code"]
                else:
                    error_msg = ACCOUNT_CLOSED_DETAIL
                    error_code = ACCOUNT_CLOSED_CODE
                # A refused account is not a failed schedule worth alerting on.
                scheduled_watch = None
                return

            if scheduled_watch is not None:
                await scheduled_watch.start()

            # Executor picked the turn up — replace the route's "Message
            # received…" status while feature-flag resolution and service
            # setup run.
            try:
                await stream_registry.publish_chunk(
                    entry.turn_id,
                    StreamStatus(message="Setting up your environment…"),
                    session_id=entry.session_id,
                )
            except Exception:
                log.warning("Failed to publish setup status chunk")

            # The turn runs as whoever sent it, who in a multiplayer chat may
            # be someone in it other than its creator. ``participants`` also
            # takes the multiplayer flag from the database, not a cached copy.
            session = await get_chat_session(
                entry.session_id, entry.user_id, participants=True
            )
            if session is None:
                raise RuntimeError("copilot_session_not_found")
            keeps_tasks = _keeps_tasks(entry, session)
            own_row_id = _own_row_id(entry, session) if keeps_tasks else None
            # Known once the session is: a workflow's AutoPilot block opens an
            # automation chat, and a turn there was not typed by anyone.
            origin = turn_origin(entry, session.metadata.origin)
            turn.set_origin(origin)
            surface = executor_turn_surface(
                origin,
                scheduled=entry.scheduled is not None,
                source_platform=session.metadata.source_platform,
            )
            set_turn_surface(surface)
            # Before the allowance gate, so a turn it refuses reports to
            # PostHog as an admin's when an admin started it.
            set_turn_impersonated(entry.impersonated)
            if (
                session.metadata.llm_auth_provider != entry.llm_auth_provider
                or session.metadata.llm_credential_id != entry.llm_credential_id
            ):
                raise RuntimeError("codex_session_route_mismatch")
            # The engines strip server tags before saving the turn's message.
            describe_chat(
                turn.span,
                session,
                (
                    strip_user_context_tags(entry.message)
                    if entry.is_user_message
                    else None
                ),
            )

            if not _may_run_in(session, entry):
                log.warning("Turn not started: the chat is a run of a routine")
                error_msg = A_ROUTINES_RUN
                return

            session = await _normalize_private_expert_session_tenancy(session)
            # An onboarding interview runs before the plan step, on bounds of
            # its own (``onboarding_dump.interview``) instead of the
            # allowance. The bounds that hold whatever queued the turn are
            # here: an interview that is over takes no turn, and one that is
            # open takes only its owner's own messages. Whether it is over is
            # read as stored.
            interview = is_onboarding_interview(session)
            turn.set_surface(analytics_surface(session))
            if interview and interview_is_over(await _as_stored(session)):
                log.info("Turn not started: the onboarding interview is over")
                error_msg = "The interview is over."
                error_code = INTERVIEW_CLOSED
                scheduled_watch = None
                return
            if interview and not _is_plain_user_turn(entry, session.user_id):
                log.info(
                    "Turn not started: an onboarding interview takes only "
                    "its owner's own messages"
                )
                error_msg = "This message can't be added to the interview."
                error_code = INTERVIEW_PLAIN_USER_TURNS_ONLY
                scheduled_watch = None
                return
            if (entry.organization_id, entry.team_id) != (
                session.organization_id,
                session.team_id,
            ):
                raise RuntimeError("copilot_session_tenancy_mismatch")
            # Checked once here, before anything starts; each of the turn's
            # writes is checked again in the call that makes it
            # (`_guard_stream_with_live_access`).
            if not await credit_db().has_live_resource_access(
                session.user_id,
                session.organization_id,
                session.team_id,
                "execute",
            ):
                raise RuntimeError("workspace_access_revoked")
            cost_context_stack.enter_context(credential_scope(session.organization_id))
            cost_context_stack.enter_context(
                acting_only_as(
                    await team_expert_actor(
                        session.user_id,
                        session.expert_id,
                        only=session.metadata.run_connection_ids,
                    )
                )
            )
            if is_unwatched_run(session):
                if entry.scheduled is None:
                    # `_may_run_in` lets no turn but the routine's own get here.
                    raise RuntimeError("team_routine_without_its_schedule")
                from backend.copilot.model import get_chat_session_metadata

                # As stored: a turn that is started again goes on where it was.
                stored = await get_chat_session_metadata(
                    session.session_id, session.user_id
                )
                run = UnwatchedRun(
                    session.session_id,
                    entry.message,
                    entry.scheduled.last_result,
                    # What can't be read there counts as read.
                    has_read=stored is None
                    or stored.metadata.team_routine_has_read is not False,
                )
                cost_context_stack.enter_context(running_unwatched(run))
            # The allowance, budget and tier checks that set up the turn share
            # one read of the trial and one of the usage state; closed at the
            # model's first output, so tools running after it read afresh.
            trial_reads = cost_context_stack.enter_context(trial_reads_shared())
            if entry.llm_auth_provider == "platform" and not interview:
                # Every platform-billed turn passes the allowance here, from
                # whichever path queued it (see backend.copilot.budget_gate).
                # An AutoPilot block turn the allowance can't cover may run on
                # the credit balance instead (see backend.copilot.credit_billing).
                try:
                    pause = await refusal_for(entry.user_id, session.organization_id)
                    if pause is not None:
                        # Billed to the tenancy the turn runs under (as
                        # streamed below), decided when the turn starts.
                        is_expert_session = session.expert_id is not None
                        credit_turn = await bill_to_credits(
                            user_id=entry.user_id,
                            session_id=entry.session_id,
                            tool_name=entry.tool_name,
                            refusal=pause,
                            organization_id=(
                                session.organization_id
                                if is_expert_session
                                else entry.organization_id
                            ),
                            team_id=(
                                session.team_id if is_expert_session else entry.team_id
                            ),
                        )
                        if credit_turn is not None:
                            # Also when the turn ends before it is billed.
                            cost_context_stack.push_async_callback(credit_turn.release)
                except RateLimitUnavailable:
                    error_msg = RATE_LIMIT_UNAVAILABLE_MESSAGE
                    error_code = RATE_LIMIT_UNAVAILABLE_CODE
                    return
                if pause is not None and credit_turn is None:
                    log.info(f"Turn not started: the {pause.reason} limit is used up")
                    # The task keeper reads the chat's task as paused, too.
                    paused = True
                    await _refuse_turn(entry, session, pause, scheduled_watch, surface)
                    if (entry.message_metadata or {}).get("background_task_id"):
                        # The finally block persists this as the subtask's failure.
                        error_msg = (
                            "Background work could not start within its usage limits."
                        )
                    return
            if await _wait_for_expert_setup(session):
                # Up to a minute: long enough for the user to convert or end
                # their trial, so the rest of the setup reads both again.
                trial_reads.forget()
                await _reauthorize_private_expert_after_setup_wait(session)

            if credit_turn is not None:
                log.info(
                    f"The {credit_turn.refusal.reason} limit is used up: "
                    f"billing this block turn to credits, holding "
                    f"{credit_turn.held_credits} of up to "
                    f"{credit_turn.cap_credits} credits"
                )
                await cost_context_stack.enter_async_context(
                    credit_billing(credit_turn)
                )

            if entry.llm_auth_provider == "codex":
                from backend.integrations.codex.access import enforce_codex_access
                from backend.integrations.codex.credential_codec import (
                    bundle_from_credentials,
                )
                from backend.integrations.codex.transport import (
                    CodexCredentialBusyError,
                    get_codex_transport,
                )

                if entry.user_id is None:
                    raise RuntimeError("codex_user_required")
                codex_user_id = entry.user_id
                await enforce_codex_access(codex_user_id)
                if entry.llm_credential_id is None:
                    raise RuntimeError("codex_credential_required")
                try:
                    credential_lease = (
                        await get_codex_transport().acquire_runtime_lease(
                            codex_user_id,
                            entry.llm_credential_id,
                            lock_timeout_seconds=(
                                _CODEX_CREDENTIAL_ACQUIRE_TIMEOUT_SECONDS
                            ),
                        )
                    )
                except CodexCredentialBusyError:
                    # Re-raised as-is rather than flattened into a bare
                    # RuntimeError. HTTP turns run concurrently, but a brief
                    # rotating-token refresh or legacy-credential migration
                    # can still contend; preserving the type gives that
                    # retryable condition a useful message.
                    raise
                except asyncio.CancelledError:
                    raise
                except Exception:
                    raise RuntimeError("codex_credential_not_found") from None
                try:
                    credentials = credential_lease.credentials
                    if credentials.type != "oauth2":
                        raise RuntimeError("codex_credential_not_found")
                    bundle_from_credentials(credentials)
                except asyncio.CancelledError:
                    if credential_lease is not None:
                        await credential_lease.release()
                        credential_lease = None
                    raise
                except Exception:
                    if credential_lease is not None:
                        await credential_lease.release()
                        credential_lease = None
                    raise RuntimeError("codex_credential_not_found") from None
                stream_fn = sdk_service.stream_chat_completion_sdk
                engine = "sdk"
                log.info("Using Claude SDK with Codex subscription transport")
            elif entry.llm_auth_provider == "microsoft_365_copilot":
                if entry.user_id is None:
                    raise RuntimeError("microsoft_365_copilot_user_required")
                if entry.llm_credential_id is None:
                    raise RuntimeError("microsoft_365_copilot_credential_required")
                try:
                    credential_lease = (
                        await IntegrationCredentialsManager().acquire_lease(
                            entry.user_id,
                            entry.llm_credential_id,
                        )
                    )
                    credentials = credential_lease.credentials
                    if not is_microsoft_365_copilot_credential(credentials):
                        raise ValueError("invalid Microsoft 365 Copilot credential")
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    if credential_lease is not None:
                        await credential_lease.release()
                        credential_lease = None
                    # Only a missing or unusable credential is "not found";
                    # a refresh failure or lock contention on a valid account
                    # keeps its own cause so it is not reported as missing.
                    # MicrosoftAuthError is a ValueError, but it is Microsoft
                    # refusing a refresh.
                    code = (
                        "microsoft_365_copilot_credential_not_found"
                        if isinstance(error, ValueError)
                        and not isinstance(error, MicrosoftAuthError)
                        else "microsoft_365_copilot_credential_unavailable"
                    )
                    raise RuntimeError(code) from error
                stream_fn = cast(Callable, stream_chat_completion_microsoft_365)
                engine = "microsoft_365_copilot"
                log.info("Using Microsoft 365 Copilot Chat API transport")
            else:
                if entry.llm_credential_id is not None:
                    raise RuntimeError("codex_session_route_mismatch")
                # Choose service based on config.
                # Claude Code subscription forces SDK mode (CLI subprocess auth).
                if config.test_mode:
                    stream_fn = stream_chat_completion_dummy
                    engine = "dummy"
                    log.warning("Using DUMMY service (CHAT_TEST_MODE=true)")
                elif load_test == "dummy":
                    stream_fn = stream_chat_completion_dummy
                    engine = "dummy"
                    log.info("Using DUMMY service: load-test account")
                elif load_test == "scripted":
                    if not config.load_test_model_url:
                        # The account's turns exist to reach no real model,
                        # so without the scripted model they fail instead.
                        raise RuntimeError("load_test_model_url_unset")
                    stream_fn = cast(
                        Callable,
                        functools.partial(
                            sdk_service.stream_chat_completion_sdk,
                            stand_in_model_url=config.load_test_model_url,
                        ),
                    )
                    engine = "sdk"
                    log.info(
                        "Using SDK service on the scripted model: load-test account"
                    )
                elif interview:
                    # An interview is pinned to the fast path, whatever the
                    # engine flags say: its model is its own route's.
                    stream_fn = stream_chat_completion_baseline
                    engine = "baseline"
                    log.info("Using baseline service: onboarding interview")
                else:
                    use_sdk = resolve_use_sdk(
                        use_claude_code_subscription=(
                            config.use_claude_code_subscription
                        ),
                        config_default=config.use_claude_agent_sdk,
                        thinking_available=config.thinking_available,
                    )
                    # Building-mode sessions are pinned to the SDK engine
                    # (guide-in-prompt + in-turn restart live there). Derived
                    # from message history. get_chat_session is Redis-cached,
                    # so this is one cache hit, not a DB round-trip.
                    if not use_sdk and config.thinking_available:
                        if await _building_mode_forces_sdk(entry.session_id):
                            use_sdk = True
                            log.info(
                                "Forcing SDK engine: session is in agent building mode"
                            )
                    use_sdk = _pin_local_pc_to_sdk(
                        session,
                        use_sdk,
                        thinking_available=config.thinking_available,
                    )
                    if credit_turn is not None and not use_sdk:
                        # Only the SDK engine caps a turn's spend, and a turn
                        # on the credit balance mustn't overdraw it.
                        use_sdk = True
                        log.info("Forcing SDK engine: turn is billed to credits")
                    stream_fn = (
                        sdk_service.stream_chat_completion_sdk
                        if use_sdk
                        else stream_chat_completion_baseline
                    )
                    engine = "sdk" if use_sdk else "baseline"
                    log.info(f"Using {'SDK' if use_sdk else 'baseline'} service")

            await cost_context_stack.enter_async_context(
                trial_cost_context(entry.user_id, entry.cost_context)
            )

            # Stream chat completion and publish chunks to Redis.
            # stream_and_publish wraps the raw stream with registry
            # publishing so subscribers on the session Redis stream
            # (e.g. wait_for_session_result, SSE clients) receive the
            # same events as they are produced.
            envelope = taint_for_source_platform(entry.envelope, session)
            set_turn_unattended(session, scheduled=entry.unattended)
            set_current_turn_id(entry.turn_id)
            # A subtask's calls join the trace of the reply it works for.
            set_turn_trace_id(trace_id_for(entry))
            set_turn_origin(origin)
            start_turn_prompt()
            set_turn_span(entry.turn_id)
            set_turn_credential_pins(entry.credential_pins)
            turn.engine_started(engine)
            # Before the engine adds anything: a task can start during the
            # reply, off the turn's path (None with tasks off for everyone).
            early_task = (
                EarlyTaskStart.for_turn(entry, session) if keeps_tasks else None
            )
            raw_stream = stream_fn(
                session_id=entry.session_id,
                message=entry.message or None,
                is_user_message=entry.is_user_message,
                user_id=entry.user_id,
                context=entry.context,
                file_ids=entry.file_ids,
                message_metadata=entry.message_metadata,
                model=entry.model,
                permissions=(
                    # Its chat says what a run has, whatever queued the turn.
                    resolve_session_permissions(session)
                    if is_unwatched_run(session)
                    else entry.permissions
                ),
                envelope=envelope,
                request_arrival_at=entry.request_arrival_at,
                organization_id=session.organization_id,
                team_id=session.team_id,
                credential_lease=credential_lease,
                session=session,
            )
            if engine in ("sdk", "baseline"):
                stopped_reply = StoppedReply(session, entry.turn_id)
            # Surround the driver stream with a silence watchdog so the
            # FE shows escalating ``StreamStatus`` messages during long
            # silent gaps (deep thinking, slow tool execution, inter-tool
            # gaps) instead of looping the generic "Thinking…" phrases.
            guarded_stream = _guard_stream_with_live_access(
                raw_stream,
                session.user_id,
                session.organization_id,
                session.team_id,
                on_event=stopped_reply.observe if stopped_reply else None,
            )
            heartbeat_stream = wrap_stream_with_heartbeat(
                _closing_at_model_output(guarded_stream, trial_reads)
            )
            published_stream = stream_registry.stream_and_publish(
                session_id=entry.session_id,
                turn_id=entry.turn_id,
                stream=heartbeat_stream,
            )
            # Explicit aclose() on early exit: ``async for … break`` does
            # not close the generator, so GeneratorExit would never reach
            # stream_chat_completion_sdk, leaving its stream lock held
            # until GC eventually runs.
            paused_on: set[str] = set()
            # The iPhone lock screen follows a turn the person started there.
            activity_feed = LiveActivityFeed.for_turn(
                entry.user_id, entry.session_id, origin
            )
            try:
                while True:
                    try:
                        chunk = await anext(published_stream)
                    except StopAsyncIteration:
                        break
                    turn.observe(chunk)
                    if early_task is not None:
                        early_task.observe(chunk)
                    if activity_feed is not None:
                        activity_feed.observe(chunk)
                    if isinstance(chunk, StreamTurnPaused):
                        paused = True
                        _track_paused_part(entry.user_id, chunk, surface, paused_on)
                    if cancel.is_set():
                        log.info("Cancel requested, breaking stream")
                        break

                    # Before the StreamError break: the watch reports its code.
                    if scheduled_watch is not None:
                        scheduled_watch.observe(chunk)
                    # Capture StreamError so mark_session_completed receives
                    # the error message and code (stream_and_publish yields but
                    # does not publish StreamError — that's done by
                    # mark_session_completed).
                    if isinstance(chunk, StreamError):
                        error_msg = chunk.errorText
                        error_code = chunk.code
                        break

                    current_time = time.monotonic()
                    if current_time - last_refresh >= refresh_interval:
                        cluster_lock.refresh()
                        last_refresh = current_time
            finally:
                await published_stream.aclose()
                if activity_feed is not None:
                    await activity_feed.aclose()

            # Stream loop completed
            if cancel.is_set():
                log.info("Stream cancelled by user")

        except BaseException as e:
            # Handle all exceptions (including CancelledError) with appropriate logging.
            # This failure replaces any StreamError the stream ended on, code too.
            error_code = None
            if isinstance(e, asyncio.CancelledError):
                if deadline is not None and deadline.expired():
                    log.info("Background turn reached its deadline")
                    return
                log.info("Turn cancelled")
                error_msg = stream_registry.CANCELLED_MESSAGE
            else:
                error_msg = str(e) or type(e).__name__
                log.error(f"Turn failed: {error_msg}")
            raise
        finally:
            # The turn's rows are all saved by now; later ones are the next
            # turn's, which can start before this cleanup ends (a Stop's
            # cleanup that outlives the worker's grace), so its end is now.
            ended_at = datetime.now(UTC)
            # Work has ended; its deadline must not interrupt outcome/usage persistence.
            if deadline is not None and not deadline.expired():
                deadline.reschedule(None)
            # Keep the monotonic deadline distinct from a user's Stop.
            if deadline is not None and deadline.expired():
                error_msg = BACKGROUND_TIMEOUT_MESSAGE
            elif not error_msg and cancel.is_set():
                error_msg = stream_registry.CANCELLED_MESSAGE
            # A Stop's second cancel can land in here once the worker's grace
            # runs out. Each step still runs to its end, and the cancel is
            # passed on after the last one.
            deferred = DeferredCancel()
            try:
                if stopped_reply is not None and cancel.is_set():
                    await deferred.finish(stopped_reply.save_marker())
                if credential_lease is not None:
                    try:
                        await deferred.finish(credential_lease.release())
                    except CodexCredentialIntegrityError as release_err:
                        error_msg = error_msg or "codex_credential_checkpoint_failed"
                        log.error(
                            f"Failed to checkpoint Codex credential: {release_err}"
                        )
                    except Exception as release_err:
                        log.error(f"Failed to release chat credential: {release_err}")
            finally:
                # After the release, which can still fail the turn.
                turn.set_outcome(
                    error_msg, stream_registry.CANCELLED_MESSAGE, error_code
                )
                if scheduled_watch is not None:
                    scheduled_watch.report(error_msg)
                try:
                    await deferred.finish(finish_background_execution(entry, error_msg))
                except Exception as finish_err:
                    log.error(f"Failed to save background completion: {finish_err}")
                try:
                    await deferred.finish(
                        stream_registry.mark_session_completed(
                            entry.session_id,
                            error_message=error_msg,
                            error_code=error_code,
                            skip_error_publish=(
                                cancel.is_set()
                                and error_msg == stream_registry.CANCELLED_MESSAGE
                            ),
                            turn_id=entry.turn_id,
                            # A turn that failed before its session loaded
                            # has only the entry to go by.
                            turn_origin=turn.origin or turn_origin(entry),
                        )
                    )
                except Exception as mark_err:
                    log.error(f"Failed to mark session completed: {mark_err}")
                finally:
                    # After the turn is marked done, and run once it has left
                    # this executor: the keeper never holds or fails the turn.
                    if keeps_tasks:
                        await deferred.finish(
                            _keep_tasks_after(
                                entry,
                                log,
                                started_at=started_at,
                                ended_at=ended_at,
                                own_row_id=own_row_id,
                                outcome=turn.outcome,
                                error_message=error_msg,
                                error_code=error_code,
                                paused=paused,
                            )
                        )
                    try:
                        # After the turn is marked done, so the owner never
                        # waits on it: counts the run toward its schedule's
                        # failure streak.
                        if scheduled_watch is not None:
                            await deferred.finish(scheduled_watch.record(error_msg))
                    finally:
                        try:
                            set_turn_surface(None)
                            # On this task: the stack resets context variables
                            # the turn set, and a task of its own would hold
                            # only a copy of them.
                            await deferred.run_here(cost_context_stack.aclose())
                            # A browser turn leaves a Chromium tree on this pod
                            # that nothing else ever stops; state is already
                            # persisted, so the next turn restores it wherever
                            # it lands. Read right before the close: a newer
                            # turn of the chat on this pod owns the tree by then.
                            if await deferred.finish(_newer_turn_runs_here(entry)):
                                log.info(
                                    "A newer turn of this chat runs here; "
                                    "its browser stays"
                                )
                            elif await deferred.finish(
                                close_browser_daemon(entry.session_id)
                            ):
                                log.info(
                                    "Browser daemon teardown attempted for this turn"
                                )
                        finally:
                            # Past a later step's error too, which the cancel
                            # keeps as its context.
                            if deferred.held is not None:
                                log.info(
                                    "Turn cleanup done; passing on the cancel it held"
                                )
                                raise deferred.held
