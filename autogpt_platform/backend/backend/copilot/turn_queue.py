"""Per-user FIFO queue for Otto chat turns that exceeded the soft
running cap.

Queue state lives on :class:`prisma.models.ChatSession`'s ``chatStatus``
text column:

* ``"idle"``    — DEFAULT, no turn in flight (the 99% case)
* ``"queued"``  — task waiting for a running slot to free
* ``"running"`` — turn currently being processed

The user's pending message itself is just a normal ChatMessage row (no
status of its own).  The dispatcher's submit-time payload (``file_ids``,
``model``, ``permissions``, ``context``, ``request_arrival_at``, ``cost_context``,
``impersonated``)
is stashed in that row's ``metadata`` JSONB so a later promotion can
replay the turn faithfully.

State transitions live in :func:`backend.copilot.db.update_chat_session_status`:

* (insert + flip)  ``"idle"`` → ``"queued"`` via :func:`enqueue_turn`
* ``"queued"``     → ``"running"`` via :func:`claim_queued_turn` (dispatcher)
* ``"queued"``     → ``"idle"``    via :func:`cancel_queued_turn`  (user)
* ``"running"``    → ``"idle"``    via :func:`backend.copilot.active_turns.release_turn_slot`
* ``"running"``    → ``"queued"``  on dispatch-failure restore

If the dispatcher finds the user paywalled / rate-limited at promote
time, the session stays ``"queued"`` and the next slot-free hook
re-validates — auto-recovers when eligibility returns, or the user
cancels manually.
"""

import logging
import uuid
from collections import Counter
from datetime import datetime
from typing import Any, Literal, Mapping

from prisma.errors import UniqueViolationError
from pydantic import BaseModel, ValidationError

from backend.copilot.active_turns import (
    SessionNotIdle,
    TurnSlot,
    count_running_turns,
    get_delegated_turn_limit,
    get_running_turn_limit,
)
from backend.copilot.config import ChatConfig, CopilotLlmAuthProvider
from backend.copilot.credential_selection import CredentialPin
from backend.copilot.duplicate_message_id import is_duplicate_chat_message_id_error
from backend.copilot.limit_tracking import (
    BlockedSurface,
    LimitReading,
    track_turn_refusal,
)
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
    ChatMessage,
    ChatSession,
    ChatSessionInfo,
    _get_session_lock,
    append_and_save_message,
    invalidate_session_cache,
)
from backend.copilot.offers import advanced_tier_verdict
from backend.copilot.onboarding_interview import analytics_surface
from backend.copilot.org_cost_context import capture_org_cost_context
from backend.copilot.permissions import ALL_TOOL_NAMES, CopilotPermissions
from backend.copilot.rate_limit import RateLimitExceeded, RateLimitUnavailable
from backend.copilot.service import normalise_user_message
from backend.copilot.session_permissions import resolve_session_permissions
from backend.copilot.tracking import track_user_message
from backend.copilot.tree import (
    ENVELOPE_KEY,
    TREE_KEY,
    TreeRefusal,
    TurnEnvelope,
    release_turn,
    reopen_closed_tree,
)
from backend.copilot.trial_cost_context import TrialCostContext, restore_cost_context
from backend.copilot.usage_state import LimitWindow
from backend.data.acting_for import acting_for
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    chat_db,
    credit_db,
    require_exact_chat_session_scope,
)
from backend.data.entitlement import is_user_paywalled, org_plan_has_ended
from backend.data.entitlement_limits import check_rate_limit, get_global_rate_limits
from backend.data.user import is_user_refused
from backend.integrations.codex.access import has_codex_access
from backend.util import posthog_client

logger = logging.getLogger(__name__)

# The assistant row that closes a queued turn the promotion could not start.
_REFUSED_KEY = "queued_turn_refused"
# Names the closing row after the message it closes, so it is saved once.
_CLOSING_ROWS = uuid.UUID("5d1c4c1e-6f0a-4c57-9a35-0f6f6f1f3b52")
StartDecision = Literal["start", "wait", "team_lacks_advanced", "no_access"]
# How often one pass acts on one chat, so it ends whatever its steps report.
_TRIES_PER_CHAT = 3
WAKE_LATER = "Your answer is kept and reaches the assistant with your next message."
TEAM_LACKS_ADVANCED = (
    "This organization's plan no longer includes Advanced, so Otto didn't start "
    "on this message. Switch to Balanced and send it again, or ask its owner "
    "about adding Advanced."
)
NO_LONGER_IN_THE_ORG = (
    "You can no longer work in this organization, so Otto didn't start on this "
    "message."
)
_SENT_BACK_WITH: Mapping[StartDecision, str] = {
    "team_lacks_advanced": TEAM_LACKS_ADVANCED,
    "no_access": NO_LONGER_IN_THE_ORG,
}
TURN_CANCELLED = "This task was cancelled before it started."
QUEUE_UNAVAILABLE = "Could not queue this task right now; try again shortly."
UNREADABLE_SPAWN = (
    "This task's limits could not be read back, so it was not started. "
    "Start it again."
)
UNRECORDED_WAKE = (
    "The approved action could not be resumed: what it was allowed to do was "
    f"not recorded. {WAKE_LATER}"
)
UNREADABLE_BACKGROUND = (
    "Otto couldn't start this background work because its saved limits are unavailable."
)


async def count_queued_turns(user_id: str) -> int:
    """Number of ``chatStatus='queued'`` ChatSession rows for ``user_id``."""
    return await chat_db().count_chat_sessions_by_status(
        user_id=user_id, status=CHAT_STATUS_QUEUED
    )


async def count_inflight_turns(user_id: str) -> int:
    """Running + queued. Hard cap is enforced against this.

    Counts queued first then running so a concurrent queued→running
    promotion between the two reads can be double-counted (safe — caller
    rejects one extra task) but never missed.  The cap may briefly read
    high under burst load, never low.
    """
    queued = await count_queued_turns(user_id)
    running = await count_running_turns(user_id)
    return queued + running


async def list_queued_sessions(user_id: str):
    """User's queued sessions, oldest-first (FIFO order).  UX surface
    for the 'your queued tasks' panel."""
    return await chat_db().list_chat_sessions_by_status(
        user_id=user_id, status=CHAT_STATUS_QUEUED
    )


class InflightCapExceeded(Exception):
    """User's running + queued total has reached the configured hard cap.

    Raised by :func:`try_enqueue_turn` so the route can map to HTTP 429.
    ``used`` is the user's in-flight count and ``cap`` the hard cap.
    """

    def __init__(self, *, used: int | None = None, cap: int | None = None) -> None:
        super().__init__()
        self.used = used
        self.cap = cap


async def try_enqueue_turn(
    *,
    user_id: str,
    inflight_cap: int,
    session_id: str,
    organization_id: str | None,
    team_id: str | None,
    message: str,
    message_id: str | None = None,
    message_metadata: Mapping[str, Any] | None = None,
    is_user_message: bool = True,
    context: Mapping[str, str] | None = None,
    file_ids: list[str] | None = None,
    model: str | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: Mapping[str, Any] | None = None,
    request_arrival_at: float = 0.0,
    envelope: TurnEnvelope | None = None,
    impersonated: bool = False,
) -> ChatMessage | None:
    """Admit a queued turn against the user's hard cap.

    Non-locked count-then-insert: under burst, two concurrent submits
    can both pass the count and both insert, leaving the user briefly
    one or two over the cap.  Same trade-off the graph-execution credit
    rate-limit accepts on its INCRBY path; the cap is a safeguard, not
    a budget.
    """
    inflight = await count_inflight_turns(user_id)
    if inflight >= inflight_cap:
        raise InflightCapExceeded(used=inflight, cap=inflight_cap)
    return await enqueue_turn(
        user_id=user_id,
        session_id=session_id,
        organization_id=organization_id,
        team_id=team_id,
        message=message,
        message_id=message_id,
        message_metadata=message_metadata,
        is_user_message=is_user_message,
        context=context,
        file_ids=file_ids,
        model=model,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
        permissions=permissions,
        request_arrival_at=request_arrival_at,
        envelope=envelope,
        impersonated=impersonated,
    )


async def enqueue_turn(
    *,
    user_id: str,
    session_id: str,
    organization_id: str | None,
    team_id: str | None,
    message: str,
    message_id: str | None = None,
    message_metadata: Mapping[str, Any] | None = None,
    is_user_message: bool = True,
    context: Mapping[str, str] | None = None,
    file_ids: list[str] | None = None,
    model: str | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: Mapping[str, Any] | None = None,
    request_arrival_at: float = 0.0,
    envelope: TurnEnvelope | None = None,
    tool_call_id: str | None = None,
    tool_name: str | None = None,
    only_if_idle: bool = False,
    impersonated: bool = False,
) -> ChatMessage | None:
    """Persist the user's pending message and flip the session to
    ``"queued"``.  Caller is responsible for the in-flight cap check
    AND session-ownership check upstream — once the row is committed
    the dispatcher owns it.

    The user message is a regular ChatMessage row (no special status),
    with the same input normalisation as a message that starts a turn
    directly; one with nothing left once normalised raises
    :class:`~backend.copilot.service.EmptyUserMessage` and writes no row.
    The dispatcher's submit-time payload is stashed in the row's
    ``metadata`` JSONB so a later promotion replays the turn faithfully.
    """
    if is_user_message:
        # Promotion replays this row as the turn's message and later turns
        # replay it as history, so it is normalised before it is stored.
        message = normalise_user_message(message)
    # Checked here. The row is written acting for the user there
    # (`acting_for`), which the database manager checks again in its call
    # when this process writes through it, as Otto's executor does; the chat
    # route writes with its own Prisma client, where the scope checks
    # nothing. The status flip isn't checked: a queued chat whose owner has
    # lost access is put back when promoted.
    if not await credit_db().has_live_resource_access(
        user_id, organization_id, team_id, "execute"
    ):
        raise LiveResourceAccessRevoked("workspace_access_revoked")
    with acting_for(user_id, organization_id, team_id, "execute"):
        await require_exact_chat_session_scope(
            session_id, user_id, organization_id, team_id
        )

        metadata = dict(message_metadata or {})
        metadata["cost_context"] = (
            await capture_org_cost_context(user_id, organization_id)
        ).model_dump(mode="json")
        if context is not None:
            metadata["context"] = dict(context)
        if file_ids is not None:
            metadata["file_ids"] = list(file_ids)
        if model is not None:
            metadata["model"] = model
        metadata["llm_auth_provider"] = llm_auth_provider
        if llm_credential_id is not None:
            metadata["llm_credential_id"] = llm_credential_id
        if permissions is not None:
            metadata["permissions"] = dict(permissions)
        if request_arrival_at:
            metadata["request_arrival_at"] = request_arrival_at
        if impersonated:
            metadata["impersonated"] = True
        # A wake starts under the envelope its call was held under, and a spawned
        # child under the one admitted for it, whichever turn frees the slot.
        if envelope is not None:
            metadata[ENVELOPE_KEY] = envelope.model_dump(mode="json")
            # Apart from the versioned envelope, so a child's node can still go back
            # when a later deploy no longer parses that.
            metadata[TREE_KEY] = envelope.tree_id
        if tool_call_id is not None:
            metadata["tool_call_id"] = tool_call_id
        if tool_name is not None:
            metadata["tool_name"] = tool_name

        # The Redis NX session lock serialises with ``append_and_save_message``
        # so two concurrent submits to the same session can't pick the same
        # ``sequence`` and PK-collide on ``(sessionId, sequence)``.
        db = chat_db()
        async with _get_session_lock(session_id) as locked:
            # A spawned child's row is the one promotion replays, so it claims the
            # idle session first and is written only if it won: a lost claim leaves
            # nothing behind. Promotion reads the row under this lock, so it never
            # sees the claim without it, and neither proceeds without the lock.
            if only_if_idle and not locked:
                raise TreeRefusal(QUEUE_UNAVAILABLE)
            if only_if_idle and not await _flip(db, session_id, user_id):
                raise SessionNotIdle(session_id)
            live_sequence = await db.get_next_sequence(session_id)
            try:
                row = await db.add_chat_message(
                    message_id=message_id or str(uuid.uuid4()),
                    session_id=session_id,
                    role="user" if is_user_message else "assistant",
                    content=message,
                    sequence=live_sequence,
                    metadata=metadata or None,
                    # As the chat route saves a user row: in a shared chat it
                    # says whose turn it starts.
                    author_user_id=user_id if is_user_message else None,
                )
            except BaseException as exc:
                if only_if_idle:
                    await _unclaim(db, session_id, user_id)
                if (
                    isinstance(exc, UniqueViolationError)
                    and message_id
                    and is_duplicate_chat_message_id_error(exc)
                ):
                    return None
                raise
            # Flip the session to ``"queued"``.  CAS-gated on ``"idle"`` so a
            # double-submit (session already queued/running) leaves the state
            # alone; the second pending message persists as a normal ChatMessage
            # row.  When the session eventually promotes, the dispatcher reads
            # the most-recent user row via ``get_queued_chat_message``;
            # earlier pending rows aren't independently scheduled, they sit in
            # the chat history and the model sees them as context.
            if not only_if_idle:
                await _flip(db, session_id, user_id)
        # Invalidate the session cache so the next /chat read picks up the
        # queued row + the session's new status (frontend renders the
        # 'Queued' badge from ``session.chat_status``).
        await invalidate_session_cache(session_id)
        return row


async def _unclaim(db: Any, session_id: str, user_id: str) -> None:
    """Undo a child's claim whose row was never written, without masking why."""
    try:
        await db.update_chat_session_status(
            session_id=session_id,
            expect_status=CHAT_STATUS_QUEUED,
            status=CHAT_STATUS_IDLE,
            user_id=user_id,
        )
    except Exception:
        logger.exception(
            f"enqueue_turn: could not release the claim on session={session_id}"
        )


async def _flip(db: Any, session_id: str, user_id: str) -> bool:
    return await db.update_chat_session_status(
        session_id=session_id,
        expect_status=CHAT_STATUS_IDLE,
        status=CHAT_STATUS_QUEUED,
        user_id=user_id,
    )


async def cancel_queued_turn(
    *, user_id: str, session_id: str, expected_turn_id: str | None = None
) -> bool:
    """Flip the user's session from ``"queued"`` → ``"idle"``.  A queued child
    gets a closing row saying it was cancelled, which its waiter reads, and its
    node goes back to its tree.  Returns True iff the CAS matched AND the
    session is owned by the user.  Cancel/dispatch races resolve in a single
    atomic update."""
    db = chat_db()
    child: TurnEnvelope | None = None
    try:
        # Under the lock a waiter reads under: it never sees idle without the note.
        async with _get_session_lock(session_id):
            # Read before the flip: once idle, a new message can become the latest.
            pending = await db.get_queued_chat_message(session_id)
            if expected_turn_id is not None and (
                pending is None
                or (pending.metadata or {}).get("turn_id") != expected_turn_id
            ):
                return False
            if not await db.update_chat_session_status(
                session_id=session_id,
                expect_status=CHAT_STATUS_QUEUED,
                status=CHAT_STATUS_IDLE,
                user_id=user_id,
            ):
                return False
            spawned = pending is not None and _is_spawned(pending)
            logger.info(
                f"cancel_queued_turn: session={session_id} user={user_id} "
                f"cancelled before it started, spawned={spawned}"
            )
            if spawned and pending is not None:
                child = _child_node(pending.metadata or {})
                tree_id = (pending.metadata or {}).get(TREE_KEY)
                await _note_cancel(db, session_id, tree_id)
            await invalidate_session_cache(session_id)
    finally:
        # The node goes back whatever happened to the note.
        if child is not None:
            await release_turn(child)
    return True


async def _note_cancel(db: Any, session_id: str, tree_id: str | None) -> None:
    """Close a cancelled child's thread with the note its waiter reads."""
    try:
        await db.add_chat_message(
            message_id=str(uuid.uuid4()),
            session_id=session_id,
            role="assistant",
            content=TURN_CANCELLED,
            sequence=await db.get_next_sequence(session_id),
            metadata=_refusal(tree_id),
        )
    except Exception:
        logger.exception(
            f"cancel_queued_turn: could not note the cancel on session={session_id}"
        )


async def claim_queued_session(
    session: ChatSessionInfo, *, sub_work: bool
) -> Literal["admitted", "full", "busy"]:
    """Claim a queued session, ``"queued"`` → ``"running"``, if the user has a
    slot for it: sub-work below the reserve, their own message below the cap.
    ``"busy"`` when it was cancelled or claimed elsewhere since it was read."""
    return await chat_db().admit_chat_session_turn(
        session_id=session.session_id,
        user_id=session.user_id,
        expect_status=CHAT_STATUS_QUEUED,
        capacity=get_delegated_turn_limit() if sub_work else get_running_turn_limit(),
    )


async def dispatch_next_for_user(user_id: str) -> bool:
    """Promote at most one queued session for ``user_id`` from queued →
    running.  Called by ``mark_session_completed`` after every turn
    ends — the slot-free hook is the only dispatcher trigger.

    Returns ``True`` iff a session was actually promoted.

    Pre-start re-validation runs *before* claiming so a paywalled
    user's queue head stays queued (rather than consuming a running
    slot for a turn that would immediately 402).  Auto-recovers on
    the next completion-driven tick once eligibility returns, or the
    user cancels manually.
    """
    # A head that may never start is closed and the next one tried, in a loop:
    # recursing once per closed row overflows on a long run of them.
    tries: Counter[str] = Counter()
    while (promoted := await _promote_head(user_id, tries)) is None:
        pass
    return promoted


async def resume_queued_turns(organization_id: str) -> int:
    """Give the turns queued in *organization_id* another look after its plan
    changed: a renewal lets the ones an ended plan held start now, where the
    queue would otherwise wait for one of each user's turns to end.

    Best effort, as it runs in the background of the change: the plan has
    changed already. It logs what it started, and returns the count."""
    try:
        user_ids = await chat_db().list_chat_session_users_by_status(
            organization_id=organization_id, status=CHAT_STATUS_QUEUED
        )
    except Exception:
        logger.warning(
            f"Could not list the queued turns of org {organization_id}", exc_info=True
        )
        return 0
    started = 0
    for user_id in user_ids:
        try:
            # One turn a pass, as many as the user has room for.
            for _ in range(get_running_turn_limit()):
                if not await dispatch_next_for_user(user_id):
                    break
                started += 1
        except Exception:
            logger.warning(
                f"Could not resume the queued turns of user {user_id[:8]} in "
                f"org {organization_id}",
                exc_info=True,
            )
    logger.info(
        f"Org {organization_id}'s plan changed: started {started} queued chat "
        f"turn(s) of {len(user_ids)} user(s)"
    )
    return started


async def _promote_head(user_id: str, tries: Counter[str]) -> bool | None:
    """One promotion attempt: whether a session was promoted, or ``None`` when
    the head was closed as one that may never start, so the next can be tried.
    ``tries`` counts this pass's attempts on each session; one that used them up
    waits for the next pass."""
    # ``executor.utils`` stays a local import: it pulls
    # ``turn_queue.count_inflight_turns`` lazily back through this module,
    # so top-leveling it here would deadlock the import graph.
    from backend.copilot.executor.utils import dispatch_turn

    # Local for the same reason: the gate imports this module back.
    from backend.copilot.gate.held import is_answer_row

    # The user's own turns go before sub-work, oldest first in each, so sub-work
    # that does not fit means nothing behind it does; one that may not start yet
    # does not hold up the rest.
    queued = [
        session
        for session in await list_queued_sessions(user_id)
        if tries[session.session_id] < _TRIES_PER_CHAT
    ]
    sub_work = {s.session_id: await _is_sub_work(s) for s in queued}
    candidates = sorted(queued, key=lambda s: sub_work[s.session_id])
    gates = _UserGates(user_id)
    head = None
    checked: ChatMessage | None = None
    try:
        for candidate in candidates:
            decision, checked = await _start_decision(gates, candidate)
            if decision == "start":
                head = candidate
                break
            reason = _SENT_BACK_WITH.get(decision)
            if reason is None or checked is None:
                continue
            tries[candidate.session_id] += 1
            if await _send_back_advanced(candidate, checked, reason):
                return None
    except _QueueOnHold as hold:
        logger.warning(
            f"dispatch_next_for_user: user={user_id} {hold}; "
            "leaving queue intact for the next tick"
        )
        return False
    if head is None:
        return False

    tries[head.session_id] += 1
    claim = await claim_queued_session(head, sub_work=sub_work[head.session_id])
    if claim == "full":
        return False
    if claim == "busy":
        # Cancelled or claimed elsewhere since it was listed: try the next.
        return None

    # The admitted envelope of a queued child, whose node a refusal gives back.
    child: TurnEnvelope | None = None
    tree_id: str | None = None
    spawned = False
    background = False
    try:
        # Find the pending user message in this session (the most recent
        # user-role row with no following assistant rows — i.e. the one
        # that triggered the queue).  Its ``metadata`` carries the
        # dispatcher payload.
        # Under the session lock: a spawned child claims the session before it
        # writes its row, inside the same lock.
        async with _get_session_lock(head.session_id) as locked:
            pending = (
                await chat_db().get_queued_chat_message(head.session_id)
                if locked
                else None
            )
        if not locked:
            # Unlocked, a child's claim may not have its row yet: leave it queued.
            await chat_db().update_chat_session_status(
                session_id=head.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_QUEUED,
            )
            await invalidate_session_cache(head.session_id)
            return False
        if pending is None or pending.content is None:
            # Shouldn't happen — enqueue_turn always persists a row before
            # flipping the session to queued.  If it does (corrupted
            # state), roll back to idle so the next tick doesn't loop.
            await chat_db().update_chat_session_status(
                session_id=head.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_IDLE,
            )
            # Drop the cache so the sidebar doesn't keep showing the
            # stale ``running`` indicator after the rollback.
            await invalidate_session_cache(head.session_id)
            return False
        if head.metadata.llm_auth_provider == "platform" and (
            checked is None or pending.id != checked.id
        ):
            # Cancelled and sent anew between the check and the claim: this
            # message may ask for a tier the checked one didn't.
            await chat_db().update_chat_session_status(
                session_id=head.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_QUEUED,
            )
            await invalidate_session_cache(head.session_id)
            return None

        metadata = pending.metadata or {}
        queued_envelope = _stored_envelope(metadata)
        tree_id = metadata.get(TREE_KEY)
        spawned = _is_spawned(pending)
        background = bool(metadata.get("background_task_id"))
        if background and queued_envelope is None:
            await _refuse_queued_turn(head, UNREADABLE_BACKGROUND, tree_id=tree_id)
            return None
        if background and queued_envelope is not None:
            # Background work keeps no clock, so its tree may have expired
            # while it waited; the recheck below would refuse a closed one.
            await reopen_closed_tree(
                queued_envelope, user_id=user_id, org_id=head.organization_id
            )
        if spawned and queued_envelope is None:
            # Nothing but that envelope bounds a child its spawner admitted.
            await _refuse_queued_turn(
                head, UNREADABLE_SPAWN, tree_id=tree_id, release=_child_node(metadata)
            )
            return None
        child = queued_envelope if spawned else None
        if (
            is_answer_row(pending)
            and queued_envelope is None
            and not is_users_own_chat(head)
        ):
            # Deriving one from the turn that just ended would run the approved
            # action under that turn's limits; the answer reaches the next turn.
            await _refuse_queued_turn(head, UNRECORDED_WAKE, tree_id=tree_id)
            return None

        turn_id = str(metadata["turn_id"]) if background else str(uuid.uuid4())
        # The user's message is already persisted AND the session is
        # already ``chatStatus='running'`` from claim_queued_session.
        # Build a TurnSlot directly (no acquire) so we don't re-check
        # the cap (would over-count our own just-promoted session) and
        # don't re-flip the status (already running).  ``dispatch_turn``
        # calls ``slot.keep()`` internally; release happens via
        # ``mark_session_completed`` → ``release_turn_slot``.
        slot = TurnSlot(user_id, head.session_id)
        slot.admitted = True
        # Checked here; the turn checks again when it starts.
        if not await credit_db().has_live_resource_access(
            user_id, head.organization_id, head.team_id, "execute"
        ):
            await chat_db().update_chat_session_status(
                session_id=head.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_QUEUED,
            )
            await invalidate_session_cache(head.session_id)
            return False
        # Missing legacy attribution must not be guessed from today's plan or
        # the completing turn's context. Keep such work queued for recovery.
        cost_context = TrialCostContext.model_validate(metadata.get("cost_context"))
        with restore_cost_context(user_id, cost_context):
            await dispatch_turn(
                slot,
                session_id=head.session_id,
                user_id=user_id,
                turn_id=turn_id,
                message=pending.content,
                is_user_message=pending.role == "user",
                context=metadata.get("context"),
                file_ids=metadata.get("file_ids"),
                # Session-anchored tenancy: promoted turns attribute to the
                # session's org/team, same as directly-dispatched turns —
                # without this, capped users' queued turns would lose their
                # org context on promotion.
                organization_id=head.organization_id,
                team_id=head.team_id,
                model=metadata.get("model"),
                llm_auth_provider=head.metadata.llm_auth_provider,
                llm_credential_id=head.metadata.llm_credential_id,
                permissions=_promotion_permissions(head, metadata, spawned=spawned),
                request_arrival_at=float(metadata.get("request_arrival_at") or 0.0),
                impersonated=metadata.get("impersonated") is True,
                tool_call_id=metadata.get("tool_call_id") or "chat_stream",
                tool_name=metadata.get("tool_name") or "chat",
                message_metadata=metadata if background else None,
                unattended=background,
                credential_pins=(
                    {
                        key: CredentialPin.model_validate(value)
                        for key, value in metadata.get("credential_pins", {}).items()
                    }
                    if background
                    else None
                ),
                # A typed message is a root, as the chat route makes it, not the
                # child of the turn this hook runs in; a wake or a child brings its own.
                envelope=queued_envelope,
                root=queued_envelope is None,
            )
    except TreeRefusal as refused:
        # Only a stored envelope is re-checked here; a root is never refused.
        await _refuse_queued_turn(
            head,
            (
                refused.message
                if spawned or background
                else f"{refused.message} {WAKE_LATER}"
            ),
            tree_id=tree_id,
            release=child,
        )
        return None
    except BaseException:
        # Roll the claim back so a missed-dispatch tick or the next
        # slot-free event can retry.  ``BaseException`` (not just
        # ``Exception``) so a task cancellation that lands after the claim
        # still leaves the session in a recoverable ``queued`` state
        # rather than a stuck ``running``.  Redis-side cleanup of the
        # meta that ``dispatch_turn``'s ``create_session`` wrote is
        # handled inside ``dispatch_turn`` itself (try/finally on its
        # ``committed`` flag), so we only restore the DB side here.
        try:
            await chat_db().update_chat_session_status(
                session_id=head.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_QUEUED,
            )
            await invalidate_session_cache(head.session_id)
        except BaseException as restore_exc:
            logger.error(
                "dispatch_next_for_user: failed to restore claim for "
                "session=%s after dispatch failure; session left in "
                "chatStatus='running' and will need manual recovery: %s",
                head.session_id,
                restore_exc,
            )
        raise

    logger.info(
        f"dispatch_next_for_user: started queued session={head.session_id} "
        f"user={user_id} turn={turn_id} sub_work={sub_work[head.session_id]}"
    )

    if pending.role == "user" and pending.content and not spawned and not background:
        try:
            track_user_message(
                user_id=user_id,
                session_id=head.session_id,
                message_length=len(pending.content),
                expert_id=head.expert_id,
                origin=head.metadata.origin,
                source_platform=head.metadata.source_platform,
                surface=analytics_surface(head),
            )
        except Exception:
            logger.warning("Failed to track promoted chat turn", exc_info=True)

    await invalidate_session_cache(head.session_id)
    return True


async def _is_sub_work(session: ChatSessionInfo) -> bool:
    """A message the user typed is theirs whatever session it is in; an
    approval wake or a spawned child there is sub-work if
    :func:`wakes_sub_work` says so."""
    if not wakes_sub_work(session):
        return False
    # Local: the gate imports this module back.
    from backend.copilot.gate.held import is_answer_row

    waiting = await chat_db().get_queued_chat_message(session.session_id)
    return waiting is not None and (is_answer_row(waiting) or _is_spawned(waiting))


async def _start_decision(
    gates: "_UserGates", head: ChatSessionInfo
) -> tuple[StartDecision, ChatMessage | None]:
    """Whether ``head`` starts now, waits, or goes back to the person, by
    :func:`turn_refusal` for its route and, on the platform route, an Advanced
    turn's tier; with the message that tier was decided for."""
    route_provider = head.metadata.llm_auth_provider
    if not await gates.route_open(route_provider, head):
        return "wait", None
    if route_provider != "platform":
        return "start", None
    # A turn can sit in the queue long enough for the plan that bought it to
    # lapse. The tier was checked when the turn was accepted, but promoting it
    # is a second, later decision to spend, so it gets its own check --
    # otherwise a downgrade between the two buys a free Advanced run. It never
    # quietly re-runs on Standard: nothing in this feature changes what a turn
    # runs on without being asked. On the person's own plan it stays queued,
    # promotes itself once entitlement returns, and can be cancelled meanwhile.
    # In a team organization a member can't bring the plan back, so the message
    # goes back to them with the reason.
    pending = await chat_db().get_queued_chat_message(head.session_id)
    if pending is None or (pending.metadata or {}).get("model") != "advanced":
        return "start", pending
    decision = await gates.advanced_tier(head)
    if decision != "start":
        logger.info(
            f"dispatch_next_for_user: user={gates.user_id} lacks the Advanced tier "
            f"in org={head.organization_id}, session={head.session_id}: {decision}"
        )
    return decision, pending


async def _send_back_advanced(
    head: ChatSessionInfo, pending: ChatMessage, reason: str
) -> bool:
    """Close ``pending``, a queued Advanced turn that may not start in its
    team, saying ``reason`` in its chat. False when it still waits, as the reason
    couldn't be saved, or is no longer what the session is queued for: started,
    cancelled, replaced, or moved to another connection since it was read. The chat is never claimed for
    this, so a failure or a cancel on the way leaves it queued, not running. No
    subtask holds a place to give back here: only a person's own message
    carries a model tier."""
    if pending.id is None:
        return False
    try:
        # Under the lock a waiter reads under: it never sees idle without the note.
        async with _get_session_lock(head.session_id) as locked:
            if not locked or not await chat_db().close_queued_chat_turn(
                session_id=head.session_id,
                message_id=pending.id,
                route=head.metadata.llm_auth_provider,
                closing_id=str(uuid.uuid5(_CLOSING_ROWS, pending.id)),
                content=reason,
                metadata={_REFUSED_KEY: True},
            ):
                return False
            await invalidate_session_cache(head.session_id)
    except Exception:
        logger.exception(
            f"dispatch_next_for_user: could not send back the turn of "
            f"session={head.session_id}, leaving it queued"
        )
        return False
    return True


class _UserGates:
    """The per-user checks, made once per pass over the queue however many
    queued sessions are tried."""

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        # Keyed by the organization too: queued chats can be in several.
        self._refusals: dict[
            tuple[CopilotLlmAuthProvider, str | None], TurnRefusal | None
        ] = {}
        self._advanced: dict[str | None, StartDecision] = {}

    async def route_open(
        self, route: CopilotLlmAuthProvider, head: ChatSessionInfo
    ) -> bool:
        """Raises :class:`_QueueOnHold` when the gate could not read the user's
        state, which leaves the whole queue for the next tick.

        A usage limit keeps the turn queued; PostHog hears of it once per pass,
        for the first turn it held back."""
        key = (route, head.organization_id)
        if key not in self._refusals:
            check = await turn_refusal(self.user_id, route, head.organization_id)
            refusal = check.refusal
            self._refusals[key] = refusal
            if refusal is not None:
                await _track_queued_refusal(self.user_id, refusal, head)
        refusal = self._refusals[key]
        if refusal is None:
            return True
        if refusal.transient:
            raise _QueueOnHold(refusal.reason)
        logger.info(f"dispatch_next_for_user: user={self.user_id} {refusal.reason}")
        return False

    async def advanced_tier(self, head: ChatSessionInfo) -> StartDecision:
        """What becomes of an Advanced turn on AutoGPT's own connection in
        ``head``'s organization. An answer that can't be read keeps it waiting."""
        org_id = head.organization_id
        if org_id not in self._advanced:
            try:
                verdict = await advanced_tier_verdict(self.user_id, org_id, "platform")
                if verdict.granted:
                    self._advanced[org_id] = "start"
                elif verdict.no_access:
                    self._advanced[org_id] = "no_access"
                elif verdict.by_org_plan:
                    self._advanced[org_id] = "team_lacks_advanced"
                else:
                    self._advanced[org_id] = "wait"
            except Exception:
                logger.warning(
                    "dispatch_next_for_user: could not resolve the Advanced "
                    f"entitlement for user={self.user_id} in org={org_id}",
                    exc_info=True,
                )
                self._advanced[org_id] = "wait"
        return self._advanced[org_id]


async def _track_queued_refusal(
    user_id: str, refusal: "TurnRefusal", head: ChatSessionInfo
) -> None:
    """``chat_blocked`` for the queued turn a usage window held back, marked
    impersonated as that turn was when it was queued: this pass runs in the
    context of whichever turn just ended, which may not be the same."""
    if refusal.kind != "usage" or refusal.window is None:
        return  # Not a usage limit: nothing to send, so nothing to read.
    token = posthog_client.set_impersonated(await _queued_by_admin(head.session_id))
    try:
        track_turn_refusal(
            user_id, refusal, surface=_queued_surface(head), outcome="queued"
        )
    finally:
        posthog_client.reset_impersonated(token)


async def _queued_by_admin(session_id: str) -> bool:
    """Whether an admin acting as the user queued the turn waiting in
    *session_id*, as its row recorded it; False when the row can't be read."""
    try:
        pending = await chat_db().get_queued_chat_message(session_id)
    except Exception:
        logger.warning(
            f"dispatch_next_for_user: could not read the queued turn of "
            f"session={session_id}",
            exc_info=True,
        )
        return False
    return pending is not None and (pending.metadata or {}).get("impersonated") is True


class _QueueOnHold(Exception):
    """Nothing is promoted this tick: the user's state could not be read."""


def _queued_surface(session: ChatSessionInfo) -> BlockedSurface:
    """Where a queued turn came from: a chat bot's chat, the user's own chat,
    or work another session or a workflow started."""
    if session.metadata.source_platform:
        return "chat_bot"
    return "chat" if is_users_own_chat(session) else "background"


def is_users_own_chat(session: ChatSessionInfo) -> bool:
    """A chat the user opened themselves, not one another session or a graph
    started. Its turns are roots, so a wake there whose envelope was lost can
    start as one; elsewhere nothing on the row bounds what the call held."""
    return (
        session.metadata.origin == "interactive"
        and session.metadata.delegated_by_session_id is None
    )


def wakes_sub_work(session: ChatSessionInfo) -> bool:
    """An approval wake or a spawned child here is the sub-work of the session
    that opened this one, so it is admitted within the user's reserve."""
    return session.metadata.delegated_by_session_id is not None


async def _refuse_queued_turn(
    head: ChatSessionInfo,
    reason: str,
    *,
    tree_id: str | None = None,
    release: TurnEnvelope | None = None,
) -> None:
    """Close a promoted turn that may not start: say why in its thread, free
    its slot, which a failed post must not keep, and give back ``release``'s
    node: the node a queued child was admitted with."""
    try:
        await post_refusal(head.session_id, reason, tree_id=tree_id)
    except Exception:
        # Not raised: the drain goes on, and the next queued turn takes the slot.
        logger.exception(
            f"dispatch_next_for_user: could not post why session={head.session_id} "
            "was not started"
        )
    finally:
        try:
            await chat_db().update_chat_session_status(
                session_id=head.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_IDLE,
            )
            await invalidate_session_cache(head.session_id)
        finally:
            if release is not None:
                await release_turn(release)


async def post_refusal(
    session_id: str,
    reason: str,
    *,
    message_id: str | None = None,
    tree_id: str | None = None,
) -> None:
    """Say in the thread why a turn that was waiting will not start. ``tree_id``
    is the tree it would have run in, when it was given one."""
    await append_and_save_message(
        session_id,
        ChatMessage(
            id=message_id,
            role="assistant",
            content=reason,
            metadata=_refusal(tree_id),
        ),
    )


def _refusal(tree_id: str | None) -> dict[str, Any]:
    return {_REFUSED_KEY: True, **({TREE_KEY: tree_id} if tree_id else {})}


def queued_turn_refusal(session: ChatSession) -> str | None:
    """Why a waiting turn was not started, if its thread ends that way."""
    last = session.messages[-1] if session.messages else None
    return last.content if last is not None and is_refusal_note(last) else None


def is_refusal_note(message: ChatMessage) -> bool:
    """The note a waiting turn leaves in its thread when it is not started."""
    return bool((message.metadata or {}).get(_REFUSED_KEY))


def _is_spawned(pending: ChatMessage) -> bool:
    """A queued child: it carries the envelope admitted for it, where a typed
    message carries none and a wake carries its holding turn's."""
    # Local: the gate imports this module back.
    from backend.copilot.gate.held import is_answer_row

    return ENVELOPE_KEY in (pending.metadata or {}) and not is_answer_row(pending)


def _child_node(metadata: Mapping[str, Any]) -> TurnEnvelope | None:
    """The node a queued child holds on its tree, found by its stored tree id
    when the envelope itself no longer parses."""
    envelope = _stored_envelope(metadata)
    if envelope is not None:
        return envelope
    tree_id = metadata.get(TREE_KEY)
    # A child is never a root, so depth 1 is enough for release_turn to act.
    return TurnEnvelope(tree_id=tree_id, depth=1) if isinstance(tree_id, str) else None


def _stored_envelope(metadata: Mapping[str, Any]) -> TurnEnvelope | None:
    """The envelope a wake or a child was queued under. One that no longer
    parses (a schema change between deploys) counts as unrecorded."""
    stored = metadata.get(ENVELOPE_KEY)
    if not stored:
        return None
    try:
        return TurnEnvelope.model_validate(stored)
    except ValidationError:
        logger.warning("dispatch_next_for_user: a stored envelope did not parse")
        return None


def _promotion_permissions(
    head: ChatSessionInfo, metadata: Mapping[str, Any], *, spawned: bool
) -> CopilotPermissions | None:
    """The session's permissions as they are now, never looser than the ones
    stored at enqueue. Those are the session's own, so a value that no longer
    parses is read afresh; a child's are its spawner's, so it refuses instead."""
    current = resolve_session_permissions(head)
    stored = metadata.get("permissions")
    if not stored:
        return current
    try:
        queued = CopilotPermissions.model_validate(stored)
    except ValidationError:
        if spawned:
            raise TreeRefusal(UNREADABLE_SPAWN)
        logger.warning(
            f"dispatch_next_for_user: stored permissions on session={head.session_id} "
            "did not parse; using the session's current ones"
        )
        return current
    return (
        queued
        if current is None
        else queued.merged_with_parent(current, ALL_TOOL_NAMES)
    )


TurnRefusalKind = Literal[
    "banned", "plan_ended", "codex_access", "no_plan", "usage", "outage"
]


class TurnRefusal(BaseModel):
    reason: str
    # What the owner could do about it, for callers that tell them: reconnect
    # the Codex route, choose a plan, wait for the usage window, or nothing
    # (a banned account, an organization waiting for its plan's renewal, or
    # an outage on our side).
    kind: TurnRefusalKind
    # The usage store was unreadable: an outage, not the user's state.
    transient: bool = False
    # Usage refusals only: the window that ran out ("daily", "weekly" or
    # "trial"), when it resets, and where the account stood against it.
    window: LimitWindow | None = None
    resets_at: datetime | None = None
    reading: LimitReading | None = None


class TurnCheck(BaseModel):
    """What :func:`turn_refusal` found for a turn."""

    # Why the turn may not start, or None when it may.
    refusal: TurnRefusal | None = None
    # The organization's plan was read and hasn't ended (or no team plan
    # counts). False when a ban stopped the check first, the plan has ended,
    # or the plan couldn't be read and the turn was let through anyway: the
    # scheduler starts a held turn's 90 days over only on a real reading.
    plan_live: bool = False


async def turn_refusal(
    user_id: str, llm_auth_provider: CopilotLlmAuthProvider, org_id: str | None
) -> TurnCheck:
    """Whether a turn billed to this route may start for this user in
    *org_id*, and whether its organization's plan was read as live.

    A ban or a closed account first, and a team organization whose plan has
    ended, on every route; then access (Codex entitlement, the platform
    paywall), then the platform route's usage: its daily and weekly windows and
    a trial's total budget. Lookup errors propagate, so each caller decides what
    an unknown means, except the plan's, which lets the turn through.
    """
    if await is_user_refused(user_id):
        return TurnCheck(
            refusal=TurnRefusal(reason="is banned or closed", kind="banned")
        )
    try:
        ended = await org_plan_has_ended(org_id)
    except Exception as exc:
        # As the HTTP gate does (``refuse_if_org_plan_ended``): an outage
        # must not lock an organization out. Held instead, a queued turn
        # would wait for another of the user's turns to end, as the queue
        # has no retry of its own, and the error would reach callers that
        # don't expect one from a ChatGPT or Microsoft 365 turn.
        logger.warning(f"Could not read whether the plan of org {org_id} ended: {exc}")
        return TurnCheck(
            refusal=await _access_or_usage_refusal(user_id, llm_auth_provider, org_id)
        )
    if ended:
        # Read-only until the plan is renewed, whatever the turn bills to.
        return TurnCheck(
            refusal=TurnRefusal(
                reason="works in an organization whose plan has ended",
                kind="plan_ended",
            )
        )
    return TurnCheck(
        refusal=await _access_or_usage_refusal(user_id, llm_auth_provider, org_id),
        plan_live=True,
    )


async def _access_or_usage_refusal(
    user_id: str, llm_auth_provider: CopilotLlmAuthProvider, org_id: str | None
) -> TurnRefusal | None:
    """What stops a turn once its organization isn't read-only: access to its
    route, then the platform route's usage."""
    if llm_auth_provider == "codex":
        if await has_codex_access(user_id):
            return None
        return TurnRefusal(reason="lacks Codex entitlement", kind="codex_access")
    if llm_auth_provider != "platform":
        return None
    if await is_user_paywalled(user_id, org_id):
        return TurnRefusal(reason="paywalled", kind="no_plan")
    cfg = ChatConfig()
    try:
        daily_limit, weekly_limit, usage_tier = await get_global_rate_limits(
            user_id,
            cfg.daily_cost_limit_microdollars,
            cfg.weekly_cost_limit_microdollars,
            org_id,
        )
        await check_rate_limit(
            user_id=user_id,
            daily_cost_limit=daily_limit,
            weekly_cost_limit=weekly_limit,
            expected_tier=usage_tier,
            org_id=org_id,
        )
    except RateLimitExceeded as exc:
        return TurnRefusal(
            reason=f"rate-limited ({exc})",
            kind="usage",
            window=exc.window,
            resets_at=exc.resets_at,
            reading=exc.reading,
        )
    except RateLimitUnavailable:
        return TurnRefusal(
            reason="has unreadable usage limits", kind="outage", transient=True
        )
    return None
