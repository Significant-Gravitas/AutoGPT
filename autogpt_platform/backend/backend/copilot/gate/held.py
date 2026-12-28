"""Held calls: what a parked call was, so its card's answer can finish it later.

A held call returns to the model at once, so the answer arrives after the turn
that made the call — often after it ended. The call is kept here exactly as
the model made it, and :func:`resolve_answered` runs it (or refuses it) at the
start of the chat's next turn, inside the engine, where the turn's sandbox and
tool bounds exist. Its result reaches the model as a user row naming the
original call. :func:`wake` starts that turn when none is running; a running
turn's end wakes it instead, once that turn has left its executor
(``stream_registry.mark_session_completed``). An answer on an idle chat waits
for the chat's last card, so a burst of answers starts one turn.

A tool outside ``TOOL_REGISTRY`` (an MCP tool the SDK engine registers, such
as Local PC computer use) runs through the handler the engine hands
:func:`resolve_answered`, wrapped as it registers it. Either kind runs with
the fold's pass for the card it read, which the call's gate spends just
before the call runs.
"""

import json
import logging
import uuid
from datetime import UTC, datetime
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Literal,
    Mapping,
)

from prisma.enums import ReviewStatus
from pydantic import BaseModel, Field, ValidationError

from backend.copilot import woken_turns
from backend.copilot.constants import (
    COPILOT_NODE_EXEC_ID_SEPARATOR,
    COPILOT_STEP_CARD_PREFIX,
)
from backend.copilot.context import replaying_bound_args
from backend.copilot.google_data_redaction import (
    is_google_call,
    is_google_output,
    remember_google_output,
)
from backend.copilot.limit_tracking import track_turn_cap
from backend.copilot.model import CHAT_STATUS_RUNNING, ChatSession
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.response_model import StreamStatus, StreamToolOutputAvailable
from backend.copilot.tasks.rows import SIGN_IN_TYPES
from backend.copilot.tasks.wake_line import wake_task_title
from backend.copilot.tool_image import HeldImage, ToolImage, parse_held_image
from backend.copilot.tree import HELD_IN_TREES_KEY, TreeRefusal, TurnEnvelope
from backend.copilot.trial_cost_context import TrialCostContext, restore_cost_context
from backend.data.db_accessors import chat_db, review_db
from backend.data.redis_client import get_redis_async
from backend.util.encryption import JSONCryptor

from . import declined
from . import review as review_store
from .headline import headline_for
from .policy import PARKABLE, effect_for
from .spent_approval import (
    EXPIRED,
    SPENT,
    UNCONFIRMED,
    FoldPass,
    SpentThenFailed,
    UnconfirmedSpend,
    expired,
    running,
)

if TYPE_CHECKING:
    from backend.api.features.graph_executions.review.model import (
        PendingHumanReviewModel,
    )
    from backend.copilot.model import ChatMessage
    from backend.copilot.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Outlives any card a user will still answer; the approval's own hour runs
# from the click, not from here.
_TTL_SECONDS = 30 * 24 * 60 * 60
_KEY = "copilot:gate:held:"
# Above the largest result either engine hands the model (the baseline's
# 100,000-character output cap plus the wrapper), so nothing is cut here.
_MAX_RESULT_CHARS = 120_000

Outcome = Literal["approved", "rejected", "expired", "closed", "unknown"]
# An MCP handler as the engine registers it: arguments in, MCP result out.
McpHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
# What a call that reached its run came to: its outcome, its output, and
# whether the call itself worked (a tool's error is still an "approved" run).
_Ran = tuple[Outcome, str, bool]
# An approved call, ready to run.
_Run = Callable[[], Awaitable[_Ran]]

WAKE_MESSAGE = "I answered an action that was waiting for my approval."
# Metadata on the user rows an answered card writes: the wake, and each result.
_WAKE_KEY = "held_calls_answered"
_RESULT_KEY = "held_call"
_RESULT_END = "\n</held_call_result>"
_RESEND = (
    "Nothing ran: the approved action's details were lost before it could run. "
    "Tell the user, and ask them to send the request again if it is still needed."
)
_NO_LONGER_OPEN = "Nothing ran: this card is no longer open."
_MAY_HAVE_RUN = (
    "The approved action may have run, but its result was lost before it "
    "reached you. Tell the user, and check the outcome before relying on it."
)


def is_answer_row(message: "ChatMessage") -> bool:
    """A user row the gate wrote for an answered card, not something the user typed."""
    return bool(message.metadata) and (
        _WAKE_KEY in message.metadata
        or _RESULT_KEY in message.metadata
        or message.metadata.get("background_task_stage") == "followup"
    )


def is_result_row(message: "ChatMessage") -> bool:
    """The late result of an answered card's call. Whichever turn runs next takes
    it up as it starts, so it never starts one itself."""
    return _RESULT_KEY in (message.metadata or {})


def answered_review_id(message: "ChatMessage") -> str | None:
    """The card a result row answers. The call's own tool result names it too."""
    return ((message.metadata or {}).get(_RESULT_KEY) or {}).get("review_id")


def answered_tool(message: "ChatMessage") -> str | None:
    """The tool whose call a result row is of."""
    return ((message.metadata or {}).get(_RESULT_KEY) or {}).get("tool_name")


def late_output(message: "ChatMessage") -> str:
    """What the call of a result row gave back, out of the tag around it."""
    return (message.content or "").partition("\n")[2].removesuffix(_RESULT_END)


class HeldResult(PendingMessage):
    """A late result is capped by the engine, as a direct one is, not by the
    32,000-character limit on a typed follow-up."""

    content: str = Field(min_length=1, max_length=_MAX_RESULT_CHARS)

    @staticmethod
    def carried_by(data: dict[str, Any]) -> bool:
        """Whether a buffered message's data is a held call's result."""
        return _RESULT_KEY in (data.get("metadata") or {})


class HeldCall(BaseModel):
    review_id: str
    tool_name: str
    tool_call_id: str
    args: dict[str, Any]
    # The args were resolved before the gate (file references expanded), so a
    # replay runs them as they are instead of resolving them a second time.
    args_bound: bool = False
    # What a rejection sets to ask for the rest of the chat; the tool when None.
    rule_key: str | None = None
    held_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Rebuilt from a card whose stored copy of the arguments no longer binds.
    lost: bool = False
    # The turn that held it. Its wake starts under this, re-checked against the
    # tree; a call rebuilt from its card has none and is not woken.
    envelope: TurnEnvelope | None = None
    cost_context: TrialCostContext | None = None
    # The card it waits on: the generation stamped on that card by the park
    # that opened it. A card's id is reused once the card is gone, so a card
    # of another generation is another call's. None on a record (and a card)
    # from before generations were kept.
    generation: str | None = None


def card_generation() -> str:
    """A new park's generation, unique to it: identical calls parked at once,
    or one parked just after an earlier card under the id was spent, never
    share one."""
    return uuid.uuid4().hex


def _generation_of(row: "PendingHumanReviewModel") -> str | None:
    payload = row.payload if isinstance(row.payload, dict) else {}
    generation = payload.get(review_store.HELD_GENERATION)
    return generation if isinstance(generation, str) else None


def _of_card(call: HeldCall, row: "PendingHumanReviewModel") -> bool:
    """Whether the held call is the one this card answers: the same
    generation. A record from before generations were kept pairs only with a
    card from before them too, never with a later card under the same id."""
    return call.generation == _generation_of(row)


def _field(call: HeldCall) -> str:
    """Where the call is held: its review id and its card's generation, so a
    held call for another card under the same id never shares the slot."""
    if call.generation is None:
        return call.review_id
    return f"{call.review_id}@{call.generation}"


async def remember(session_id: str, call: HeldCall) -> bool:
    """Hold the call under its card. Only ever adds: a call already held for
    that card stays as it is, and one held for another card is another
    call's. False means it could not be stored, so the call must not park."""
    return await _store(session_id, call, replace=False)


async def _rehold(session_id: str, call: HeldCall) -> bool:
    """Put back a call this fold claimed. Its slot is its park's alone, so
    all that can have been written there since the claim is a restore's copy
    of the card, which never runs (it has no cost context): the exact call
    replaces it."""
    return await _store(session_id, call, replace=True)


async def _store(session_id: str, call: HeldCall, *, replace: bool) -> bool:
    try:
        redis = await get_redis_async()
        # Encrypted: the arguments can hold a credential, and must stay exact
        # to match the approval, so they cannot be redacted like the card's.
        held = JSONCryptor().encrypt(call.model_dump(mode="json"))
        async with redis.pipeline(transaction=True) as pipe:
            if replace:
                pipe.hset(_key(session_id), _field(call), held)
            else:
                pipe.hsetnx(_key(session_id), _field(call), held)
            pipe.expire(_key(session_id), _TTL_SECONDS)
            await pipe.execute()
        return True
    except Exception:
        logger.warning(
            f"Gate could not store held call {call.review_id}", exc_info=True
        )
        return False


async def rule_key(session_id: str, review_id: str, tool_name: str) -> str:
    """What a rejection of this card sets to ask: its subject, else its tool."""
    call = _by_review_id(await _held(session_id)).get(review_id)
    return (call.rule_key if call else None) or tool_name


async def subject_keys(session_id: str, review_ids: list[str]) -> dict[str, str]:
    """The key each held card can set a rule on; a held read or a money card
    has none."""
    if not review_ids:
        return {}
    try:
        held = _by_review_id(await _held(session_id))
    except Exception:
        # The approval still lands; only the rule is lost.
        logger.warning(
            f"Held calls unreadable for session {session_id}; approving without a rule",
            exc_info=True,
        )
        return {}
    return {
        review_id: call.rule_key
        for review_id in review_ids
        if (call := held.get(review_id))
        and call.rule_key
        and (call.rule_key != call.tool_name or effect_for(call.tool_name) in PARKABLE)
    }


async def kept_for_its_card(user_id: str, session_id: str, call: HeldCall) -> bool:
    """Whether the card now open under the call's id is the one it was stored
    under. An identical call parked a moment before may have opened the card
    first, so this call's slot would never be answered: it is dropped, and
    the caller says the call is already waiting. Unreadable, it is kept."""
    try:
        rows = await review_db().get_reviews_by_node_exec_ids([call.review_id], user_id)
    except Exception:
        logger.warning(
            f"Gate could not read back review {call.review_id}", exc_info=True
        )
        return True
    card = rows.get(call.review_id)
    if card is None or _of_card(call, card):
        return True
    await forget(session_id, call)
    return False


async def card_call_id(user_id: str, session_id: str, review_id: str) -> str | None:
    """The call whose late result the card open under *review_id* delivers:
    the held call stored for that card. An identical call told the card is
    already waiting gets its answer through this one. None when the card or
    its call cannot be read, or the call has no id (an MCP tool's)."""
    try:
        rows = await review_db().get_reviews_by_node_exec_ids([review_id], user_id)
        held = await _held(session_id)
    except Exception:
        logger.warning(f"Gate could not read the call of card {review_id}")
        return None
    card = rows.get(review_id)
    if card is None:
        return None
    return next(
        (
            call.tool_call_id
            for call in held.values()
            if call.review_id == review_id
            and call.tool_call_id
            and _of_card(call, card)
        ),
        None,
    )


async def forget(session_id: str, call: HeldCall) -> None:
    """Drop a call whose card was never opened; nothing can answer it."""
    await _claim(session_id, call)


async def answered(user_id: str, session_id: str) -> list[HeldCall]:
    """Held calls whose card has been answered, oldest first. On the way it
    drops the held calls no card can answer any more (see :func:`_answered`)."""
    held = await _held(session_id)
    listed, strays = await _answered(user_id, session_id, held)
    for field in strays:
        logger.info(f"Held call {held[field].review_id} has no card; dropped")
        await _claim(session_id, held[field])
    return [held[field] for field, _ in listed]


async def answered_cards(
    user_id: str, session_id: str
) -> "list[PendingHumanReviewModel]":
    """The answered cards whose held calls have not run yet, oldest first."""
    held = await _held(session_id)
    listed, _ = await _answered(user_id, session_id, held)
    return [row for _, row in listed]


async def _answered(
    user_id: str, session_id: str, held: dict[str, HeldCall]
) -> "tuple[list[tuple[str, PendingHumanReviewModel]], list[str]]":
    """The answered held calls with their cards, oldest first, and the held
    calls no card can answer any more: theirs is gone, or another park's
    (generations are never reused). Only those held for longer than an
    approval lasts count, so a park between storing its call and opening its
    card is never one."""
    if not held:
        return [], []
    try:
        rows = await review_db().get_reviews_by_node_exec_ids(
            list({call.review_id for call in held.values()}), user_id
        )
    except Exception:
        logger.warning(
            f"Gate could not read held calls for session {session_id}", exc_info=True
        )
        return [], []
    listed = sorted(
        (
            (field, row)
            for field, call in held.items()
            if (row := rows.get(call.review_id)) is not None
            and row.session_id == session_id
            and row.status != ReviewStatus.WAITING
            and _of_card(call, row)
        ),
        key=lambda answered: held[answered[0]].held_at,
    )
    stale = datetime.now(UTC) - review_store.APPROVAL_TTL
    strays = [
        field
        for field, call in held.items()
        if call.held_at < stale
        and ((row := rows.get(call.review_id)) is None or not _of_card(call, row))
    ]
    return listed, strays


async def resolve_answered(
    user_id: str | None,
    session: ChatSession,
    deliver: Callable[[PendingMessage], None],
    cap: Callable[[str], str] = lambda text: text,
    mcp_handlers: Mapping[str, McpHandler] | None = None,
) -> AsyncIterator[StreamStatus]:
    """Run every answered held call once and ``deliver`` its result as a user row.

    Yields a status before an approved call runs, which the engine streams:
    nothing else reaches the chat while it does. Call only once the turn's
    execution context is set. ``cap`` is the engine's own last step on a
    direct tool result, so a late one reads the same. ``mcp_handlers`` runs
    the engine's MCP tools outside ``TOOL_REGISTRY``. The HDEL claims the
    call, so two turns racing over one card cannot both run it; the gate
    spending the card as read, just before the call runs, is the second lock
    behind it.
    """
    if not user_id:
        return
    for call in await answered(user_id, session.session_id):
        try:
            rows = await review_db().get_reviews_by_node_exec_ids(
                [call.review_id], user_id
            )
        except Exception:
            logger.warning(f"Held call {call.review_id} unreadable", exc_info=True)
            continue
        row = rows.get(call.review_id)
        if row is not None and not _of_card(call, row):
            # A later card under the id is another call's; this call's is gone.
            row = None
        run = _due(user_id, session, call, row, mcp_handlers or {})
        # Before the claim: a stream closed at this yield leaves the call held.
        if run:
            yield StreamStatus(
                message=f"Running the action you approved: {_headline(call, row)}"
            )
        if not await _claim(session.session_id, call):
            continue
        try:
            await _resolve(user_id, session, call, row, run, deliver, cap)
        except SpentThenFailed:
            recovered = await _recover(user_id, session.session_id, call, row, "spent")
        except UnconfirmedSpend:
            recovered = await _recover(
                user_id, session.session_id, call, row, "unconfirmed"
            )
        except Exception:
            recovered = await _recover(
                user_id, session.session_id, call, row, "unspent"
            )
        else:
            continue
        for result in recovered:
            deliver(result)


async def wake(
    user_id: str,
    session_id: str,
    answered_rows: "Iterable[PendingHumanReviewModel]" = (),
    *,
    until_last: bool = False,
) -> bool:
    """Start a turn to carry answered cards, if the chat is idle.

    Best effort: a running turn's end calls this again, and any later turn
    folds the results in anyway. ``answered_rows`` are the cards just
    answered; one whose held call is gone from Redis is restored from its row.
    ``until_last`` is an answer's wake: on an idle chat it starts nothing while
    another card still waits, and returns False.
    """
    # Deferred: the executor utilities import the tool registry.
    from backend.copilot.active_turns import (
        ConcurrentTurnLimitError,
        acquire_turn_slot,
        get_delegated_turn_limit,
        get_inflight_turn_limit,
    )
    from backend.copilot.executor.utils import dispatch_turn
    from backend.copilot.model import ChatMessage, append_and_save_message
    from backend.copilot.session_permissions import resolve_session_permissions
    from backend.copilot.turn_queue import (
        UNRECORDED_WAKE,
        WAKE_LATER,
        InflightCapExceeded,
        is_users_own_chat,
        post_refusal,
        try_enqueue_turn,
        wakes_sub_work,
    )

    try:
        await _restore(user_id, session_id, answered_rows)
        calls = await answered(user_id, session_id)
        if not calls:
            return True
        # One wake per set of answered cards: a turn that died before its fold
        # must not be woken again for the same cards, turn after failed turn.
        wake_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                # By held call, not review id: a card proposed again under a
                # spent card's id is a new answer, with a turn of its own.
                f"{session_id}:" + ",".join(sorted(_field(c) for c in calls)),
            )
        )
        info = await chat_db().get_chat_session_metadata(session_id)
        # A reset removed the chat: nothing runs in it again.
        if info is None or info.user_id != user_id or info.archived_at is not None:
            return True
        waiting = await _waiting(user_id, session_id)
        # A running turn's end carries the answers whatever still waits.
        if until_last and waiting and info.chat_status != CHAT_STATUS_RUNNING:
            logger.info(f"Held calls in {session_id} wait for {waiting} more answers")
            return False
        # A turn now would run over the question; the answer's turn runs these
        # cards first.
        if info.metadata.pending_question is not None:
            logger.info(f"Held calls in {session_id} wait for its open question")
            return True
        message = _wake_message(
            waiting,
            await wake_task_title(
                user_id, session_id, [(c.review_id, c.tool_call_id) for c in calls]
            ),
        )
        refusal_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{wake_id}:refused"))
        # The turn runs with the latest one's details, so a refusal is about that
        # one, and its note names that one's tree only.
        latest = max(calls, key=lambda c: c.held_at)
        envelope = latest.envelope
        if envelope is None and not is_users_own_chat(info):
            # Deriving one from the turn that just ended would run the approved
            # action under that turn's limits, not the ones it was held under.
            await post_refusal(session_id, UNRECORDED_WAKE, message_id=refusal_id)
            return True
        if latest.cost_context is None or latest.cost_context.user_id != user_id:
            await post_refusal(
                session_id, _RESEND, message_id=refusal_id, tree_id=_tree_of(latest)
            )
            return True
        permissions = resolve_session_permissions(info)
        # Kept for a wake that ends without a result: refused, or held again.
        metadata = {
            _WAKE_KEY: True,
            HELD_IN_TREES_KEY: [_tree_of(call) for call in calls],
        }
        capacity = get_delegated_turn_limit() if wakes_sub_work(info) else None
        with restore_cost_context(user_id, latest.cost_context):
            try:
                async with acquire_turn_slot(
                    user_id, session_id, capacity=capacity
                ) as slot:
                    # Not admitted: a turn is already running, and its end wakes us.
                    if not slot.admitted:
                        return True
                    if (
                        await append_and_save_message(
                            session_id,
                            ChatMessage(
                                id=wake_id,
                                role="user",
                                content=message,
                                metadata=metadata,
                                # The user's own turn, in their own chat.
                                author_user_id=user_id,
                            ),
                        )
                        is None
                    ):
                        return True
                    turn_id = str(uuid.uuid4())
                    await dispatch_turn(
                        slot,
                        session_id=session_id,
                        user_id=user_id,
                        turn_id=turn_id,
                        message=message,
                        organization_id=info.organization_id,
                        team_id=info.team_id,
                        llm_auth_provider=info.metadata.llm_auth_provider,
                        llm_credential_id=info.metadata.llm_credential_id,
                        permissions=permissions,
                        message_metadata=metadata,
                        envelope=envelope,
                        # Lost in the user's own chat: a root, as their message would be.
                        root=envelope is None,
                    )
                    # A channel that answered one of these follows this turn.
                    await woken_turns.record(
                        session_id, [c.review_id for c in calls], turn_id
                    )
            except ConcurrentTurnLimitError as running_cap:
                await try_enqueue_turn(
                    user_id=user_id,
                    inflight_cap=get_inflight_turn_limit(),
                    session_id=session_id,
                    message=message,
                    message_id=wake_id,
                    message_metadata=metadata,
                    organization_id=info.organization_id,
                    team_id=info.team_id,
                    llm_auth_provider=info.metadata.llm_auth_provider,
                    llm_credential_id=info.metadata.llm_credential_id,
                    permissions=(
                        permissions.model_dump(exclude_none=True)
                        if permissions
                        else None
                    ),
                    envelope=envelope,
                )
                track_turn_cap(
                    user_id, running_cap, surface="background", outcome="queued"
                )
            except TreeRefusal as refused:
                await post_refusal(
                    session_id,
                    f"{refused.message} {WAKE_LATER}",
                    message_id=refusal_id,
                    tree_id=_tree_of(latest),
                )
    except InflightCapExceeded as inflight_cap:
        track_turn_cap(user_id, inflight_cap, surface="background", outcome="refused")
        logger.info(f"Held calls in {session_id} wait for the user's next turn")
    except Exception:
        logger.warning(f"Could not wake session {session_id}", exc_info=True)
    return True


def _tree_of(call: HeldCall) -> str | None:
    return call.envelope.tree_id if call.envelope is not None else None


def _wake_message(waiting: int, task_title: str | None = None) -> str:
    """The wake row, which tells the model how many of its cards are unanswered
    and, while tasks are on, which task the answers belong to."""
    line = WAKE_MESSAGE
    if waiting:
        more = "1 more still waits" if waiting == 1 else f"{waiting} more still wait"
        line = f"{WAKE_MESSAGE} {more} for my answer."
    if task_title is None:
        return line
    return f'Answers came in for the task "{task_title}". {line}'


async def _waiting(user_id: str, session_id: str) -> int:
    """The chat's held calls still waiting for an answer."""
    try:
        rows = await review_db().get_pending_reviews_for_chat_session(
            session_id, user_id
        )
    except Exception:
        # Unreadable counts as none, so an answer still wakes its turn.
        logger.warning(f"Waiting cards in {session_id} unreadable", exc_info=True)
        return 0
    gate_prefix = review_store.node_id_for("")
    # A workflow step's card resumes its run, not this chat, and leaves by the
    # run page or a stopped run, neither of which wakes the chat.
    return sum(
        1
        for row in rows
        if row.node_exec_id.startswith(gate_prefix)
        and not row.node_exec_id.startswith(COPILOT_STEP_CARD_PREFIX)
    )


async def _resolve(
    user_id: str,
    session: ChatSession,
    call: HeldCall,
    row: "PendingHumanReviewModel | None",
    run: _Run | None,
    deliver: Callable[[PendingMessage], None],
    cap: Callable[[str], str],
) -> None:
    if call.cost_context is None or call.cost_context.user_id != user_id:
        if row is not None:
            await review_store.discard(row, user_id)
        deliver(_result_row(call, _RESEND, "closed"))
        return
    worked: bool | None = None
    with restore_cost_context(user_id, call.cost_context):
        if run:
            outcome, output, worked = await run()
        else:
            outcome, output = await _settled(user_id, session, call, row)
    try:
        _deliver(call, row, outcome, output, deliver, cap, worked)
    except Exception as failed:
        # Only a run on a spent approval, or a released read, is approved.
        if outcome == "approved":
            raise SpentThenFailed(call.review_id) from failed
        raise


def _deliver(
    call: HeldCall,
    row: "PendingHumanReviewModel | None",
    outcome: Outcome,
    output: str,
    deliver: Callable[[PendingMessage], None],
    cap: Callable[[str], str],
    worked: bool | None = None,
) -> None:
    shown = _card_copy(row)
    succeeded = worked if outcome == "approved" else None
    google_data = is_google_call(call.args) or is_google_output(output)
    image_result = parse_held_image(output) if outcome == "approved" else None
    if image_result is not None:
        output = image_result.text
    try:
        deliver(
            _result_row(
                call,
                cap(output),
                outcome,
                shown,
                google_data,
                image=image_result.image if image_result else None,
                succeeded=succeeded,
            )
        )
    except Exception:
        # The outcome is known and may be a refusal; only the engine's cut
        # failed, so deliver it trimmed rather than let recovery guess.
        logger.warning(f"Could not cap held result {call.review_id}", exc_info=True)
        deliver(
            _result_row(
                call,
                output[: _MAX_RESULT_CHARS // 2],
                outcome,
                shown,
                google_data,
                image=image_result.image if image_result else None,
                succeeded=succeeded,
            )
        )


async def _recover(
    user_id: str,
    session_id: str,
    call: HeldCall,
    row: "PendingHumanReviewModel | None",
    spend: Literal["spent", "unconfirmed", "unspent"],
) -> list[PendingMessage]:
    """``_resolve`` failed. What the chat hears goes by how far the fold got
    with the approval (``spend``), never by a guess from the card alone. The
    card is looked up again only when nothing was spent::

        spend        card the fold read     no card, or a later    lookup
                     still stands           one under the id       fails
        -----------  ---------------------  ---------------------  ---------------
        unspent      held again; the next   "no longer open";      "propose it
                     turn runs it           not held               again"
        unconfirmed  "propose it again", not held: nothing ran, and proposed
                     again it runs on an approval that still stands or asks
                     afresh (no lookup)
        spent        "may have run", outcome ``unknown``, not held (no
                     lookup: the spend deleted exactly the card read)

    ``spent`` is :class:`SpentThenFailed` (the gate's spend went through, then
    the call or its delivery failed), ``unconfirmed`` is
    :class:`UnconfirmedSpend` (the spend itself failed), and ``unspent`` is
    any other failure. A call is held again only where a later turn will find
    it: a held call whose card is gone is never answered.
    """
    logger.warning(f"Held call {call.review_id} not delivered ({spend})", exc_info=True)
    if spend == "spent":
        return [_result_row(call, _MAY_HAVE_RUN, "unknown")]
    if spend == "unconfirmed":
        return [_result_row(call, UNCONFIRMED, "closed")]
    try:
        rows = await review_db().get_reviews_by_node_exec_ids([call.review_id], user_id)
    except Exception:
        return [_result_row(call, UNCONFIRMED, "closed")]
    current = rows.get(call.review_id)
    if current is None or row is None or current.created_at != row.created_at:
        return [_result_row(call, _NO_LONGER_OPEN, "closed")]
    if await _rehold(session_id, call):
        return []
    return [_result_row(call, UNCONFIRMED, "closed")]


def _result_row(
    call: HeldCall,
    output: str,
    outcome: Outcome,
    shown: dict[str, Any] | None = None,
    google_data: bool = False,
    image: ToolImage | None = None,
    succeeded: bool | None = None,
) -> PendingMessage:
    """``succeeded`` is set on a call that ran: whether it worked, which the
    task keeper counts as sent or failed. Rows of calls that did not run, or
    may have, leave it out."""
    content = (
        f'<held_call_result tool="{call.tool_name}" '
        f'tool_call_id="{call.tool_call_id}" review_id="{call.review_id}">\n'
        f"{output}{_RESULT_END}"
    )
    # A user row, not a tool result, so the traces cannot tie it to a Google
    # call, and its cut may no longer parse: remember it as delivered.
    if google_data:
        remember_google_output(content)
    return HeldResult(
        model_image=image,
        content=content,
        metadata={
            _RESULT_KEY: {
                "review_id": call.review_id,
                "tool_name": call.tool_name,
                "tool_call_id": call.tool_call_id,
                # The chain row shows the answer without parsing the text.
                "outcome": outcome,
                **({} if succeeded is None else {"succeeded": succeeded}),
                **(shown or {}),
            },
            HELD_IN_TREES_KEY: [_tree_of(call)],
        },
    )


def _card_copy(card: "PendingHumanReviewModel | None") -> dict[str, Any]:
    """The arguments as the card showed them, redacted and clipped by
    ``review_payload``, for the chain row once the card itself is consumed.
    A card for the rest of the chat was about more than its one call, so it
    leaves none."""
    if card is not None and review_store.approve_covers_chat(card):
        return {}
    payload = card.payload if card and isinstance(card.payload, dict) else {}
    keys = ("arguments", "fields", "clipped", "shown")
    return {k: payload[k] for k in keys if k in payload}


def _due(
    user_id: str,
    session: ChatSession,
    call: HeldCall,
    row: "PendingHumanReviewModel | None",
    mcp_handlers: Mapping[str, McpHandler],
) -> _Run | None:
    """How an answered card's approved call runs; None when it runs nothing,
    which :func:`_resolve` then says."""
    from backend.copilot.tools import get_tool

    from .reads import is_held_read

    if (
        row is None
        or row.status != ReviewStatus.APPROVED
        or is_held_read(call.review_id)
        or expired(row)
        or call.lost
        or call.cost_context is None
        or call.cost_context.user_id != user_id
    ):
        return None
    tool = get_tool(call.tool_name)
    if tool is not None:
        return partial(_run, user_id, session, call, row, tool)
    handler = mcp_handlers.get(call.tool_name)
    if handler is not None:
        return partial(_run_handler, user_id, call, row, handler)
    return None


async def _settled(
    user_id: str,
    session: ChatSession,
    call: HeldCall,
    row: "PendingHumanReviewModel | None",
) -> tuple[Outcome, str]:
    """What an answered card delivers when its call does not run."""
    # Deferred: reads imports this package's __init__, which imports this module.
    from .reads import answered_read, is_held_read

    if row is None or row.status == ReviewStatus.WAITING:
        return "closed", _NO_LONGER_OPEN
    if is_held_read(call.review_id):
        return await answered_read(user_id, row)
    if row.status == ReviewStatus.REJECTED:
        await review_store.discard(row, user_id)
        await declined.decline(
            session, user_id, call.rule_key or call.tool_name, call.args, row
        )
        return "rejected", (
            "Nothing ran: the user declined this action. Do not retry it or "
            "reach the same effect another way."
        )
    await review_store.discard(row, user_id)
    if expired(row):
        return "expired", EXPIRED
    if call.lost:
        return "closed", _RESEND
    return "closed", "Nothing ran: this tool no longer exists."


def _headline(call: HeldCall, row: "PendingHumanReviewModel | None") -> str:
    """The card's own headline, which the user approved."""
    payload = row.payload if row and isinstance(row.payload, dict) else {}
    if "headline" in payload:
        return review_store.payload_headline(payload)
    return headline_for(call.tool_name, call.args).text


async def _run(
    user_id: str,
    session: ChatSession,
    call: HeldCall,
    row: "PendingHumanReviewModel",
    tool: "BaseTool",
) -> _Ran:
    async def invoke() -> tuple[bool, Callable[[], _Ran]]:
        with replaying_bound_args(call.args_bound):
            result = await tool.execute(
                user_id, session, call.tool_call_id, **call.args
            )
        return result.success, lambda: _tool_outcome(result)

    return await _with_pass(user_id, call, row, invoke)


async def _with_pass(
    user_id: str,
    call: HeldCall,
    row: "PendingHumanReviewModel",
    invoke: Callable[[], Awaitable[tuple[bool, Callable[[], _Ran]]]],
) -> _Ran:
    """Run the call with a pass for the card the fold read, which its gate
    spends just before it runs; then say what it came to by how far the spend
    got. A failure after the spend may have run the call."""
    fold_pass = FoldPass(row)
    try:
        with running(call.review_id, fold_pass):
            succeeded, outcome = await invoke()
        return await _passed(user_id, call, fold_pass, outcome, succeeded)
    except (SpentThenFailed, UnconfirmedSpend):
        raise
    except Exception as failed:
        if fold_pass.use == "spent":
            raise SpentThenFailed(call.review_id) from failed
        raise


async def _passed(
    user_id: str,
    call: HeldCall,
    fold_pass: FoldPass,
    ran: Callable[[], _Ran],
    succeeded: bool,
) -> _Ran:
    """What the held call came to, by how far its gate got with the card. A
    call refused before its gate spent nothing, so it isn't approved and its
    approval stands for the call proposed again."""
    if fold_pass.use == "spent":
        return ran()
    if fold_pass.use == "unconfirmed":
        raise UnconfirmedSpend(call.review_id)
    if fold_pass.use == "expired":
        return "expired", EXPIRED, False
    if fold_pass.use == "missed":
        return "closed", SPENT, False
    if fold_pass.use == "unmatched" or succeeded:
        # It reached its gate with other arguments, or ran without reaching
        # one: either way it may have run without this card, which must not
        # then buy an identical call a run.
        logger.warning(
            f"Held call {call.review_id} may have run without spending its "
            f"approval ({fold_pass.use}); dropping the card"
        )
        await review_store.discard(fold_pass.card, user_id)
    return "closed", ran()[1], False


def _tool_outcome(result: StreamToolOutputAvailable) -> _Ran:
    worked = _tool_worked(result)
    if result.image is not None:
        text = (
            result.output
            if isinstance(result.output, str)
            else json.dumps(result.output, default=str)
        )
        image = HeldImage(text=text, image=result.image).model_dump_json()
        return "approved", image, worked
    if isinstance(result.output, str):
        return "approved", result.output, worked
    return "approved", json.dumps(result.output, default=str), worked


def _tool_worked(result: StreamToolOutputAvailable) -> bool:
    """Whether the call did what it was asked. In chat a tool's error, or its
    ask to sign in first, is a successful call carrying that response, so its
    type is read too."""
    if not result.success:
        return False
    output: Any = result.output
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return True
    kind = output.get("type") if isinstance(output, dict) else None
    if not isinstance(kind, str):
        return True
    return not (kind == "error" or kind.endswith("_error") or kind in SIGN_IN_TYPES)


async def _run_handler(
    user_id: str,
    call: HeldCall,
    row: "PendingHumanReviewModel",
    handler: McpHandler,
) -> _Ran:
    async def invoke() -> tuple[bool, Callable[[], _Ran]]:
        result = await handler(call.args)
        return not result.get("isError"), lambda: _handler_outcome(result)

    return await _with_pass(user_id, call, row, invoke)


def _handler_outcome(result: dict[str, Any]) -> _Ran:
    blocks = [b for b in result.get("content") or () if isinstance(b, dict)]
    text = "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
    images = [b for b in blocks if b.get("type") == "image" and b.get("data")]
    # A late result carries one image: the last that reads, which shows what
    # the call left on screen (a script's after, not its before). The rest
    # are named rather than dropped unsaid.
    shown = next(
        (image for image in map(_tool_image, reversed(images)) if image is not None),
        None,
    )
    if left_out := len(images) - (shown is not None):
        text += (
            f"\n\n({left_out} more image(s) from this call aren't shown: a result "
            "that waited for approval carries only its last. Take a fresh "
            "screenshot if you need one.)"
        )
    worked = not result.get("isError")
    if shown is None:
        return "approved", text, worked
    return "approved", HeldImage(text=text, image=shown).model_dump_json(), worked


def _tool_image(block: dict[str, Any]) -> ToolImage | None:
    try:
        return ToolImage.model_validate(
            {"mime_type": block.get("mimeType"), "data_base64": str(block["data"])}
        )
    except ValidationError:
        return None


async def _restore(
    user_id: str, session_id: str, rows: "Iterable[PendingHumanReviewModel]"
) -> None:
    gate_prefix = review_store.node_id_for("")
    rows = [r for r in rows if r.node_exec_id.startswith(gate_prefix)]
    if not rows:
        return
    held = (await _held(session_id)).values()
    for row in rows:
        if not any(c.review_id == row.node_exec_id and _of_card(c, row) for c in held):
            logger.warning(f"Held call {row.node_exec_id} restored from its card")
            await remember(session_id, _from_row(user_id, session_id, row))


def _from_row(
    user_id: str, session_id: str, row: "PendingHumanReviewModel"
) -> HeldCall:
    """The card stores a redacted, clipped copy; the review id is a hash of the
    exact arguments, so only a copy that hashes back to it may run."""
    tool_name = row.node_exec_id.removeprefix(review_store.node_id_for("")).rsplit(
        COPILOT_NODE_EXEC_ID_SEPARATOR, 1
    )[0]
    payload = row.payload if isinstance(row.payload, dict) else {}
    args = payload.get("arguments")
    if not isinstance(args, dict):
        args = {}
    intact = (
        review_store.review_id_for(session_id, user_id, tool_name, args)
        == row.node_exec_id
    )
    return HeldCall(
        review_id=row.node_exec_id,
        tool_name=tool_name,
        # The card keeps the call's id, so the late result still finds its row.
        tool_call_id=str(payload.get("tool_call_id") or ""),
        args=args if intact else {},
        held_at=row.created_at,
        lost=not intact,
        generation=_generation_of(row),
    )


async def _held(session_id: str) -> dict[str, HeldCall]:
    """The chat's held calls, by where each is held (see :func:`_field`)."""
    try:
        redis = await get_redis_async()
        raw = await redis.hgetall(_key(session_id))
    except Exception:
        logger.warning(
            f"Gate could not list held calls for session {session_id}", exc_info=True
        )
        return {}
    held: dict[str, HeldCall] = {}
    for key, value in raw.items():
        field = key.decode() if isinstance(key, bytes) else key
        stored = value.decode() if isinstance(value, bytes) else value
        try:
            held[field] = HeldCall.model_validate(JSONCryptor().decrypt(stored))
        except ValidationError:
            # Unreadable is the same as gone: the answer restores it from its card.
            logger.warning(f"Gate could not read held call {field}")
    return held


async def _claim(session_id: str, call: HeldCall) -> bool:
    """Take this very held call: one held for another card under the same
    review id sits in its own slot, so it is never taken in its place."""
    try:
        redis = await get_redis_async()
        return await redis.hdel(_key(session_id), _field(call)) == 1
    except Exception:
        logger.warning(
            f"Gate could not claim held call {call.review_id}", exc_info=True
        )
        return False


def _by_review_id(held: dict[str, HeldCall]) -> dict[str, HeldCall]:
    """One held call per review id: every call under one id has the same
    arguments, so the same subject, but a restore's copy of the card keeps no
    rule key, so a call that has one is preferred."""
    by_id: dict[str, HeldCall] = {}
    for call in held.values():
        kept = by_id.get(call.review_id)
        if kept is None or (kept.rule_key is None and call.rule_key is not None):
            by_id[call.review_id] = call
    return by_id


def _key(session_id: str) -> str:
    return f"{_KEY}{session_id}"
