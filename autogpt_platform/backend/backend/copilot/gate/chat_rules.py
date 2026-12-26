"""Chat rules: the user's own word on a subject from now on.

A rejection sets ``ask``, but for a shell command, which is kept by itself
(``declined``); a card answered with a rule sets ``allow`` or ``judge``. A rule
holds in its chat, or wider when the user picks a scope: every
chat with that Expert (or with Otto), or every Expert on their team. The
narrowest rule on record decides, and the latest answer replaces a rule.

A rule, an ``ask`` included, counts only for the person who gave it: in a chat
several people talk in, each turn acts as its sender, who answers for their own
accounts and spending.
"""

import logging
from datetime import UTC, date, datetime, timedelta
from typing import Collection, Literal, Mapping, get_args

from prisma.enums import ReviewStatus
from pydantic import BaseModel, ConfigDict

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.gate.review import subject_key
from backend.copilot.model import ChatSessionInfo, get_chat_session_metadata
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import string_compare_and_set

logger = logging.getLogger(__name__)

ChatRule = Literal["allow", "judge", "ask"]
_RULES: dict[str, ChatRule] = {rule: rule for rule in get_args(ChatRule)}
Scope = Literal["chat", "expert", "team"]
# From the narrowest to the widest.
_SCOPES: tuple[Scope, ...] = get_args(Scope)
_WIDER: tuple[Literal["expert", "team"], ...] = ("expert", "team")

# Outlives any chat anyone is still in; dead chats expire out of Redis.
_TTL_SECONDS = 90 * 24 * 60 * 60
# How long rules that name no person were stored for, which dates them: it must
# stay as it was then, whatever _TTL_SECONDS becomes. The last one expires 90
# days after the upgrade that named them; then this and _unnamed_rule can go.
_UNNAMED_TTL_SECONDS = 90 * 24 * 60 * 60
_ASK_KEY = "copilot:gate:ask:"
# Otto's own chats have no expert id; their rules share one key.
_OTTO = "otto"

DECLINED = "You declined this action earlier in this chat."
# An outage asks rather than runs, but must not claim the user said no.
UNREADABLE = (
    "Your earlier decisions in this chat could not be checked, so this action "
    "needs your approval."
)


class RuleHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    rule: ChatRule | Literal["unreadable"]
    scope: Scope = "chat"
    since: date | None = None
    otto: bool = False

    @property
    def reason(self) -> str:
        if self.rule == "unreadable":
            return UNREADABLE
        if self.scope == "chat" or self.since is None:
            return DECLINED
        when = f"{self.since.day} {self.since:%b}"
        if self.scope == "team":
            return f"You declined this for every Expert on your team on {when}."
        who = AUTOPILOT_NAME if self.otto else "this Expert"
        return f"You declined this in every chat with {who} on {when}."


async def set_ask(
    session_id: str,
    rule_key: str,
    user_id: str,
    expert_id: str | None,
    *,
    expert_known: bool = True,
    this_chat_only: bool = False,
) -> None:
    """Only the user's answer on a card replaces an ask, so re-proposing the
    call with a space added to its arguments cannot buy a fresh verdict.

    A rejection also revokes every wider rule that would have run the call.
    Without *expert_known* the Expert's is left alone: no *expert_id* means
    Otto, and the chat may not be with Otto. None would have run it in a chat
    with an expert a team owns (``this_chat_only``).
    """
    await set_rule(session_id, user_id, rule_key, "ask")
    if this_chat_only:
        return
    for scope in _WIDER:
        if scope == "expert" and not expert_known:
            continue
        key = _scoped_key(scope, user_id, expert_id, rule_key)
        try:
            redis = await get_redis_async()
            held = await redis.get(key) is not None
        except Exception:
            logger.warning(
                f"Gate could not check {scope} rules for user {user_id}",
                exc_info=True,
            )
            continue
        if held:
            await _set_scoped(key, "ask")


async def take_back_allow(
    session_id: str,
    rule_key: str,
    user_id: str,
    expert_id: str | None,
    *,
    this_chat_only: bool = False,
) -> None:
    """After a rejection that sets no ``ask``: a rule that would have run the call no
    longer runs others in this chat unseen. They go to the supervisor. A wider rule
    stands in the other chats, where nothing was rejected."""
    hit = await rule_for(
        session_id, rule_key, user_id, expert_id, this_chat_only=this_chat_only
    )
    if hit is not None and hit.rule in ("allow", "unreadable"):
        await set_rule(session_id, user_id, rule_key, "judge")


class _Stored(BaseModel):
    """A rule as it is on record."""

    model_config = ConfigDict(frozen=True)

    key: str
    scope: Scope
    value: str

    @property
    def rule(self) -> ChatRule:
        # A wider one is followed by the day it was given.
        return _RULES.get(self.value.partition(" ")[0], "ask")

    @property
    def is_yes(self) -> bool:
        """The user's own, or theirs to the supervisor's judgement."""
        return self.rule != "ask"


async def yes_reaches(
    session_id: str,
    rule_keys: Collection[str],
    user_id: str,
    expert_id: str | None,
    *,
    this_chat_only: bool = False,
) -> Scope | None:
    """How far the user's yes on any of these subjects reaches from this chat: the
    widest scope one is on record at, None where every one of them asks. Raises where
    that can't be read."""
    up_to: Scope = "chat" if this_chat_only else "team"
    stored = await _stored([(session_id, expert_id)], rule_keys, user_id, up_to)
    return next((one.scope for one in reversed(stored) if one.is_yes), None)


async def rule_reaches(
    session_id: str,
    rule_key: str,
    user_id: str,
    expert_id: str | None,
    *,
    this_chat_only: bool = False,
) -> Scope | None:
    """How far the rule this chat goes by on the subject holds in the user's other chats:
    to the widest one that says the same, short of one that says otherwise. None without
    a rule. Raises where that can't be read."""
    up_to: Scope = "chat" if this_chat_only else "team"
    reach: Scope | None = None
    rule: ChatRule | None = None
    for one in await _stored([(session_id, expert_id)], [rule_key], user_id, up_to):
        if rule not in (None, one.rule):
            break
        rule, reach = one.rule, one.scope
    return reach


async def take_back(
    chats: Collection[tuple[str, str | None]],
    rule_keys: Collection[str],
    user_id: str,
    *,
    up_to: Scope,
) -> None:
    """Take back the user's yes on these subjects in *chats*, each named by its id and its
    Expert's, and at the wider scopes *up_to* that one: a call then asks as if they had
    never answered. An ``ask`` on record stays, one given just now included.

    Nothing runs more freely after it. A ``judge`` becomes an ``ask``: an Unsupervised
    chat would else run what the supervisor looks at now.

    The widest go last. What is left after a try that failed halfway is then found by
    them again. Raises where it can't be done, as the user is told that it was."""
    redis = await get_redis_async()
    for one in await _stored(chats, rule_keys, user_id, up_to):
        if one.is_yes:
            asks = "ask" if one.scope == "chat" else _dated("ask")
            await string_compare_and_set(
                redis,
                one.key,
                expected=one.value,
                new=asks if one.rule == "judge" else None,
                ttl_seconds=_TTL_SECONDS,
            )


async def _stored(
    chats: Collection[tuple[str, str | None]],
    rule_keys: Collection[str],
    user_id: str,
    up_to: Scope,
) -> list[_Stored]:
    """The rules on record for these subjects, the narrowest first."""
    asked: dict[str, Scope] = {}
    for rule_key in rule_keys:
        for session_id, expert_id in chats:
            asked[_key(session_id, user_id, rule_key)] = "chat"
            for scope in _WIDER[: _SCOPES.index(up_to)]:
                asked[_scoped_key(scope, user_id, expert_id, rule_key)] = scope
    redis = await get_redis_async()
    values = await redis.mget_nonatomic(list(asked))
    found = [
        _Stored(key=key, scope=scope, value=_text(value))
        for (key, scope), value in zip(asked.items(), values)
        if value is not None
    ]
    return sorted(found, key=lambda one: _SCOPES.index(one.scope))


async def set_rule(
    session_id: str, user_id: str, rule_key: str, rule: ChatRule
) -> None:
    try:
        redis = await get_redis_async()
        await redis.setex(_key(session_id, user_id, rule_key), _TTL_SECONDS, rule)
    except Exception:
        logger.warning(
            f"Gate could not persist a {rule} rule for session {session_id}",
            exc_info=True,
        )


async def set_scoped_rule(
    scope: Literal["expert", "team"],
    user_id: str,
    expert_id: str | None,
    rule_key: str,
    rule: ChatRule,
) -> None:
    await _set_scoped(_scoped_key(scope, user_id, expert_id, rule_key), rule)


async def set_answer_rules(
    session_id: str,
    user_id: str,
    answered: Mapping[str, PendingHumanReviewModel],
    rules: Mapping[str, ChatRule | None],
    subject_keys: Mapping[str, str],
    scopes: Mapping[str, Scope] | None = None,
) -> None:
    """The rule each approved card asked for, on the subject it named, at the
    scope the user picked.

    ``subject_keys`` come from the held calls the gate stored, so a click can
    only ever rule on a subject the server put on a card.

    Only for this chat where it is with an expert a team owns (`rule_on` says
    what that is worth): a wider one would hold in the person's own chats.
    """
    scopes = scopes or {}
    chat: ChatSessionInfo | None = None
    looked_up = False
    for review_id, rule in rules.items():
        row = answered.get(review_id)
        key = subject_keys.get(review_id)
        if not (rule and key and row is not None):
            continue
        if row.status != ReviewStatus.APPROVED:
            continue
        # Of identical calls made at once only one opened the card, and the one held
        # under its id can be another, about something the card did not name.
        if subject_key(row) != key:
            continue
        await set_rule(session_id, user_id, key, rule)
        scope = scopes.get(review_id, "chat")
        if scope == "chat":
            continue
        try:
            if not looked_up:
                looked_up = True
                chat = await get_chat_session_metadata(
                    session_id, user_id, participants=True
                )
        except Exception:
            # The answers are already given: this costs only the wider rule.
            logger.warning(
                f"Gate could not read whose chat {session_id} is; its rules "
                "hold in that chat only",
                exc_info=True,
            )
        # An unknown chat must not rule for others: it may be with an expert a
        # team owns, whose chats take none.
        if chat is None or chat.metadata.team_expert:
            continue
        expert_id = chat.expert_id if scope == "expert" else None
        await set_scoped_rule(scope, user_id, expert_id, key, rule)


async def rule_for(
    session_id: str,
    rule_key: str,
    user_id: str,
    expert_id: str | None,
    *,
    this_chat_only: bool = False,
) -> RuleHit | None:
    """The narrowest rule on record: this chat's, then the Expert's, then the
    team's. ``unreadable`` asks like ``ask`` but must not claim the user said no.
    ``this_chat_only`` for a chat with an expert a team owns: the wider ones are
    the person's word on their own Experts."""
    try:
        redis = await get_redis_async()
        # The keys sit in different cluster slots, so a plain MGET is refused.
        chat, unnamed, *wider = await redis.mget_nonatomic(
            [
                _key(session_id, user_id, rule_key),
                _unnamed_key(session_id, rule_key),
                _scoped_key("expert", user_id, expert_id, rule_key),
                _scoped_key("team", user_id, expert_id, rule_key),
            ]
        )
        if chat is not None:
            return RuleHit(rule=_RULES.get(_text(chat), "ask"))
        if unnamed is not None:
            hit = await _unnamed_rule(session_id, rule_key, user_id, _text(unnamed))
            if hit is not None:
                return hit
        if this_chat_only:
            return None
        for scope, raw in zip(_WIDER, wider):
            if raw is not None:
                rule, _, since = _text(raw).partition(" ")
                return RuleHit(
                    rule=_RULES.get(rule, "ask"),
                    scope=scope,
                    since=date.fromisoformat(since),
                    otto=expert_id is None,
                )
    except Exception:
        logger.warning(
            f"Gate could not read chat rules for session {session_id}; "
            "assuming the subject asks",
            exc_info=True,
        )
        return RuleHit(rule="unreadable")
    return None


async def _unnamed_rule(
    session_id: str, rule_key: str, user_id: str, stored: str
) -> RuleHit | None:
    """What a chat rule from before rules named their person means to *user_id*.

    It is theirs when they made the chat and nobody else has been in it. One
    stored before the chat was made is nobody's here. Where that can't be told,
    one that asks still asks, without claiming that this person said no, and one
    that runs or judges is dropped.
    """
    # Rows written before rules had decisions hold "1", which meant ask.
    rule = _RULES.get(stored, "ask")
    redis = await get_redis_async()
    left = await redis.pttl(_unnamed_key(session_id, rule_key))
    now = datetime.now(UTC)
    chat = await get_chat_session_metadata(session_id)
    if chat is not None and left >= 0:
        age = timedelta(seconds=_UNNAMED_TTL_SECONDS) - timedelta(milliseconds=left)
        if now - age < chat.started_at:
            return None
        if chat.user_id == user_id and not chat.is_multiplayer:
            return RuleHit(rule=rule)
    return RuleHit(rule="unreadable") if rule == "ask" else None


def _dated(rule: ChatRule) -> str:
    """A wider rule as it is stored, with the day it was given."""
    return f"{rule} {datetime.now(UTC).date().isoformat()}"


async def _set_scoped(key: str, rule: ChatRule) -> None:
    try:
        redis = await get_redis_async()
        await redis.setex(key, _TTL_SECONDS, _dated(rule))
    except Exception:
        logger.warning(f"Gate could not persist a scoped {rule} rule", exc_info=True)


def _key(session_id: str, user_id: str, rule_key: str) -> str:
    # A flag per (session, person, subject): the cluster client's set operations
    # are not typed as awaitable.
    return f"{_ASK_KEY}chat:{session_id}:{user_id}:{rule_key}"


def _unnamed_key(session_id: str, rule_key: str) -> str:
    return f"{_ASK_KEY}{session_id}:{rule_key}"


def _scoped_key(
    scope: Literal["expert", "team"],
    user_id: str,
    expert_id: str | None,
    rule_key: str,
) -> str:
    if scope == "team":
        return f"{_ASK_KEY}team:{user_id}:{rule_key}"
    return f"{_ASK_KEY}expert:{user_id}:{expert_id or _OTTO}:{rule_key}"


def _text(raw: bytes | str) -> str:
    return raw.decode() if isinstance(raw, bytes) else str(raw)
