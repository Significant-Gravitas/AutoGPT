"""The shell commands a person rejected in a chat, so that only those ask again.

A rule holds for every call of its subject (``chat_rules``). That suits a block or an MCP
tool, which does one kind of thing. The shell does anything, so a rule that asks would
hold every later command, a plain ``ls`` included. A rejected command is kept here by
itself instead, with why the user was asked about it, and ``repeat`` tells which later
commands are it again.

It counts as a rule does: in the chat it was rejected in, for the person who rejected it.
"""

import hashlib
import logging
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.model import ChatSession
from backend.data.redis_client import get_redis_async
from backend.util.encryption import JSONCryptor

from . import chat_rules
from . import review as review_store
from .policy import is_shell

logger = logging.getLogger(__name__)

# The newest ones of a chat, which every later command is compared with. The others ask by
# their own text.
COMPARED = 5
# As long as a rule stands.
_TTL_SECONDS = 90 * 24 * 60 * 60
_KEY = "copilot:gate:declined:"
# Before the key of a command that was approved.
_ACCEPTED = "accepted:"


class Repeat(BaseModel):
    """Why a command asks that does again what the user rejected, or may. Its card carries
    this, for when it is answered."""

    model_config = ConfigDict(frozen=True)

    # For the card.
    reason: str
    # ``reason`` as a fixed code, for the shadow gate's events.
    code: Literal["declined_same", "declined_alike", "declined_unchecked"]
    # The command's own (``key_of``).
    command_key: str
    # When it was compared, by the clock that rejections are kept by.
    at: datetime
    # What the rejected one was held for.
    held_for: str = ""
    # It is another way to do that.
    variant: bool = False


class Declined(BaseModel):
    command: str
    # Why the user was asked about it, in their card's words; empty where that is lost.
    held_for: str
    declined_at: datetime
    # It was taken for another way to do what they had rejected. Later commands are
    # compared with that one, and this asks by its own text.
    variant: bool = False


class Answers(BaseModel):
    """What a user answered about the commands of a chat, each by its key."""

    # Newest first, without the ones they approved since.
    rejected: dict[str, Declined] = {}
    # Those they approved though they asked because of a rejection, with when they were
    # compared.
    accepted: dict[str, datetime] = {}

    def against(self, key: str) -> list[Declined]:
        """The rejected commands to compare one with: for one that was accepted, only
        those rejected since."""
        since = self.accepted.get(key)
        rejected = self.rejected.values()
        newest = [one for one in rejected if one.command and not one.variant][:COMPARED]
        return [one for one in newest if since is None or one.declined_at > since]


# One that cannot be read. By its key, the very same text still asks. Its own text is lost,
# so it is not compared with, which would hold every command for months.
_UNREAD = Declined(
    command="", held_for="", declined_at=datetime.min.replace(tzinfo=UTC)
)


async def decline(
    session: ChatSession,
    user_id: str,
    rule_key: str,
    args: dict[str, Any],
    card: PendingHumanReviewModel,
) -> None:
    """What asks from now on, once the user rejected ``card``: every call of its subject,
    or in the shell the one command."""
    session_id, expert_id = session.session_id, session.expert_id
    # The user's wider rules count for nothing with an expert that a team owns.
    this_chat_only = session.metadata.team_expert
    if not is_shell(rule_key):
        await chat_rules.set_ask(
            session_id, rule_key, user_id, expert_id, this_chat_only=this_chat_only
        )
        return
    if isinstance(command := args.get("command"), str):
        await _remember(session_id, user_id, command, card)
    await chat_rules.take_back_allow(
        session_id, rule_key, user_id, expert_id, this_chat_only=this_chat_only
    )


async def approve(session_id: str, user_id: str, card: PendingHumanReviewModel) -> None:
    """What no longer asks, once the user approved ``card``: the command they had rejected,
    or this one alone, where it was only taken for another way to do that. It is noted and
    nothing is deleted, so what was rejected since it was compared still counts."""
    again = _repeat_on(card)
    if again is None or again.code == "declined_unchecked":
        return
    try:
        key = _key(session_id, user_id)
        await _put(key, _ACCEPTED + again.command_key, again.at.isoformat())
    except Exception:
        # It asks once more than it has to.
        logger.warning(
            f"Gate could not keep an approved command of {session_id}", exc_info=True
        )


async def in_chat(session_id: str, user_id: str) -> Answers:
    """Raises when they cannot be read."""
    redis = await get_redis_async()
    answers = Answers()
    for key, value in (await redis.hgetall(_key(session_id, user_id))).items():
        field = key.decode() if isinstance(key, bytes) else key
        stored = value.decode() if isinstance(value, bytes) else value
        try:
            if field.startswith(_ACCEPTED):
                compared = datetime.fromisoformat(stored)
                answers.accepted[field.removeprefix(_ACCEPTED)] = compared
            else:
                one = Declined.model_validate(JSONCryptor().decrypt(stored))
                answers.rejected[field] = one
        except ValueError:
            logger.warning(f"Gate could not read a declined command of {session_id}")
            answers.rejected[field] = _UNREAD
    newest_first = sorted(
        answers.rejected.items(), key=lambda item: item[1].declined_at, reverse=True
    )
    accepted = answers.accepted
    answers.rejected = {
        key: one
        for key, one in newest_first
        if key not in accepted or one.declined_at > accepted[key]
    }
    return answers


def key_of(command: str) -> str:
    """Its own for each text: the end of a line, or a space in quotes, can make it another
    command."""
    return hashlib.sha256(command.encode(errors="replace")).hexdigest()[:32]


async def _remember(
    session_id: str, user_id: str, command: str, card: PendingHumanReviewModel
) -> None:
    again = _repeat_on(card)
    declined = Declined(
        command=command,
        held_for=again.held_for if again else _why_asked(card),
        declined_at=datetime.now(UTC),
        variant=again is not None and again.variant,
    )
    key, field = _key(session_id, user_id), key_of(command)
    try:
        # Encrypted, as a held call's arguments are: a command can hold a credential.
        stored = JSONCryptor().encrypt(declined.model_dump(mode="json"))
        await _put(key, field, stored, takes_back=_ACCEPTED + field)
    except Exception:
        logger.warning(
            f"Gate could not keep a declined command of {session_id}", exc_info=True
        )


async def _put(key: str, field: str, value: str, takes_back: str | None = None) -> None:
    redis = await get_redis_async()
    async with redis.pipeline(transaction=True) as pipe:
        pipe.hset(key, field, value)
        if takes_back is not None:
            pipe.hdel(key, takes_back)
        pipe.expire(key, _TTL_SECONDS)
        await pipe.execute()


def _why_asked(card: PendingHumanReviewModel) -> str:
    payload = card.payload if isinstance(card.payload, dict) else {}
    # A card about the rules themselves says nothing of the command. The tuned judge's
    # reason doesn't either, being one of a few: what the command does is in its note.
    asked_by_rule = payload.get("reason_kind") == "rule"
    why = payload.get("check_note") or payload.get("reason")
    return "" if asked_by_rule else str(why or "")


def _repeat_on(card: PendingHumanReviewModel) -> Repeat | None:
    payload = card.payload if isinstance(card.payload, dict) else {}
    try:
        return Repeat.model_validate(payload.get(review_store.REPEAT))
    except ValidationError:
        return None


def _key(session_id: str, user_id: str) -> str:
    return f"{_KEY}{session_id}:{user_id}"
