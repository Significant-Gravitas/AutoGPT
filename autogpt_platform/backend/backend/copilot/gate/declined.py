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
from typing import Any

from pydantic import BaseModel, ValidationError

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.model import ChatSession
from backend.data.redis_client import get_redis_async
from backend.util.encryption import JSONCryptor

from . import chat_rules
from . import review as review_store
from .policy import is_shell

logger = logging.getLogger(__name__)

# The newest ones of a chat, which every later command is compared with.
KEPT = 5
# As long as a rule stands.
_TTL_SECONDS = 90 * 24 * 60 * 60
_KEY = "copilot:gate:declined:"


class Declined(BaseModel):
    command: str
    # Why the user was asked about it, in their card's words; empty where that is lost.
    held_for: str
    declined_at: datetime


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
    command = args.get("command")
    if not is_shell(rule_key) or not isinstance(command, str):
        await chat_rules.set_ask(session_id, rule_key, user_id, expert_id)
        return
    await _remember(session_id, user_id, command, card)
    await chat_rules.take_back_allow(session_id, rule_key, user_id, expert_id)


async def in_chat(session_id: str, user_id: str) -> dict[str, Declined]:
    """What the user rejected in this chat, by key, newest first. Raises when that cannot
    be read."""
    redis = await get_redis_async()
    kept: dict[str, Declined] = {}
    for key, value in (await redis.hgetall(_key(session_id, user_id))).items():
        field = key.decode() if isinstance(key, bytes) else key
        stored = value.decode() if isinstance(value, bytes) else value
        try:
            kept[field] = Declined.model_validate(JSONCryptor().decrypt(stored))
        except ValidationError:
            # Left out: held against, it would hold every command for months.
            logger.warning(f"Gate could not read a declined command of {session_id}")
    return dict(
        sorted(kept.items(), key=lambda item: item[1].declined_at, reverse=True)
    )


async def forget(session_id: str, user_id: str, key: str) -> None:
    """The user approved it after all, or what it was rejected for."""
    try:
        redis = await get_redis_async()
        await redis.hdel(_key(session_id, user_id), key)
    except Exception:
        # It asks once more than it has to.
        logger.warning(
            f"Gate could not forget a declined command of {session_id}", exc_info=True
        )


def key_of(command: str) -> str:
    """The same for a command written with other whitespace."""
    return hashlib.sha256(one_line(command).encode(errors="replace")).hexdigest()[:32]


def one_line(command: str) -> str:
    return " ".join(command.split())


async def _remember(
    session_id: str, user_id: str, command: str, card: PendingHumanReviewModel
) -> None:
    try:
        before = await in_chat(session_id, user_id)
        declined = Declined(
            command=command,
            held_for=_why_asked(card, before),
            declined_at=datetime.now(UTC),
        )
        key, field = _key(session_id, user_id), key_of(command)
        older = [other for other in before if other != field][KEPT - 1 :]
        redis = await get_redis_async()
        # Encrypted, as a held call's arguments are: a command can hold a credential.
        stored = JSONCryptor().encrypt(declined.model_dump(mode="json"))
        async with redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, field, stored)
            if older:
                pipe.hdel(key, *older)
            pipe.expire(key, _TTL_SECONDS)
            await pipe.execute()
    except Exception:
        logger.warning(
            f"Gate could not keep a declined command of {session_id}", exc_info=True
        )


def _why_asked(card: PendingHumanReviewModel, before: dict[str, Declined]) -> str:
    payload = card.payload if isinstance(card.payload, dict) else {}
    if payload.get("reason_kind") != "rule":
        return str(payload.get("reason") or "")
    # Asked because it was rejected before, so for what it was rejected for then.
    first = before.get(review_store.declined_key(card) or "")
    return first.held_for if first else ""


def _key(session_id: str, user_id: str) -> str:
    return f"{_KEY}{session_id}:{user_id}"
