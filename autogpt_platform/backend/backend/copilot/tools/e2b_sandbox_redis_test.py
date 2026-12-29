"""The box scripts against the real Redis (a cluster in CI): the unit tests
fake their semantics, so only here do the Lua, the key counts and the
cluster slots actually run."""

import uuid
from unittest.mock import patch

import pytest

from backend.copilot.integration_creds import grant_to_box, granted_to_box
from backend.data.redis_client import get_redis_async

from .e2b_sandbox import (
    SandboxOwner,
    _acquire_turn,
    _active_turns_key,
    _pin_ceilings_key,
    _release_turn,
    _shared_ceiling,
    cached_chat_sandbox_id,
    forget_chat_sandbox,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_pins_narrow_each_other_and_a_release_drops_only_its_own():
    owner = SandboxOwner(kind="expert", id=f"ceiling-{uuid.uuid4().hex}")
    redis = await get_redis_async()
    try:
        assert await _shared_ceiling(owner, ("slack",), None, "s1") == ("slack",)
        # A failed script would fall back to this pin's own (None).
        assert await _shared_ceiling(owner, None, None, "s2") == ("slack",)
        await _acquire_turn(owner)
        # The release script touches the counter and the ceilings: one slot.
        assert await _release_turn(owner, "s1") is True
        assert await _shared_ceiling(owner, None, None, "s3") is None
    finally:
        await redis.delete(_active_turns_key(owner))
        await redis.delete(_pin_ceilings_key(owner))


@pytest.mark.parametrize(
    "cached, on_screen, left",
    [
        ("box-1", "box-1", (None, None, None)),
        # The next chat has its own box, then its own screen, by then.
        ("box-2", "box-1", ("box-2", None, None)),
        ("box-2", "box-2", ("box-2", "box-2", "password")),
        ("box-1", "box-2", (None, "box-2", "password")),
    ],
)
async def test_only_what_names_a_deleted_chats_box_is_forgotten(
    cached, on_screen, left
):
    owner = SandboxOwner.for_session(f"chat-{uuid.uuid4().hex}")
    keys = (owner.key(), owner.display_key(), owner.stream_key())
    redis = await get_redis_async()
    try:
        for key, value in zip(keys, (cached, on_screen, "password")):
            await redis.set(key, value)
        assert await cached_chat_sandbox_id(owner.id) == cached

        await forget_chat_sandbox(owner.id, "box-1")

        now = [await redis.get(key) for key in keys]
        assert tuple(v.decode() if isinstance(v, bytes) else v for v in now) == left
    finally:
        for key in keys:
            await redis.delete(key)


async def test_a_screen_opened_while_the_old_one_is_forgotten_keeps_its_password():
    owner = SandboxOwner.for_session(f"chat-{uuid.uuid4().hex}")
    keys = (owner.key(), owner.display_key(), owner.stream_key())
    redis = await get_redis_async()
    run = redis.eval

    async def and_the_next_chats_screen_opens(script, count, key, *args):
        done = await run(script, count, key, *args)
        if key == owner.display_key():
            await redis.set(owner.display_key(), "box-2")
            await redis.set(owner.stream_key(), "its password")
        return done

    try:
        for key, value in zip(keys, ("box-1", "box-1", "password")):
            await redis.set(key, value)
        with patch.object(redis, "eval", and_the_next_chats_screen_opens):
            await forget_chat_sandbox(owner.id, "box-1")
        assert await redis.get(owner.display_key()) in ("box-2", b"box-2")
        assert await redis.get(owner.stream_key()) in ("its password", b"its password")
    finally:
        for key in keys:
            await redis.delete(key)


async def test_a_grant_is_recorded_with_its_expiry():
    sandbox_id = f"sb-{uuid.uuid4().hex}"
    redis = await get_redis_async()
    key = f"e2b:egress:grant:{sandbox_id}:github"
    try:
        await grant_to_box(sandbox_id, {"github": "cred-a"})
        assert await granted_to_box(sandbox_id, "github") == {"cred-a"}
        assert await redis.ttl(key) > 0
    finally:
        await redis.delete(key)
