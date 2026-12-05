"""The swap proxy switched on user by user: which boxes are pinned, what is
recorded with them, and what happens when a user's flag flips between turns."""

import contextlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.util.e2b_network import (
    EgressOwner,
    box_pinned,
    connect_sandbox,
    create_sandbox,
    egress_address,
)

_M = "backend.util.e2b_network"
_PROXY = "proxy.agpt.internal:1080"
_FLAGGED = "user-flagged"
_UNFLAGGED = "user-unflagged"


class _Redis:
    def __init__(self, values: dict[str, str] | None = None):
        self.store: dict[str, str] = dict(values or {})

    async def get(self, key):
        value = self.store.get(key)
        return value.encode() if value is not None else None

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def delete(self, *keys):
        for key in keys:
            self.store.pop(key, None)

    async def exists(self, key):
        return int(key in self.store)


def _settings(address: str | None, per_user: bool):
    settings = MagicMock()
    settings.config.e2b_egress_proxy_address = address or ""
    settings.config.e2b_egress_proxy_per_user = per_user
    return patch(f"{_M}.Settings", return_value=settings)


def _flag(on_for: set[str], authoritative: bool = True):
    async def evaluate(flag, user_id, default=False):
        return (user_id in on_for, authoritative)

    return patch(
        "backend.util.feature_flag.evaluate_feature_flag",
        AsyncMock(side_effect=evaluate),
    )


@contextlib.asynccontextmanager
async def _no_lock(*_):
    yield


def _box(sandbox_id: str) -> MagicMock:
    box = MagicMock()
    box.sandbox_id = sandbox_id
    box.update_network = AsyncMock()
    return box


def _sdk(box: MagicMock) -> MagicMock:
    cls = MagicMock()
    cls.create = AsyncMock(return_value=box)
    cls.connect = AsyncMock(return_value=box)
    return cls


def _block(user_id: str | None) -> EgressOwner:
    # A block's box on its own key: outside the running-box limits.
    return EgressOwner(kind="block", id=user_id or "anon", user_id=user_id)


@contextlib.contextmanager
def _env(redis: _Redis, *, per_user=True, on_for=frozenset({_FLAGGED}), **flag):
    with (
        _settings(_PROXY, per_user),
        _flag(set(on_for), **flag),
        patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
        patch(f"{_M}._rotation_lock", _no_lock),
        patch(f"{_M}.trust_proxy_ca", AsyncMock(return_value={})) as trust,
    ):
        yield trust


class TestTheDecision:
    @pytest.mark.asyncio
    async def test_no_address_is_direct_for_everyone(self):
        with _settings(None, per_user=True), _flag({_FLAGGED}):
            assert await egress_address(_block(_FLAGGED)) is None

    @pytest.mark.asyncio
    async def test_not_per_user_pins_everyone_without_asking_the_flag(self):
        flag = AsyncMock()
        with (
            _settings(_PROXY, per_user=False),
            patch("backend.util.feature_flag.evaluate_feature_flag", flag),
        ):
            assert await egress_address(_block(_UNFLAGGED)) == _PROXY
        flag.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "user_id, address", [(_FLAGGED, _PROXY), (_UNFLAGGED, None)]
    )
    async def test_per_user_follows_the_flag(self, user_id, address):
        with _settings(_PROXY, per_user=True), _flag({_FLAGGED}):
            assert await egress_address(_block(user_id)) == address

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pinned_now", [True, False])
    async def test_an_answer_posthog_did_not_give_leaves_the_box_as_it_was(
        self, pinned_now
    ):
        with _settings(_PROXY, per_user=True), _flag(set(), authoritative=False):
            got = await egress_address(_block(_FLAGGED), pinned_now=pinned_now)
        assert got == (_PROXY if pinned_now else None)

    @pytest.mark.asyncio
    async def test_a_flag_read_that_fails_leaves_the_box_as_it_was(self):
        with (
            _settings(_PROXY, per_user=True),
            patch(
                "backend.util.feature_flag.evaluate_feature_flag",
                AsyncMock(side_effect=RuntimeError("posthog down")),
            ),
        ):
            assert await egress_address(_block(_FLAGGED), pinned_now=True) == _PROXY
            assert await egress_address(_block(_FLAGGED)) is None

    @pytest.mark.asyncio
    async def test_a_box_with_no_user_to_judge_by_is_pinned(self):
        """Reconnected by someone it was not made for: it keeps an egress
        that names no one's credentials, never the real tokens."""
        with _settings(_PROXY, per_user=True), _flag(set()):
            assert await egress_address(_block(None)) == _PROXY


class TestWhatTheBoxRecords:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "store, expected",
        [
            ({"e2b:egress:pinned:sb-1": "1"}, True),
            # Another turn's pause took the binding: still pinned.
            ({"e2b:egress:pinned:sb-1": "1", "e2b:egress:box:sb-1": ""}, True),
            ({"e2b:egress:pinned:sb-1": "0", "e2b:egress:box:sb-1": "b"}, False),
            # No record: the running binding decides.
            ({"e2b:egress:box:sb-1": "box-a1"}, True),
            ({}, False),
        ],
    )
    async def test_the_pin_record_decides_and_the_binding_only_when_unknown(
        self, store, expected
    ):
        redis = _Redis({k: v for k, v in store.items() if v})
        with (
            _settings(_PROXY, per_user=True),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
        ):
            assert await box_pinned("sb-1") is expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "store, expected",
        [
            ({}, False),
            ({"e2b:egress:box:sb-1": "box-a1"}, False),
            # Pinned before the rollback and not un-pinned yet: placeholders.
            ({"e2b:egress:pinned:sb-1": "1"}, True),
        ],
    )
    async def test_without_a_proxy_only_a_box_still_recorded_pinned_is(
        self, store, expected
    ):
        redis = _Redis(store)
        with (
            _settings(None, per_user=True),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
        ):
            assert await box_pinned("sb-1") is expected

    @pytest.mark.asyncio
    async def test_a_pin_that_cannot_be_read_counts_as_pinned(self):
        """A placeholder in a direct box fails at the provider; a real token
        in a pinned one is what the proxy exists to prevent."""
        with (
            _settings(_PROXY, per_user=True),
            patch(f"{_M}.get_redis_async", AsyncMock(side_effect=ConnectionError)),
        ):
            assert await box_pinned("sb-1") is True


class TestCreate:
    @pytest.mark.asyncio
    async def test_a_decided_address_is_pinned_to_exactly_and_the_flag_not_read(self):
        box, redis = _box("sb-1"), _Redis()
        cls = _sdk(box)
        flag = AsyncMock()
        with (
            _env(redis),
            patch("backend.util.feature_flag.evaluate_feature_flag", flag),
        ):
            await create_sandbox(cls, _block(_UNFLAGGED), egress=_PROXY, api_key="own")
            await create_sandbox(cls, _block(_FLAGGED), egress=None, api_key="own")
        first, second = cls.create.await_args_list
        assert first.kwargs["network"]["egress_proxy"]["address"] == _PROXY
        assert "network" not in second.kwargs
        flag.assert_not_awaited()


class TestTheFlagFlipsBetweenTurns:
    @pytest.mark.asyncio
    async def test_switched_off_the_box_is_unpinned_at_its_next_reconnect(self):
        """Paused while pinned (the credential and the bound record went with
        the pause; the pinned marker outlives it)."""
        box = _box("sb-1")
        redis = _Redis({"e2b:egress:pinned:sb-1": "1"})
        with _env(redis, on_for=set()) as trust:
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        box.update_network.assert_awaited_once_with({})
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}
        trust.assert_not_awaited()
        assert await self._pinned(redis, "sb-1") is False

    @pytest.mark.asyncio
    async def test_switched_on_the_box_is_pinned_at_its_next_reconnect(self):
        box, redis = _box("sb-1"), _Redis()
        with _env(redis) as trust:
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        (update,) = box.update_network.await_args_list
        assert update.args[0]["egress_proxy"]["address"] == _PROXY
        assert redis.store["e2b:egress:pinned:sb-1"] == "1"
        trust.assert_awaited_once()
        assert await self._pinned(redis, "sb-1") is True

    @pytest.mark.asyncio
    async def test_a_box_known_to_be_direct_is_left_alone(self):
        box, redis = _box("sb-1"), _Redis({"e2b:egress:pinned:sb-1": "0"})
        with _env(redis, on_for=set()):
            await connect_sandbox(_sdk(box), "sb-1", _block(_UNFLAGGED), api_key="own")
        box.update_network.assert_not_awaited()
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}

    @pytest.mark.asyncio
    async def test_a_box_with_no_record_is_cleared_once_then_known_direct(self):
        """A record that lapsed (an expert's box paused past it) or never
        existed: the box may still name the proxy under a revoked credential,
        so it is cleared, and the next reconnect costs no call."""
        box, redis = _box("sb-1"), _Redis()
        with _env(redis, on_for=set()):
            await connect_sandbox(_sdk(box), "sb-1", _block(_UNFLAGGED), api_key="own")
            await connect_sandbox(_sdk(box), "sb-1", _block(_UNFLAGGED), api_key="own")
        box.update_network.assert_awaited_once_with({})
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}

    @pytest.mark.asyncio
    async def test_an_unpin_keeps_the_binding_until_the_network_is_direct(self):
        """Until then the box reads as pinned: its commands get placeholders,
        which can only fail, never real tokens in a box still pinned."""
        box = _box("sb-1")
        redis = _Redis(
            {
                "e2b:egress:pinned:sb-1": "1",
                "e2b:egress:box:sb-1": "box-a1",
                "e2b:egress:cred:box-a1": "{}",
            }
        )
        seen: list[set[str]] = []

        async def update(network):
            seen.append(set(redis.store))

        box.update_network = AsyncMock(side_effect=update)
        with _env(redis, on_for=set()):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        assert seen == [
            {
                "e2b:egress:pinned:sb-1",
                "e2b:egress:box:sb-1",
                "e2b:egress:cred:box-a1",
            }
        ]
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}

    @pytest.mark.asyncio
    async def test_a_box_e2b_will_not_unpin_stays_pinned_and_working(self):
        """A pin left on a box treated as direct would leave it no egress:
        it keeps the proxy, under a fresh credential, and placeholders."""
        box = _box("sb-1")
        box.update_network = AsyncMock(side_effect=[RuntimeError("e2b"), None])
        redis = _Redis({"e2b:egress:pinned:sb-1": "1"})
        with _env(redis, on_for=set()):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        unpin, repin = box.update_network.await_args_list
        assert unpin.args[0] == {}
        assert repin.args[0]["egress_proxy"]["address"] == _PROXY
        assert await self._pinned(redis, "sb-1") is True
        assert redis.store["e2b:egress:pinned:sb-1"] == "1"

    @pytest.mark.asyncio
    async def test_a_pin_whose_record_was_not_written_is_still_unpinned_later(self):
        """The record goes before the route moves to the proxy: if the
        "pinned" write then fails, it reads as unknown, never as a stale
        "direct", so the next switched-off reconnect still clears the route."""
        box = _box("sb-1")
        redis = _Redis({"e2b:egress:pinned:sb-1": "0"})
        real_set = redis.set

        async def flaky_set(key, value, ex=None, nx=False):
            if key.startswith("e2b:egress:pinned:"):
                raise ConnectionError("redis")
            return await real_set(key, value, ex=ex, nx=nx)

        redis.set = flaky_set
        with _env(redis):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        assert "e2b:egress:pinned:sb-1" not in redis.store
        redis.set = real_set
        # Paused: the binding and credential go, as forget_sandbox does.
        for key in [k for k in redis.store if not k.startswith("e2b:egress:ceil")]:
            await redis.delete(key)
        box.update_network.reset_mock()
        with _env(redis, on_for=set()):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        box.update_network.assert_awaited_once_with({})

    @pytest.mark.asyncio
    async def test_posthog_down_keeps_a_box_with_no_record_pinned(self):
        """Pinning always works; un-pinning without an answer would hand a
        flagged user's box real tokens."""
        box, redis = _box("sb-1"), _Redis()
        with _env(redis, on_for=set(), authoritative=False):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        (update,) = box.update_network.await_args_list
        assert update.args[0]["egress_proxy"]["address"] == _PROXY

    @pytest.mark.asyncio
    async def test_posthog_down_keeps_a_pinned_box_pinned(self):
        box = _box("sb-1")
        redis = _Redis({"e2b:egress:pinned:sb-1": "1"})
        with _env(redis, on_for=set(), authoritative=False):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        (update,) = box.update_network.await_args_list
        assert update.args[0]["egress_proxy"]["address"] == _PROXY

    @staticmethod
    async def _pinned(redis: _Redis, sandbox_id: str) -> bool:
        with (
            _settings(_PROXY, per_user=True),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
        ):
            return await box_pinned(sandbox_id)


@contextlib.contextmanager
def _rolled_back(redis: _Redis):
    """``E2B_EGRESS_PROXY_ADDRESS`` emptied after boxes were pinned."""
    with (
        _settings(None, per_user=False),
        patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
        patch(f"{_M}._rotation_lock", _no_lock),
        patch(f"{_M}.trust_proxy_ca", AsyncMock(return_value={})) as trust,
    ):
        yield trust


class TestTheProxyRolledBack:
    @pytest.mark.asyncio
    async def test_a_box_pinned_before_its_pause_is_unpinned_at_its_reconnect(self):
        """The pause took the binding; the record says pinned.  Left alone,
        the box would keep naming a proxy that may be the reason for the
        rollback, with no egress until killed."""
        box = _box("sb-1")
        redis = _Redis({"e2b:egress:pinned:sb-1": "1"})
        with _rolled_back(redis) as trust:
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
            assert await box_pinned("sb-1") is False
        box.update_network.assert_awaited_once_with({})
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}
        trust.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_running_box_bound_with_no_record_is_unpinned_and_forgotten(self):
        box = _box("sb-1")
        redis = _Redis(
            {"e2b:egress:box:sb-1": "box-a1", "e2b:egress:cred:box-a1": "{}"}
        )
        with _rolled_back(redis):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        box.update_network.assert_awaited_once_with({})
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "store",
        [
            {},
            {"e2b:egress:pinned:sb-1": "0"},
            {"e2b:egress:pinned:sb-1": "0", "e2b:egress:ever-pinned": "1"},
        ],
        ids=["the proxy never on", "known direct", "known direct, proxy was on"],
    )
    async def test_a_box_that_is_not_pinned_costs_no_call(self, store):
        box, redis = _box("sb-1"), _Redis(store)
        with _rolled_back(redis):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        box.update_network.assert_not_awaited()
        assert redis.store == store

    @pytest.mark.asyncio
    async def test_a_box_e2b_will_not_unpin_is_tried_again_at_its_next_reconnect(
        self,
    ):
        """With no proxy left to pin it to, the box is not re-pinned: its
        record stays, so the next reconnect tries again."""
        box = _box("sb-1")
        box.update_network = AsyncMock(side_effect=[RuntimeError("e2b"), None])
        redis = _Redis({"e2b:egress:pinned:sb-1": "1"})
        with _rolled_back(redis):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
            assert redis.store == {"e2b:egress:pinned:sb-1": "1"}
            # Still pinned meanwhile: its commands keep placeholders.
            assert await box_pinned("sb-1") is True
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        assert [c.args[0] for c in box.update_network.await_args_list] == [{}, {}]
        assert redis.store == {"e2b:egress:pinned:sb-1": "0"}

    @pytest.mark.asyncio
    async def test_a_box_whose_record_lapsed_is_cleared_once_then_known_direct(
        self,
    ):
        """Paused while pinned for longer than its record lasts: neither
        record nor binding is left, but the proxy was on here, so the box
        may still name it.  Cleared once; the next reconnect costs nothing."""
        box = _box("sb-1")
        redis = _Redis({"e2b:egress:ever-pinned": "1"})
        with _rolled_back(redis):
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
            await connect_sandbox(_sdk(box), "sb-1", _block(_FLAGGED), api_key="own")
        box.update_network.assert_awaited_once_with({})
        assert redis.store["e2b:egress:pinned:sb-1"] == "0"

    @pytest.mark.asyncio
    async def test_a_connect_that_only_pauses_or_kills_changes_nothing(self):
        box = _box("sb-1")
        redis = _Redis({"e2b:egress:pinned:sb-1": "1"})
        with _rolled_back(redis):
            await connect_sandbox(
                _sdk(box), "sb-1", _block(_FLAGGED), apply_network=False, api_key="own"
            )
        box.update_network.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_box_pinned_with_the_proxy_on_is_direct_again_after_the_rollback():
    """Rollback end to end: a box created behind the proxy, paused, then
    reconnected once the address is emptied egresses directly, reads as
    direct (real tokens), and the reconnect after costs no E2B call."""
    box, redis = _box("sb-1"), _Redis()
    cls = _sdk(box)
    with _env(redis, per_user=False):
        await create_sandbox(cls, _block(_FLAGGED), api_key="own")
    assert cls.create.await_args.kwargs["network"]["egress_proxy"]["address"] == _PROXY
    assert redis.store["e2b:egress:ever-pinned"] == "1"
    # Paused: the binding and credential go, as forget_sandbox does.
    for key in [
        k for k in redis.store if k.startswith(("e2b:egress:box:", "e2b:egress:cred:"))
    ]:
        await redis.delete(key)
    with _rolled_back(redis):
        await connect_sandbox(cls, "sb-1", _block(_FLAGGED), api_key="own")
        await connect_sandbox(cls, "sb-1", _block(_FLAGGED), api_key="own")
        pinned = await box_pinned("sb-1")
    box.update_network.assert_awaited_once_with({})
    assert pinned is False
    assert redis.store["e2b:egress:pinned:sb-1"] == "0"
    assert not [
        k for k in redis.store if k.startswith(("e2b:egress:box:", "e2b:egress:cred:"))
    ]


@pytest.mark.asyncio
async def test_a_flagged_user_gets_a_pinned_box_and_an_unflagged_one_a_direct_box():
    """The rollout end to end at the egress door: with the proxy per user,
    the flagged user's box is created pinned and reads as pinned for its
    commands (placeholders), the other user's is created direct and reads as
    direct (real tokens)."""
    redis = _Redis()
    boxes = {_FLAGGED: _box("sb-a"), _UNFLAGGED: _box("sb-b")}
    with _env(redis):
        for user_id, box in boxes.items():
            cls = _sdk(box)
            await create_sandbox(cls, _block(user_id), api_key="own")
            box.created_with = cls.create.await_args.kwargs
        flagged = await box_pinned("sb-a")
        unflagged = await box_pinned("sb-b")
    assert boxes[_FLAGGED].created_with["network"]["egress_proxy"]["address"] == _PROXY
    assert "network" not in boxes[_UNFLAGGED].created_with
    assert (flagged, unflagged) == (True, False)
    assert redis.store["e2b:egress:pinned:sb-a"] == "1"
    assert "e2b:egress:box:sb-a" in redis.store
    assert redis.store["e2b:egress:pinned:sb-b"] == "0"
    assert "e2b:egress:box:sb-b" not in redis.store
