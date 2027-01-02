"""The egress chokepoint: every SDK create and connect goes through it, and
with a proxy configured every box is pinned under a credential of its own."""

import asyncio
import json
import re
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from e2b.connection_config import ConnectionConfig
from e2b.exceptions import SandboxNotFoundException
from pydantic import SecretStr

import backend
from backend.data import redis_client
from backend.data.model import APIKeyCredentials
from backend.integrations.credentials_store import e2b_credentials
from backend.util import e2b_network
from backend.util.e2b_network import (
    EgressOwner,
    ProxyCredential,
    connect_sandbox,
    create_sandbox,
    credential_record,
    forget_sandbox,
    hold_sandbox,
    kill_sandbox,
    pause_sandbox,
    proxy_trust_envs,
    reattach_command,
    release_sandbox,
    secret_digest,
    uses_platform_e2b_key,
)
from backend.util.sandbox_limits import tagged
from backend.util.testing import is_tcp_port_reachable

_M = "backend.util.e2b_network"
_OWNER = EgressOwner(kind="expert", id="exp-1", user_id="user-1")
_PROXY = "proxy.agpt.internal:1080"


def _redis(values: dict[str, str] | None = None) -> MagicMock:
    store: dict[str, str] = dict(values or {})
    r = MagicMock()

    async def _get(key):
        return store.get(key, "").encode() or None

    async def _set(key, value, ex=None, nx=False):
        if nx and key in store:
            return None
        store[key] = value
        return True

    async def _eval(script, numkeys, key, value):
        # The rotation lock's compare-and-delete release.
        if store.get(key) == value:
            del store[key]
            return 1
        return 0

    async def _delete(*keys):
        for key in keys:
            store.pop(key, None)

    async def _exists(key):
        return int(key in store)

    r.get = AsyncMock(side_effect=_get)
    r.set = AsyncMock(side_effect=_set)
    r.exists = AsyncMock(side_effect=_exists)
    r.delete = AsyncMock(side_effect=_delete)
    r.eval = AsyncMock(side_effect=_eval)
    r.store = store
    return r


def _box(sandbox_id: str = "sb-1") -> MagicMock:
    sb = MagicMock()
    sb.sandbox_id = sandbox_id
    sb.update_network = AsyncMock()
    return sb


def _sdk(box: MagicMock) -> MagicMock:
    cls = MagicMock()
    cls.create = AsyncMock(return_value=box)
    cls.connect = AsyncMock(return_value=box)
    return cls


_EVER_PINNED = "e2b:egress:ever-pinned"


def _configured(address: str | None):
    settings = MagicMock()
    settings.config.e2b_egress_proxy_address = address or ""
    # Every box behind the address: the per-user rollout has its own tests.
    settings.config.e2b_egress_proxy_per_user = False
    return patch(f"{_M}.Settings", return_value=settings)


class TestOff:
    @pytest.mark.asyncio
    async def test_a_credential_from_before_the_address_was_removed_is_still_revoked(
        self,
    ):
        redis = _redis(
            {"e2b:egress:box:sb-1": "box-a1", "e2b:egress:cred:box-a1": "{}"}
        )
        with _configured(None), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await forget_sandbox("sb-1")
        assert redis.store == {}

    @pytest.mark.asyncio
    async def test_a_caller_can_still_turn_internet_access_off(self):
        box = _box()
        cls = _sdk(box)
        with _configured(None):
            await create_sandbox(cls, _OWNER, template="t", allow_internet_access=False)
        cls.create.assert_awaited_once_with(
            template="t",
            allow_internet_access=False,
            metadata=tagged(None, _OWNER.user_id),
        )

    async def test_create_and_connect_are_passed_through_untouched(self):
        box, cls, redis = _box(), None, _redis()
        cls = _sdk(box)
        with _configured(None), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            assert await create_sandbox(cls, _OWNER, template="t", api_key="k") is box
            assert (
                await connect_sandbox(cls, "sb-1", _OWNER, api_key="k", timeout=9)
                is box
            )
        # Untouched but for the stamps the running-box limits count by, and
        # the internet access e2b 2.56 no longer asks for by default.
        cls.create.assert_awaited_once_with(
            template="t",
            api_key="k",
            allow_internet_access=True,
            metadata=tagged(None, _OWNER.user_id),
        )
        cls.connect.assert_awaited_once_with("sb-1", api_key="k", timeout=9)
        box.update_network.assert_not_awaited()
        assert redis.store == {}

    @pytest.mark.asyncio
    async def test_a_caller_cannot_bring_its_own_network(self):
        with _configured(None), pytest.raises(ValueError, match="decided here"):
            await create_sandbox(_sdk(_box()), _OWNER, network={"allow_out": []})


class TestPinned:
    @pytest.mark.asyncio
    async def test_a_command_reattach_leaves_the_pinned_network_alone(self):
        """Reattaching to a running command is not a box connect: no new
        credential, no network update, the box keeps what it was pinned to."""
        box, redis = _box("sb-1"), _redis({"e2b:egress:box:sb-1": "box-a1"})
        handle = MagicMock()
        box.commands.connect = AsyncMock(return_value=handle)
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
        ):
            assert await reattach_command(box, 42, timeout=30) is handle
        box.commands.connect.assert_awaited_once_with(42, timeout=30)
        box.update_network.assert_not_awaited()
        assert redis.store == {"e2b:egress:box:sb-1": "box-a1"}

    @pytest.mark.asyncio
    async def test_create_pins_the_box_under_a_credential_the_proxy_can_resolve(self):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        minted = ProxyCredential(username="box-a1", secret="s3cr3t-256-bits")
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._mint", return_value=minted),
        ):
            await create_sandbox(cls, _OWNER, template="t", api_key="k")
            proxy = cls.create.await_args.kwargs["network"]["egress_proxy"]
            record = await credential_record("box-a1")

        # What E2B's host presents to the proxy...
        assert proxy == {
            "address": _PROXY,
            "username": "box-a1",
            "password": "s3cr3t-256-bits",
        }
        # ...and what the proxy finds for it: the owner and a digest, never
        # the secret itself.
        assert record == {
            "owner": "expert:exp-1",
            "user_id": "user-1",
            "organization_id": None,
            "swaps": True,
            "providers": None,
            "sandbox_id": "sb-1",
            "teams_expert": None,
            "secret_sha256": secret_digest("s3cr3t-256-bits"),
        }
        assert "s3cr3t-256-bits" not in json.dumps(redis.store)
        assert redis.store["e2b:egress:box:sb-1"] == "box-a1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "owner, swaps",
        [
            (EgressOwner(kind="session", id="s-1", user_id="user-1"), True),
            (EgressOwner(kind="expert", id="e-1", user_id="user-1"), True),
            (EgressOwner(kind="session", id="s-1"), False),
            # A graph someone else wrote must not act as whoever runs it.
            (EgressOwner(kind="block", id="user-1", user_id="user-1"), False),
        ],
    )
    async def test_only_a_copilot_box_with_a_user_gets_credentials_swapped_in(
        self, owner, swaps
    ):
        redis = _redis()
        minted = ProxyCredential(username="box-a1", secret="s")
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._mint", return_value=minted),
        ):
            await create_sandbox(_sdk(_box()), owner, template="t")
            record = await credential_record("box-a1")
        assert record and record["swaps"] is swaps

    @pytest.mark.asyncio
    async def test_the_runs_provider_ceiling_is_on_the_record_at_every_pin(self):
        """The swap service reads it from here: never from the box, and never
        from the proxy's word."""
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        narrow = _OWNER.model_copy(update={"providers": ("github",)})
        none = _OWNER.model_copy(update={"providers": ()})
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(cls, narrow, template="t")
            created = cls.create.await_args.kwargs["network"]["egress_proxy"]
            on_create = await credential_record(created["username"])
            await connect_sandbox(cls, "sb-1", none)
            repinned = box.update_network.await_args.args[0]["egress_proxy"]
            on_reconnect = await credential_record(repinned["username"])
        assert on_create and on_create["providers"] == ["github"]
        assert on_reconnect and on_reconnect["providers"] == []

    @pytest.mark.asyncio
    async def test_a_pins_owner_is_decided_under_the_boxs_lock(self):
        """Two concurrent reconnects apply in the order they decided, so a
        later pin always sees what an earlier one recorded."""
        box, redis = _box("sb-1"), _redis()
        held: list[bool] = []

        async def at_pin(owner):
            held.append("e2b:egress:lock:sb-1" in redis.store)
            return owner.model_copy(update={"providers": ("github",)})

        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await connect_sandbox(_sdk(box), "sb-1", _OWNER, owner_at_pin=at_pin)
            repinned = box.update_network.await_args.args[0]["egress_proxy"]
            record = await credential_record(repinned["username"])
            ceiling = await e2b_network.recorded_providers("sb-1")
        assert held == [True]
        assert record and record["providers"] == ["github"]
        assert ceiling == ("github",)

    @pytest.mark.asyncio
    async def test_every_pin_is_audited_without_a_secret(self, caplog):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        minted = ProxyCredential(username="box-a1", secret="s3cr3t-256-bits")
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._mint", return_value=minted),
            caplog.at_level("INFO", logger="backend.egress_audit"),
        ):
            await create_sandbox(cls, _OWNER, template="t")
            await connect_sandbox(
                cls, "sb-1", _OWNER.model_copy(update={"providers": ("github",)})
            )
        lines = [
            json.loads(r.message)
            for r in caplog.records
            if r.name == "backend.egress_audit"
        ]
        assert lines == [
            {
                "event": "created",
                "sandbox_id": "sb-1",
                "owner": "expert:exp-1",
                "user_id": "user-1",
                "swaps": True,
                "providers": "all",
            },
            {
                "event": "reconnected",
                "sandbox_id": "sb-1",
                "owner": "expert:exp-1",
                "user_id": "user-1",
                "swaps": True,
                "providers": ["github"],
            },
        ]
        assert "s3cr3t" not in caplog.text and "box-a1" not in caplog.text

    @pytest.mark.asyncio
    async def test_the_record_exists_before_the_box_does(self):
        """The box's first connection must already resolve at the proxy."""
        redis = _redis()
        cls = _sdk(_box("sb-1"))
        seen: list[int] = []

        async def _create(**kwargs):
            seen.append(
                len([k for k in redis.store if k.startswith("e2b:egress:cred:")])
            )
            return _box("sb-1")

        cls.create = AsyncMock(side_effect=_create)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(cls, _OWNER, template="t")
        assert seen == [1]

    @pytest.mark.asyncio
    async def test_a_failed_create_takes_its_credential_with_it(self):
        redis = _redis()
        cls = _sdk(_box())
        cls.create = AsyncMock(side_effect=RuntimeError("502"))
        minted = ProxyCredential(username="box-a1", secret="s")
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._mint", return_value=minted),
        ):
            with pytest.raises(RuntimeError):
                await create_sandbox(cls, _OWNER, template="t")
        assert redis.store == {}

    @pytest.mark.asyncio
    async def test_a_box_whose_bookkeeping_fails_is_killed_not_leaked(self):
        """After create the box is on the meter; if its record cannot be
        written the caller never gets the handle, so nobody else could."""
        box, redis = _box("sb-1"), _redis()
        box.kill = AsyncMock()
        cls = _sdk(box)
        minted = ProxyCredential(username="box-a1", secret="s")
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._mint", return_value=minted),
            patch(f"{_M}._bind", AsyncMock(side_effect=ConnectionError("redis"))),
        ):
            with pytest.raises(ConnectionError):
                await create_sandbox(cls, _OWNER, template="t")
        box.kill.assert_awaited_once()
        assert "e2b:egress:cred:box-a1" not in redis.store

    @pytest.mark.asyncio
    async def test_reconnect_repins_under_a_fresh_credential_and_forgets_the_old(self):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(cls, _OWNER, template="t")
            first = cls.create.await_args.kwargs["network"]["egress_proxy"]["username"]
            await connect_sandbox(cls, "sb-1", _OWNER, api_key="k", timeout=420)
            second = box.update_network.await_args.args[0]["egress_proxy"]
            assert await credential_record(first) is None
            record = await credential_record(second["username"])

        assert second["username"] != first and second["address"] == _PROXY
        assert record and record["sandbox_id"] == "sb-1"
        cls.connect.assert_awaited_once_with("sb-1", api_key="k", timeout=420)

    @pytest.mark.asyncio
    async def test_a_box_from_before_the_proxy_is_pinned_on_its_first_reconnect(self):
        box, redis = _box("sb-old"), _redis()
        cls = _sdk(box)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await connect_sandbox(cls, "sb-old", _OWNER)
        update = box.update_network.await_args.args[0]
        assert set(update) == {"egress_proxy"}
        assert update["egress_proxy"]["address"] == _PROXY

    @pytest.mark.asyncio
    async def test_a_failed_update_leaves_the_previous_credential_in_place(self):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(cls, _OWNER, template="t")
            first = cls.create.await_args.kwargs["network"]["egress_proxy"]["username"]
            box.update_network = AsyncMock(side_effect=RuntimeError("502"))
            with pytest.raises(RuntimeError):
                await connect_sandbox(cls, "sb-1", _OWNER)
            assert await credential_record(first) is not None
        assert redis.store["e2b:egress:box:sb-1"] == first

    @pytest.mark.asyncio
    async def test_a_failed_update_forgets_the_credential_the_box_never_got(self):
        box, redis = _box("sb-1"), _redis()
        box.pause = AsyncMock()
        cls = _sdk(box)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(cls, _OWNER, template="t")
            before = dict(redis.store)
            box.update_network = AsyncMock(side_effect=RuntimeError("502"))
            with pytest.raises(RuntimeError):
                await connect_sandbox(cls, "sb-1", _OWNER)
        # Same records as before the attempt, lock released; and a box that
        # was pinned stays awake on its previous credential.
        assert redis.store == before
        box.pause.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_box_that_was_never_pinned_is_put_back_to_sleep(self):
        """``connect`` resumed it with direct egress and the handle is lost."""
        box, redis = _box("sb-old"), _redis()
        box.pause = AsyncMock()
        box.update_network = AsyncMock(side_effect=RuntimeError("502"))
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            with pytest.raises(RuntimeError):
                await connect_sandbox(_sdk(box), "sb-old", _OWNER)
        box.pause.assert_awaited_once()
        assert redis.store == {}

    @pytest.mark.asyncio
    async def test_concurrent_reconnects_leave_the_box_on_a_credential_that_resolves(
        self,
    ):
        """Several turns share an expert's box.  Whatever order the two
        updates land in, the credential the box ends up presenting must be the
        one that is still on record."""
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        applied: list[str] = []
        first_is_in = asyncio.Event()

        async def _update(network):
            # The update lands at E2B at once; the first caller only hears
            # back after the second has come and gone.
            applied.append(network["egress_proxy"]["username"])
            if not first_is_in.is_set():
                first_is_in.set()
                await asyncio.sleep(0.3)

        box.update_network = AsyncMock(side_effect=_update)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            first = asyncio.create_task(connect_sandbox(cls, "sb-1", _OWNER))
            await first_is_in.wait()
            await connect_sandbox(cls, "sb-1", _OWNER)
            await first
            presented = applied[-1]
            assert await credential_record(presented) is not None
        assert redis.store["e2b:egress:box:sb-1"] == presented
        credentials = [k for k in redis.store if k.startswith("e2b:egress:cred:")]
        assert credentials == ["e2b:egress:cred:" + presented]

    @pytest.mark.asyncio
    async def test_a_rotation_that_never_gets_its_turn_gives_up(self):
        box, redis = _box("sb-1"), _redis({"e2b:egress:lock:sb-1": "someone-else"})
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._ROTATION_LOCK_WAIT", 0.3),
        ):
            with pytest.raises(TimeoutError):
                await connect_sandbox(_sdk(box), "sb-1", _OWNER)
        box.update_network.assert_not_awaited()
        assert redis.store == {"e2b:egress:lock:sb-1": "someone-else"}

    @pytest.mark.asyncio
    async def test_a_paused_or_killed_box_has_its_credential_revoked(self):
        box, redis = _box("sb-1"), _redis()
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(box), _OWNER, template="t")
            assert redis.store
            await forget_sandbox("sb-1")
            # Only the ceiling stays, for the box's next re-pin to keep, and
            # the pin marker, for a reconnect that un-pins it.
            assert set(redis.store) == {
                "e2b:egress:ceiling:sb-1",
                "e2b:egress:pinned:sb-1",
                _EVER_PINNED,
            }
            await forget_sandbox("sb-never-pinned")

    @pytest.mark.asyncio
    async def test_killing_through_the_handle_revokes_too(self):
        box, redis = _box("sb-1"), _redis()
        box.kill = AsyncMock()
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(box), _OWNER, template="t")
            await kill_sandbox(box)
        box.kill.assert_awaited_once()
        # Only the deployment's note that it has pinned boxes.
        assert set(redis.store) == {_EVER_PINNED}

    @pytest.mark.asyncio
    async def test_a_kill_that_fails_keeps_the_credential_of_a_box_still_running(self):
        box, redis = _box("sb-1"), _redis()
        box.kill = AsyncMock(side_effect=RuntimeError("e2b error"))
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(box), _OWNER, template="t")
            with pytest.raises(RuntimeError):
                await kill_sandbox(box)
        assert redis.store["e2b:egress:box:sb-1"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pause_error", [None, SandboxNotFoundException("gone")])
    async def test_pausing_revokes_the_credential_and_keeps_the_ceiling(
        self, pause_error
    ):
        box, redis = _box("sb-1"), _redis()
        box.pause = AsyncMock(side_effect=pause_error)
        box.kill = AsyncMock()
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(box), _OWNER, template="t")
            await pause_sandbox(box)
        box.pause.assert_awaited_once()
        box.kill.assert_not_awaited()
        assert set(redis.store) == {
            "e2b:egress:ceiling:sb-1",
            "e2b:egress:pinned:sb-1",
            _EVER_PINNED,
        }

    @pytest.mark.asyncio
    async def test_a_box_that_will_not_pause_is_killed(self):
        box, redis = _box("sb-1"), _redis()
        box.pause = AsyncMock(side_effect=RuntimeError("e2b error"))
        box.kill = AsyncMock()
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(box), _OWNER, template="t")
            await pause_sandbox(box)
        box.kill.assert_awaited_once()
        assert set(redis.store) == {_EVER_PINNED}

    @pytest.mark.asyncio
    async def test_a_revocation_that_fails_does_not_fail_the_kill_it_follows(self):
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(side_effect=ConnectionError("redis"))
        ):
            await forget_sandbox("sb-1")

    @pytest.mark.asyncio
    async def test_a_connect_that_only_pauses_or_kills_does_not_repin(self):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await connect_sandbox(cls, "sb-1", _OWNER, apply_network=False)
        box.update_network.assert_not_awaited()
        assert redis.store == {}


@pytest.mark.parametrize("address", [None, _PROXY])
@pytest.mark.asyncio
async def test_every_box_is_limited_in_what_its_daemon_can_answer(address):
    """The daemon runs in the box, so its answers are the box's."""
    created, connected = _box("sb-1"), _box("sb-1")
    cls = _sdk(created)
    cls.connect = AsyncMock(return_value=connected)
    limit = MagicMock(side_effect=lambda box: box)
    with (
        _configured(address),
        patch(f"{_M}.get_redis_async", AsyncMock(return_value=_redis())),
        patch(f"{_M}.limit_sandbox_responses", limit),
    ):
        await create_sandbox(cls, _OWNER, template="t")
        await connect_sandbox(cls, "sb-1", _OWNER, apply_network=False)

    assert [call.args for call in limit.call_args_list] == [(created,), (connected,)]


@pytest.mark.parametrize("address", [None, _PROXY])
@pytest.mark.asyncio
async def test_a_box_that_cannot_be_limited_is_killed_not_leaked(address):
    """The box runs by then, and the caller never gets a handle to stop it."""
    box = _box("sb-1")
    box.kill = AsyncMock()
    with (
        _configured(address),
        patch(f"{_M}.get_redis_async", AsyncMock(return_value=_redis())),
        patch(f"{_M}.limit_sandbox_responses", side_effect=AttributeError("_rpc")),
        pytest.raises(AttributeError),
    ):
        await create_sandbox(_sdk(box), _OWNER, template="t")
    box.kill.assert_awaited_once()


# ``.create(`` / ``.connect(`` calls that are not a sandbox's, in files that
# import the SDK.  Anything else in such a file has to be listed here to pass.
_NOT_A_SANDBOX = ("AsyncVolume.create(",)


def test_every_sdk_create_and_connect_goes_through_the_chokepoint():
    """A new direct call would create a box whose egress nobody pinned.

    Any ``.create(`` or ``.connect(`` in a file that imports the SDK counts,
    not only ``AsyncSandbox.create(``: ``connect`` is also an instance method
    that resumes a box, and the class can be imported under another name.
    """
    package = Path(backend.__file__).parent
    roots = [package, package.parent / "scripts"]
    chokepoint = Path(e2b_network.__file__).resolve()
    imports_sdk = re.compile(r"^\s*(from|import)\s+e2b", re.MULTILINE)
    call = re.compile(r"\.(create|connect)\(")
    offenders = []
    for root in roots:
        for path in root.rglob("*.py"):
            if path.name.endswith("_test.py") or path.resolve() == chokepoint:
                continue
            text = path.read_text()
            if not imports_sdk.search(text):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                code = line.split("#", 1)[0]
                # Backticked prose in a docstring is a mention, not a call.
                code = re.sub(r"``[^`]*``|`[^`]*`", "", code)
                if call.search(code) and not any(ok in code for ok in _NOT_A_SANDBOX):
                    offenders.append(f"{path.relative_to(package.parent)}:{number}")
    assert offenders == [], (
        "Direct E2B create/connect calls outside backend/util/e2b_network.py: "
        + ", ".join(offenders)
    )


@pytest.mark.parametrize(
    "line",
    [
        "sb = await AsyncSandbox.create(template=t)",
        "sb = await Box.connect(sandbox_id)",  # imported under another name
        "await sandbox.connect(timeout=60)",  # the instance method resumes a box
        "sb = await AsyncSandbox.create(",  # the call continues on the next line
    ],
)
def test_the_guard_sees_every_shape_of_a_direct_call(line, tmp_path, monkeypatch):
    package = tmp_path / "backend"
    package.mkdir()
    (package / "sneaky.py").write_text(f"from e2b import AsyncSandbox as Box\n{line}\n")
    (tmp_path / "scripts").mkdir()
    monkeypatch.setattr(backend, "__file__", str(package / "__init__.py"))
    with pytest.raises(AssertionError, match="sneaky.py:2"):
        test_every_sdk_create_and_connect_goes_through_the_chokepoint()


class TestRecordedProviders:
    """What a re-pin with no ceiling of its own keeps."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "providers, kept", [(("github",), ("github",)), ((), ()), (None, None)]
    )
    async def test_the_ceiling_on_record_is_kept(self, providers, kept):
        redis = _redis()
        owner = _OWNER.model_copy(update={"providers": providers})
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(_box("sb-1")), owner, template="t")
            assert await e2b_network.recorded_providers("sb-1") == kept

    @pytest.mark.asyncio
    async def test_the_ceiling_outlives_a_pause(self):
        """A pause revokes the credential; the desktop's re-pin after it must
        still keep the restricted turn's ceiling, not widen it to all."""
        redis = _redis()
        owner = _OWNER.model_copy(update={"providers": ("github",)})
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(_box("sb-1")), owner, template="t")
            await forget_sandbox("sb-1")
            assert await e2b_network.recorded_providers("sb-1") == ("github",)

    @pytest.mark.asyncio
    async def test_a_reconnect_replaces_the_ceiling(self):
        redis = _redis()
        box = _box("sb-1")
        narrow = _OWNER.model_copy(update={"providers": ("github",)})
        with _configured(_PROXY), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=redis)
        ):
            await create_sandbox(_sdk(box), _OWNER, template="t")
            assert await e2b_network.recorded_providers("sb-1") is None
            await connect_sandbox(_sdk(box), "sb-1", narrow)
            assert await e2b_network.recorded_providers("sb-1") == ("github",)

    @pytest.mark.asyncio
    async def test_a_box_with_no_record_keeps_no_provider(self):
        """Every box is pinned at create, so no record means it expired (a box
        paused past its TTL): keeping every provider would fail open."""
        with patch(f"{_M}.get_redis_async", AsyncMock(return_value=_redis())):
            assert await e2b_network.recorded_providers("sb-paused-for-days") == ()

    @pytest.mark.asyncio
    async def test_an_unreadable_record_keeps_no_provider(self):
        with patch(
            f"{_M}.get_redis_async", AsyncMock(side_effect=ConnectionError("down"))
        ):
            assert await e2b_network.recorded_providers("sb-1") == ()


_live_redis = pytest.mark.skipif(
    not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT),
    reason="no local Redis reachable; the run count is a script that runs on it",
)


class TestKeptBoxRuns:
    """A box block runs keep is paused by the last of them to release it, and
    whenever the count of its runs cannot be read."""

    @_live_redis
    @pytest.mark.asyncio
    async def test_only_the_last_run_to_release_a_box_pauses_it(self):
        sandbox_id = f"sb-{uuid.uuid4().hex}"
        key = e2b_network._HOLDERS_KEY_PREFIX + sandbox_id
        box = _box(sandbox_id)
        box.pause = AsyncMock()
        redis = await redis_client.get_redis_async()
        try:
            await hold_sandbox(sandbox_id)
            await hold_sandbox(sandbox_id)
            # Outlives any box E2B keeps running, so it never lapses mid-run.
            assert await redis.ttl(key) > 24 * 3600
            await release_sandbox(sandbox_id, box)
            box.pause.assert_not_awaited()
            await release_sandbox(sandbox_id, box)
            box.pause.assert_awaited_once()
            assert not await redis.exists(key)
        finally:
            await redis.delete(key)

    @_live_redis
    @pytest.mark.asyncio
    async def test_a_run_whose_connect_failed_pauses_the_box_by_id(self):
        sandbox_id = f"sb-{uuid.uuid4().hex}"
        box_key, cred_key = f"e2b:egress:box:{sandbox_id}", "e2b:egress:cred:box-x"
        redis = await redis_client.get_redis_async()
        try:
            await redis.set(box_key, "box-x")
            await redis.set(cred_key, "{}")
            with patch(f"{_M}.AsyncSandbox") as cls:
                cls.pause = AsyncMock()
                await hold_sandbox(sandbox_id)
                await release_sandbox(sandbox_id, None, api_key="k")
            cls.pause.assert_awaited_once_with(sandbox_id, api_key="k")
            assert not await redis.exists(box_key)
            assert not await redis.exists(cred_key)
        finally:
            await redis.delete(box_key)
            await redis.delete(cred_key)

    @_live_redis
    @pytest.mark.asyncio
    async def test_a_hold_during_a_pause_waits_for_the_pause_to_finish(self):
        """A run counting itself while the last run's pause is in flight lands
        after the pause, so its connect resumes the box rather than racing it."""
        sandbox_id = f"sb-{uuid.uuid4().hex}"
        key = e2b_network._HOLDERS_KEY_PREFIX + sandbox_id
        pausing, may_finish = asyncio.Event(), asyncio.Event()

        async def pause():
            pausing.set()
            await may_finish.wait()

        box = _box(sandbox_id)
        box.pause = AsyncMock(side_effect=pause)
        redis = await redis_client.get_redis_async()
        tasks: list[asyncio.Task] = []
        try:
            await hold_sandbox(sandbox_id)
            tasks.append(asyncio.create_task(release_sandbox(sandbox_id, box)))
            await asyncio.wait_for(pausing.wait(), timeout=10)
            tasks.append(asyncio.create_task(hold_sandbox(sandbox_id)))
            done, _ = await asyncio.wait({tasks[1]}, timeout=1)
            assert not done, "the hold landed while the pause was in flight"
            may_finish.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=15)
            assert int(await redis.get(key)) == 1
        finally:
            may_finish.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await redis.delete(key)

    @pytest.mark.asyncio
    async def test_a_box_is_paused_when_its_runs_cannot_be_counted(self):
        box = _box("sb-1")
        box.pause = AsyncMock()
        with patch(
            f"{_M}.get_redis_async", AsyncMock(side_effect=ConnectionError("down"))
        ):
            await hold_sandbox("sb-1")
            await release_sandbox("sb-1", box)
        box.pause.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_box_whose_pause_hangs_is_killed(self):
        async def hang():
            await asyncio.Event().wait()

        box = _box("sb-1")
        box.pause = AsyncMock(side_effect=hang)
        box.kill = AsyncMock()
        with patch(f"{_M}._KILL_TIMEOUT_SECONDS", 0.05), patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=_redis())
        ):
            # Bounded here too, so an unbounded pause fails rather than hangs.
            await asyncio.wait_for(pause_sandbox(box), timeout=5)
        box.kill.assert_awaited_once()


class TestPlatformKey:
    """Which runs must pause a box they keep: the ones whose boxes E2B opens on
    the operator's key, which is not only the platform credential's."""

    @pytest.mark.parametrize(
        "credential_id, api_key, on_platform_key",
        [
            (e2b_credentials.id, "e2b_platform", True),
            ("01234567-89ab-cdef-0123-456789abcdef", "e2b_users_own", False),
            # The SDK reads ``api_key or $E2B_API_KEY``, so a credential with
            # no key at all opens the box on the operator's.
            ("01234567-89ab-cdef-0123-456789abcdef", "", True),
            # Counted too, to fail safe, though E2B refuses a blank key.
            ("01234567-89ab-cdef-0123-456789abcdef", "   ", True),
        ],
        ids=["platform-credential", "own-key", "empty-key", "blank-key"],
    )
    def test_a_run_on_the_operators_key_is_recognised(
        self, credential_id, api_key, on_platform_key
    ):
        credentials = APIKeyCredentials(
            id=credential_id,
            provider="e2b",
            api_key=SecretStr(api_key),
            title="t",
            expires_at=None,
        )
        assert uses_platform_e2b_key(credentials) is on_platform_key

    def test_the_sdk_falls_back_from_an_empty_key(self):
        """Why the empty-key case counts, pinned on the installed SDK."""
        with patch.dict("os.environ", {"E2B_API_KEY": "e2b_platform"}):
            assert ConnectionConfig(api_key="").api_key == "e2b_platform"
            assert ConnectionConfig(api_key="e2b_users_own").api_key == "e2b_users_own"


class TestReleaseNeverRaises:
    """A block awaits ``release_sandbox`` in its ``finally``, so a box that
    will not stop must not cost the run its result."""

    @pytest.mark.asyncio
    async def test_a_box_that_neither_pauses_nor_kills_does_not_fail_the_run(self):
        box = _box("sb-1")
        box.pause = AsyncMock(side_effect=RuntimeError("pause failed"))
        box.kill = AsyncMock(side_effect=RuntimeError("kill failed"))
        with patch(f"{_M}.get_redis_async", AsyncMock(return_value=_redis())):
            await release_sandbox("sb-1", box)
        box.kill.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_box_paused_by_id_it_cannot_forget_does_not_fail_the_run(self):
        with patch(f"{_M}.AsyncSandbox") as cls, patch(
            f"{_M}.get_redis_async", AsyncMock(return_value=_redis())
        ), patch(
            f"{_M}.forget_sandbox", AsyncMock(side_effect=RuntimeError("redis down"))
        ):
            cls.pause = AsyncMock()
            await release_sandbox("sb-1", None, api_key="k")
        cls.pause.assert_awaited_once_with("sb-1", api_key="k")


# A block's box on its own E2B key: outside the running-box limits, so the
# create and connect below are the pin alone.
_BLOCK_OWNER = EgressOwner(kind="block", id="user-1", user_id="user-1")


class TestProxyCA:
    """A pinned box is made to trust the proxy's CA; an unpinned one is not."""

    @pytest.mark.asyncio
    async def test_create_and_connect_install_it_on_a_pinned_box(self):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        trust = AsyncMock(return_value={})
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}.trust_proxy_ca", trust),
        ):
            await create_sandbox(cls, _BLOCK_OWNER, template="t", api_key="own")
            await connect_sandbox(cls, "sb-1", _BLOCK_OWNER, api_key="own")
        assert [(c.args, c.kwargs) for c in trust.await_args_list] == [
            ((box,), {"fresh": True}),
            ((box,), {"chat": False}),
        ]

    @pytest.mark.asyncio
    async def test_a_chats_box_reconnects_as_a_chats(self):
        box, redis = _box("sb-1"), _redis()
        trust = AsyncMock(return_value={})
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}.trust_proxy_ca", trust),
            patch(f"{_M}._on_platform_key", return_value=False),
        ):
            await connect_sandbox(_sdk(box), "sb-1", _OWNER, api_key="k")
        trust.assert_awaited_once_with(box, chat=True)

    @pytest.mark.asyncio
    async def test_nothing_is_installed_without_a_proxy_or_without_a_pin(self):
        box, redis = _box("sb-1"), _redis()
        cls = _sdk(box)
        trust = AsyncMock(return_value={})
        with (
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}.trust_proxy_ca", trust),
        ):
            with _configured(None):
                await create_sandbox(cls, _BLOCK_OWNER, template="t", api_key="own")
                await connect_sandbox(cls, "sb-1", _BLOCK_OWNER, api_key="own")
                assert await proxy_trust_envs(box) == {}
            with _configured(_PROXY):
                # A connect that only pauses or kills the box pins nothing.
                await connect_sandbox(
                    cls, "sb-1", _BLOCK_OWNER, apply_network=False, api_key="own"
                )
        trust.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_create_cancelled_during_the_install_kills_the_box(self):
        """A caller's timeout lands mid-install: the box it never got back is
        killed, and its credential forgotten, rather than left running."""
        box, redis = _box("sb-1"), _redis()
        box.kill = AsyncMock()
        cls = _sdk(box)
        minted = ProxyCredential(username="box-a1", secret="s")
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=redis)),
            patch(f"{_M}._mint", return_value=minted),
            patch(
                f"{_M}.trust_proxy_ca", AsyncMock(side_effect=asyncio.CancelledError)
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await create_sandbox(cls, _BLOCK_OWNER, template="t", api_key="own")
        box.kill.assert_awaited_once()
        assert "e2b:egress:cred:box-a1" not in redis.store

    @pytest.mark.asyncio
    async def test_a_failed_create_installs_nothing(self):
        cls = MagicMock()
        cls.create = AsyncMock(side_effect=RuntimeError("E2B down"))
        trust = AsyncMock(return_value={})
        with (
            _configured(_PROXY),
            patch(f"{_M}.get_redis_async", AsyncMock(return_value=_redis())),
            patch(f"{_M}.trust_proxy_ca", trust),
            pytest.raises(RuntimeError),
        ):
            await create_sandbox(cls, _BLOCK_OWNER, template="t", api_key="own")
        trust.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_kernel_gets_what_the_boxs_install_recorded_without_installing(
        self,
    ):
        envs = {"NODE_EXTRA_CA_CERTS": "/ca.pem"}
        lookup, trust = AsyncMock(return_value=envs), AsyncMock()
        with (
            _configured(_PROXY),
            patch(f"{_M}.box_pinned", AsyncMock(return_value=True)),
            patch(f"{_M}.trusted_envs", lookup),
            patch(f"{_M}.trust_proxy_ca", trust),
        ):
            assert await proxy_trust_envs(_box("sb-1")) == envs
        lookup.assert_awaited_once_with("sb-1")
        trust.assert_not_awaited()
