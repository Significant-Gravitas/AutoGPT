"""What AutoGPT keeps in the OS keychain: the name a person reads there,
which items are read when, and how what an earlier version kept under its
own name is carried over.

Every test here stands in for the keychain itself (Keychain): none reaches
the keychain of whoever runs the tests.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import keyring
import keyring.errors
import pytest

import autogpt_local_executor
from autogpt_local_executor import audit, auth, cli, doctor, keychain
from autogpt_local_executor.audit import AuditKeyError, AuditWriter
from autogpt_local_executor.auth import KeptSignIn, KeychainTokenStore, OAuthFlow, RefreshedTokens
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.keychain import EARLIER_SERVICE, SERVICE
from autogpt_local_executor.recording import crypto
from autogpt_local_executor.tray import hooks

AUDIT_KEY = "audit_key"
PACKAGE = Path(autogpt_local_executor.__file__).parent


class Keychain:
    """Stands in for the keychain: what it holds, and every call made of
    it, in order, as (what, service, account)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.held: dict[tuple[str, str], str] = {}
        self.calls: list[tuple[str, str, str]] = []
        monkeypatch.setattr(keyring, "get_password", self._get)
        monkeypatch.setattr(keyring, "set_password", self._set)
        monkeypatch.setattr(keyring, "delete_password", self._delete)
        # The audit key's code has keyring pick its backend first.
        monkeypatch.setattr(keyring, "get_keyring", lambda: self)

    def _get(self, service: str, account: str) -> str | None:
        self.calls.append(("read", service, account))
        return self.held.get((service, account))

    def _set(self, service: str, account: str, value: str) -> None:
        self.calls.append(("write", service, account))
        self.held[(service, account)] = value

    def _delete(self, service: str, account: str) -> None:
        self.calls.append(("delete", service, account))
        if (service, account) not in self.held:
            raise keyring.errors.PasswordDeleteError(account)
        del self.held[(service, account)]

    def reads(self) -> list[tuple[str, str]]:
        return [(service, account) for what, service, account in self.calls if what == "read"]


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> Keychain:
    return Keychain(monkeypatch)


def _autogpt_takes_every_revocation(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for the address a sign-out asks AutoGPT at: each token
    that is sent, in order."""
    sent: list[str] = []

    class Client:
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def post(self, _url: str, *, json: dict[str, str]) -> SimpleNamespace:
            sent.append(json["token"])
            return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(auth.httpx, "AsyncClient", Client)
    return sent


class _Clock:
    """Stands in for the clock a start's look is timed by."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(KeychainTokenStore, "_clock", staticmethod(clock))
    return clock


def _config(tmp_path: Path) -> ShimConfig:
    return ShimConfig(
        platform_url="https://platform.example.com",
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "audit.log",
    )


# ── The name ─────────────────────────────────────────────────────────────────


def test_what_a_person_reads_in_the_keychain_is_the_products_name() -> None:
    """macOS quotes it in its dialog, Windows' Credential Manager shows it
    as the credential's address and a Linux keyring in the item's label."""
    assert SERVICE == "AutoGPT"
    assert (auth.KEYCHAIN_SERVICE, audit.KEYCHAIN_SERVICE, crypto.KEYCHAIN_SERVICE) == (
        SERVICE,
    ) * 3
    assert EARLIER_SERVICE == "autogpt-local-executor"


def test_no_module_names_a_keychain_service_of_its_own() -> None:
    """Every keychain call of the package is given its service by a name
    (the one people read, or the earlier one where an item is carried
    over), never as text of its own: a second spelling was how three
    modules came to hold one name three times."""
    literal = []
    for source in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get_password", "set_password", "delete_password")
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                literal.append(f"{source.relative_to(PACKAGE)}:{node.lineno}")
    assert literal == []


def test_a_new_install_keeps_nothing_under_the_earlier_name(tmp_path: Path, held: Keychain) -> None:
    config = _config(tmp_path)

    asyncio.run(KeychainTokenStore(config).store_tokens("access", "refresh"))
    audit.get_or_create_audit_key(config.audit_log_path)
    crypto.get_or_create_recording_key()
    assert doctor._round_trip(keyring, "a keychain").marker == "OK"

    assert {service for service, _account in held.held} == {SERVICE}
    assert {service for what, service, _account in held.calls if what == "write"} == {SERVICE}


# ── The sign-in ──────────────────────────────────────────────────────────────


def test_a_sign_in_an_earlier_version_kept_is_moved_at_its_first_read(
    tmp_path: Path, held: Keychain
) -> None:
    """Nobody signs in again after the name changed: the first read finds
    what the earlier version kept, and from then on it is under the name
    people read and nowhere else."""
    store = KeychainTokenStore(_config(tmp_path))
    record = store._record("the-access", "the-refresh")
    held.held[(EARLIER_SERVICE, store._record_key)] = record

    assert asyncio.run(store.get_access_token()) == "the-access"

    assert held.held == {(SERVICE, store._record_key): record}
    # One read of the earlier item: on macOS each is a question on the screen.
    assert held.reads().count((EARLIER_SERVICE, store._record_key)) == 1
    held.calls.clear()
    assert asyncio.run(store.get_refresh_token()) == "the-refresh"
    assert held.reads() == [(SERVICE, store._record_key)]


def test_a_sign_in_that_was_moved_is_refreshed_like_any_other(
    tmp_path: Path, held: Keychain
) -> None:
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(EARLIER_SERVICE, store._record_key)] = store._record("access", "refresh")

    async def refresh() -> bool:
        async with store.turn():
            return await store.store_refreshed(RefreshedTokens("refresh", "access-2", "refresh-2"))

    assert asyncio.run(refresh()) is True
    assert held.held == {(SERVICE, store._record_key): store._record("access-2", "refresh-2")}


def test_the_move_is_made_in_the_stored_sign_ins_turn(
    tmp_path: Path, held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While another use of the stored sign-in has its turn (an earlier
    version's refresh, say, which reads and writes the earlier item), a
    read gives what is there and moves nothing: a move then could put a
    pair that refresh is using up under the new name."""
    monkeypatch.setattr(auth, "CARRY_OVER_TURN_SECONDS", 0.05)
    store = KeychainTokenStore(_config(tmp_path))
    record = store._record("access", "refresh")
    held.held[(EARLIER_SERVICE, store._record_key)] = record
    another = auth._Turn(store._record_key)
    another.take(1)
    try:
        assert store.signed_in() is True
        assert held.held == {(EARLIER_SERVICE, store._record_key): record}
    finally:
        another.release()

    assert store.signed_in() is True
    assert held.held == {(SERVICE, store._record_key): record}


def test_a_sign_in_stored_while_a_read_waited_for_the_turn_is_the_one_read(
    tmp_path: Path, held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = KeychainTokenStore(_config(tmp_path))
    stale, newer = store._record("stale", "stale"), store._record("newer", "newer")
    held.held[(EARLIER_SERVICE, store._record_key)] = stale
    answer = held._get

    def stored_meanwhile(service: str, account: str) -> str | None:
        found = answer(service, account)
        if (service, account) == (SERVICE, store._record_key) and found is None:
            # After the look that found nothing, before the one in the turn.
            held.held[(service, account)] = newer
        return found

    monkeypatch.setattr(keyring, "get_password", stored_meanwhile)

    assert asyncio.run(store.get_access_token()) == "newer"
    assert held.held[(SERVICE, store._record_key)] == newer


def test_a_new_sign_in_and_a_sign_out_take_the_earlier_one_away(
    tmp_path: Path, held: Keychain
) -> None:
    """Left under the earlier name, it would be read again, and carried
    over, once the name people read held nothing."""
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(EARLIER_SERVICE, store._record_key)] = store._record("old", "old")

    asyncio.run(store.store_tokens("new", "new"))
    assert held.held == {(SERVICE, store._record_key): store._record("new", "new")}

    held.held[(EARLIER_SERVICE, store._record_key)] = store._record("old", "old")
    asyncio.run(store.clear_tokens())
    assert held.held == {}
    assert store.signed_in() is False


def test_a_sign_out_reads_the_sign_in_once(
    tmp_path: Path, held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    store = KeychainTokenStore(config)
    held.held[(SERVICE, store._record_key)] = store._record("access", "refresh")
    sent = _autogpt_takes_every_revocation(monkeypatch)

    assert asyncio.run(OAuthFlow(config, store).revoke_tokens()) is True

    assert sent == ["access", "refresh"]
    assert held.reads() == [(SERVICE, store._record_key)]
    assert held.held == {}


@pytest.mark.parametrize(
    ("written_down", "kept_under"),
    [(EARLIER_SERVICE, SERVICE), (SERVICE, EARLIER_SERVICE), (SERVICE, SERVICE)],
)
def test_removal_ends_a_sign_in_under_either_name(
    held: Keychain, written_down: str, kept_under: str
) -> None:
    """The note of a sign-in may be from before it was moved, or after."""
    kept = KeptSignIn(written_down, "oauth_v1_x", "https://example.com/revoke", "a-client")
    held.held[(kept_under, kept.entry)] = "not a sign-in that can be revoked"

    assert auth.end_kept_sign_in(kept, seconds=5) == auth.Ended("deleted", in_turn=True)
    assert held.held == {}


def test_a_sign_in_written_down_under_both_names_is_ended_once() -> None:
    entry = {"entry": "oauth_v1_x", "revoke_url": "https://example.com/revoke", "client_id": "c"}
    noted = [{**entry, "service": EARLIER_SERVICE}, {**entry, "service": SERVICE}]

    assert hooks._sign_ins(noted) == [KeptSignIn(SERVICE, "oauth_v1_x", entry["revoke_url"], "c")]


def test_a_sign_in_is_stored_though_the_earlier_one_cannot_be_taken_away(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = KeychainTokenStore(_config(tmp_path))

    def locked(_service: str, _account: str) -> None:
        raise keyring.errors.KeyringLocked("the keychain is locked")

    monkeypatch.setattr(keyring, "delete_password", locked)

    asyncio.run(store.store_tokens("access", "refresh"))

    assert held.held == {(SERVICE, store._record_key): store._record("access", "refresh")}
    assert "could not be removed (KeyringLocked)" in caplog.text


# ── A start ──────────────────────────────────────────────────────────────────


def test_a_start_in_a_test_asks_no_keychain_whether_a_sign_in_is_kept(
    tmp_path: Path, held: Keychain
) -> None:
    """Most tests of a start leave the token store as it is: with the real
    look they read the keychain of whoever ran them (tests/conftest.py)."""
    assert KeychainTokenStore(_config(tmp_path)).look_for_a_start() is True
    assert held.calls == []


def test_a_start_reads_its_sign_in_once(
    tmp_path: Path, held: Keychain, the_real_look_for_a_start: None
) -> None:
    """The look a start makes before its daemon is built is the read its
    first connection would make, and stands in for it."""
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(SERVICE, store._record_key)] = store._record("access", "refresh")

    assert store.look_for_a_start() is True
    assert asyncio.run(store.get_access_token()) == "access"
    assert held.reads() == [(SERVICE, store._record_key)]

    # Only that one: every later connection reads for itself.
    assert asyncio.run(store.get_access_token()) == "access"
    assert len(held.reads()) == 2


@pytest.mark.parametrize("said", [True, False], ids=["its reads done", "never said so"])
def test_a_look_that_is_no_longer_young_is_not_what_a_connection_goes_by(
    tmp_path: Path,
    held: Keychain,
    clock: _Clock,
    the_real_look_for_a_start: None,
    said: bool,
) -> None:
    """A daemon that is paused before it connects does so much later, and
    another program may have signed this computer out by then. A look
    whose start never said that its reads were done ages from the look
    itself."""
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(SERVICE, store._record_key)] = store._record("access", "refresh")
    assert store.look_for_a_start() is True
    if said:
        store.start_reads_done()
    del held.held[(SERVICE, store._record_key)]

    clock.now += auth.START_LOOK_SECONDS + 1

    assert asyncio.run(store.get_access_token()) is None


def test_the_looks_time_is_counted_from_when_the_starts_reads_are_done(
    tmp_path: Path, held: Keychain, clock: _Clock, the_real_look_for_a_start: None
) -> None:
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(SERVICE, store._record_key)] = store._record("access", "refresh")
    assert store.look_for_a_start() is True

    clock.now += 600.0  # a person, at the question about the audit log's key
    store.start_reads_done()
    clock.now += auth.START_LOOK_SECONDS - 1

    assert asyncio.run(store.get_access_token()) == "access"
    assert held.reads() == [(SERVICE, store._record_key)]


@pytest.mark.asyncio
async def test_a_slow_answer_about_the_audit_key_costs_no_second_read_of_the_sign_in(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
    the_real_look_for_a_start: None,
) -> None:
    """On a Mac the read of the audit log's key can wait for a person, and
    it comes after the start's look at the sign-in. Counted from the look,
    ten minutes at that question used the look up, and the first
    connection read the sign-in again: one more question, for whoever had
    pressed Allow and not Always Allow."""
    import autogpt_local_executor.daemon as daemon_module

    config = _config(tmp_path)
    record = KeychainTokenStore(config)._record_key
    held.held[(SERVICE, record)] = KeychainTokenStore(config)._record("access", "refresh")
    held.held[(SERVICE, AUDIT_KEY)] = "ab" * 32
    answer = held._get

    def a_person_takes_ten_minutes(service: str, account: str) -> str | None:
        if account == AUDIT_KEY:
            clock.now += 600.0
        return answer(service, account)

    monkeypatch.setattr(keyring, "get_password", a_person_takes_ten_minutes)
    connected_with: list[str | None] = []

    async def to_its_first_connection(daemon: daemon_module.ShimDaemon) -> None:
        connected_with.append(await daemon._get_access_token(refresh_on_fail=False))

    monkeypatch.setattr(daemon_module.ShimDaemon, "run", to_its_first_connection)

    assert await cli._cmd_start(config) == 0

    assert connected_with == ["access"]
    assert held.reads() == [(SERVICE, record), (SERVICE, AUDIT_KEY)]


def test_a_sign_out_after_the_look_is_not_undone_by_it(
    tmp_path: Path, held: Keychain, the_real_look_for_a_start: None
) -> None:
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(SERVICE, store._record_key)] = store._record("access", "refresh")
    assert store.look_for_a_start() is True

    asyncio.run(store.clear_tokens())

    assert asyncio.run(store.get_access_token()) is None


@pytest.mark.asyncio
async def test_a_start_with_no_sign_in_reads_no_audit_key(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    the_real_look_for_a_start: None,
) -> None:
    """What a Mac held from an install months before, when the app was
    installed again and started before anyone had signed in: macOS asked
    about the read of that install's audit key, on top of the app's first
    window. A start with no sign-in has no use for the key, and nothing
    else an earlier install left is read at all."""
    config = _config(tmp_path)
    left_behind = {
        (EARLIER_SERVICE, AUDIT_KEY): "ab" * 32,
        (EARLIER_SERVICE, "recording_key"): "cd" * 32,
        (EARLIER_SERVICE, "access_token"): "an-old-access-token",
        (EARLIER_SERVICE, "refresh_token"): "an-old-refresh-token",
    }
    held.held.update(left_behind)
    monkeypatch.delenv("AUTOGPT_SHIM_SUPERVISOR", raising=False)
    record = KeychainTokenStore(config)._record_key

    assert await cli._cmd_start(config) == 77

    assert "No credentials for this deployment" in capsys.readouterr().err
    # The sign-in's own name, the same again in the record's turn, and the
    # name an earlier version kept one under: none is there, and an item
    # that is not there asks nothing. One read more would be of something
    # the earlier install left, and on a Mac a question on the screen.
    assert held.reads() == [(SERVICE, record), (SERVICE, record), (EARLIER_SERVICE, record)]
    assert held.held == left_behind
    assert not config.audit_log_path.exists()


@pytest.mark.asyncio
async def test_a_start_with_a_sign_in_reads_two_items_and_no_other(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    the_real_look_for_a_start: None,
) -> None:
    """The sign-in, once, and the audit log's key: never the recording
    key, which nothing uses while recording is not offered, and never the
    `access_token` and `refresh_token` items of the earliest versions."""
    import autogpt_local_executor.daemon as daemon_module

    config = _config(tmp_path)
    record = KeychainTokenStore(config)._record_key
    held.held.update(
        {
            (SERVICE, record): KeychainTokenStore(config)._record("access", "refresh"),
            (SERVICE, AUDIT_KEY): "ab" * 32,
            (SERVICE, "recording_key"): "cd" * 32,
            (EARLIER_SERVICE, "access_token"): "an-old-access-token",
            (EARLIER_SERVICE, "refresh_token"): "an-old-refresh-token",
        }
    )
    connected_with: list[str | None] = []

    async def to_its_first_connection(daemon: daemon_module.ShimDaemon) -> None:
        connected_with.append(await daemon._get_access_token(refresh_on_fail=False))

    monkeypatch.setattr(daemon_module.ShimDaemon, "run", to_its_first_connection)

    assert await cli._cmd_start(config) == 0

    assert connected_with == ["access"]
    assert held.reads() == [(SERVICE, record), (SERVICE, AUDIT_KEY)]


@pytest.mark.asyncio
@pytest.mark.parametrize("pause", ["set", "not to be told"])
async def test_a_paused_start_looks_for_no_sign_in_and_stays_running(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    the_real_look_for_a_start: None,
    pause: str,
) -> None:
    """A paused daemon makes no connection, so it reads no sign-in, and it
    stays running whether or not one is kept: whatever started it needn't
    start it again, and the Windows app asks it, and nothing else, whether
    an update may go in. Ended as "no sign-in", it was never there to ask."""
    import autogpt_local_executor.daemon as daemon_module
    from autogpt_local_executor import local_state

    config = _config(tmp_path)
    held.held[(SERVICE, AUDIT_KEY)] = "ab" * 32
    if pause == "set":
        local_state.pause(local_state.folder(config))
    else:
        monkeypatch.setattr(local_state, "pause_set", lambda _where: None)
    ran: list[bool] = []

    async def stays_paused(_daemon: daemon_module.ShimDaemon) -> None:
        ran.append(True)

    monkeypatch.setattr(daemon_module.ShimDaemon, "run", stays_paused)

    assert await cli._cmd_start(config) == 0

    assert ran == [True]
    assert held.reads() == [(SERVICE, AUDIT_KEY)]


def test_a_start_whose_keychain_cannot_be_asked_is_the_daemons_to_end(
    the_real_look_for_a_start: None, caplog: pytest.LogCaptureFixture
) -> None:
    """Only a keychain that answers, and holds no sign-in, ends a start
    before its daemon is built. What kind of failure it was is in the
    log, and never its text."""

    class Store:
        def look_for_a_start(self) -> bool:
            raise keyring.errors.KeyringLocked("what the keychain said")

    caplog.set_level(logging.DEBUG, logger="autogpt_local_executor.cli")

    assert cli._end_where_no_sign_in_is_kept(Store()) is False  # type: ignore[arg-type]

    assert "could not be asked: KeyringLocked" in caplog.text
    assert "what the keychain said" not in caplog.text


# ── The audit log's key ──────────────────────────────────────────────────────


def test_the_audit_key_an_earlier_version_kept_goes_on_signing_its_log(
    tmp_path: Path, held: Keychain
) -> None:
    """No audit log is refused after the name changed: the key found under
    the earlier name is the one the log was signed with."""
    key = b"k" * 32
    log = tmp_path / "audit.log"
    asyncio.run(
        AuditWriter(path=log, audit_key=key).write("SHIM_START", request_id=None, details={})
    )
    held.held[(EARLIER_SERVICE, AUDIT_KEY)] = key.hex()

    found = audit.get_or_create_audit_key(log)

    assert found == key
    asyncio.run(
        AuditWriter(path=log, audit_key=found).write("SHIM_START", request_id=None, details={})
    )
    assert AuditWriter.verify(log, found) == []
    # Under the name people read from now on, and still where an older
    # version would look for it: the key never changes.
    assert held.held == {(SERVICE, AUDIT_KEY): key.hex(), (EARLIER_SERVICE, AUDIT_KEY): key.hex()}
    held.calls.clear()
    assert audit.get_or_create_audit_key(log) == key
    assert held.reads() == [(SERVICE, AUDIT_KEY)]


def test_an_audit_command_finds_the_key_an_earlier_version_kept(held: Keychain) -> None:
    held.held[(EARLIER_SERVICE, AUDIT_KEY)] = "ab" * 32

    assert audit.load_audit_key() == bytes.fromhex("ab" * 32)


def test_a_value_under_the_earlier_name_that_is_no_key_is_copied_nowhere(held: Keychain) -> None:
    held.held[(EARLIER_SERVICE, AUDIT_KEY)] = "not a key"

    with pytest.raises(AuditKeyError, match="malformed"):
        audit.get_or_create_audit_key()

    assert held.held == {(EARLIER_SERVICE, AUDIT_KEY): "not a key"}


def test_a_start_that_finds_no_keychain_at_first_says_so_of_an_earlier_value_that_is_no_key(
    held: Keychain,
) -> None:
    """Said as a value that is no key, which no restart mends, and not as
    a keychain that may still be locked, which a start waits out."""
    held.held[(EARLIER_SERVICE, AUDIT_KEY)] = "not a key"

    with pytest.raises(AuditKeyError, match="malformed"):
        audit._keychain_key_meanwhile(keyring)


def test_an_earlier_key_that_cannot_be_copied_is_the_key_all_the_same(
    held: Keychain, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    held.held[(EARLIER_SERVICE, AUDIT_KEY)] = "ab" * 32

    def refuses(_service: str, _account: str, _value: str) -> None:
        raise keyring.errors.PasswordSetError("the keychain took nothing")

    monkeypatch.setattr(keyring, "set_password", refuses)

    assert audit.get_or_create_audit_key() == bytes.fromhex("ab" * 32)
    assert "could not be copied" in caplog.text
    assert "took nothing" not in caplog.text


# ── An item another version of the Mac build wrote ───────────────────────────


class _Refused(Exception):
    """What keyring's macOS backend raises from, with macOS's status."""


def _keychain_on(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    """Have keychain.py, and nothing else, take `platform` for the system
    it runs on. The rest of the program stays on the system the tests run
    on: with `sys.platform` itself changed, the lock of a sign-in's turn
    took the calls of a system that is not there (fcntl, on Windows)."""
    monkeypatch.setattr(keychain, "sys", SimpleNamespace(platform=platform))


_Tool = Callable[[list[str]], "subprocess.CompletedProcess[bytes]"]


def _refusing(
    held: Keychain,
    status: int,
    monkeypatch: pytest.MonkeyPatch,
    *,
    own: frozenset[tuple[str, str]] = frozenset(),
    tool: _Tool | None = None,
) -> list[list[str]]:
    """Have the keychain refuse, with `status`, a write over and a delete
    of what it holds, as macOS does to a program that did not write the
    item, and note each run of macOS's own tool. The items in `own` are
    this program's, which it may write over and delete. The tool deletes
    what it is asked to, unless the test hands in a `tool` of its own."""
    ran: list[list[str]] = []

    def write(service: str, account: str, value: str) -> None:
        if (service, account) in held.held and (service, account) not in own:
            raise keyring.errors.PasswordSetError("refused") from _Refused(status, "Unknown Error")
        held.held[(service, account)] = value

    def delete(service: str, account: str) -> None:
        if (service, account) not in held.held:
            raise keyring.errors.PasswordDeleteError("none") from _Refused(-25300, "Item not found")
        if (service, account) not in own:
            raise keyring.errors.PasswordDeleteError("refused") from _Refused(status, "Unknown")
        del held.held[(service, account)]

    def security(arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        ran.append(arguments)
        if tool is not None:
            return tool(arguments)
        gone = held.held.pop((arguments[2], arguments[4]), None)
        return subprocess.CompletedProcess(arguments, 0 if gone is not None else 44)

    monkeypatch.setattr(keyring, "set_password", write)
    monkeypatch.setattr(keyring, "delete_password", delete)
    monkeypatch.setattr(keychain, "_run_security", security)
    return ran


def _ends_with_an_error(arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(arguments, 1)


def _takes_too_long(arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    raise subprocess.TimeoutExpired(arguments, 15.0)


# The two ways macOS's own tool can fail to delete an item.
_the_tool_fails = pytest.mark.parametrize(
    ("tool", "logged"),
    [
        (_ends_with_an_error, "macOS's keychain tool deleted nothing (it ended with 1)"),
        (_takes_too_long, "macOS's keychain tool could not be run: TimeoutExpired"),
    ],
    ids=["ends with an error", "takes too long"],
)


def test_on_a_mac_a_version_stores_over_what_the_one_before_it_wrote(
    held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS refuses a program's delete of an item another program wrote,
    with no dialog, and each version of the Mac build is another program
    to it: a refreshed sign-in could be read and then not stored."""
    _keychain_on(monkeypatch, "darwin")
    held.held[(SERVICE, "oauth_v1_x")] = "the pair the version before stored"
    ran = _refusing(held, -25244, monkeypatch)

    keychain.write(keyring, SERVICE, "oauth_v1_x", "the refreshed pair")

    assert held.held == {(SERVICE, "oauth_v1_x"): "the refreshed pair"}
    assert ran == [["delete-generic-password", "-s", SERVICE, "-a", "oauth_v1_x"]]


@pytest.mark.parametrize(
    ("platform", "status"),
    [("darwin", -25308), ("darwin", -25293), ("linux", -25244), ("win32", -25244)],
)
def test_no_other_failed_write_deletes_what_is_there(
    held: Keychain, monkeypatch: pytest.MonkeyPatch, platform: str, status: int
) -> None:
    """A keychain that is locked fails the same call: deleting then would
    lose the sign-in with nothing stored in its place."""
    _keychain_on(monkeypatch, platform)
    held.held[(SERVICE, "oauth_v1_x")] = "what is there"
    ran = _refusing(held, status, monkeypatch)

    with pytest.raises(keyring.errors.PasswordSetError):
        keychain.write(keyring, SERVICE, "oauth_v1_x", "new")

    assert (held.held, ran) == ({(SERVICE, "oauth_v1_x"): "what is there"}, [])


def test_on_a_mac_what_another_version_wrote_is_deleted_and_an_absent_item_asks_no_tool(
    held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keychain_on(monkeypatch, "darwin")
    held.held[(EARLIER_SERVICE, "oauth_v1_x")] = "an earlier version's"
    ran = _refusing(held, -25244, monkeypatch)

    # Gone both times: deleted, and then not there to be deleted.
    assert keychain.forget(keyring, EARLIER_SERVICE, "oauth_v1_x") is True
    assert keychain.forget(keyring, EARLIER_SERVICE, "oauth_v1_x") is True

    assert held.held == {}
    assert ran == [["delete-generic-password", "-s", EARLIER_SERVICE, "-a", "oauth_v1_x"]]


def test_a_tool_that_cannot_be_run_leaves_the_failure_as_it_was(
    held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keychain_on(monkeypatch, "darwin")
    held.held[(SERVICE, "oauth_v1_x")] = "what is there"
    _refusing(held, -25244, monkeypatch)

    def missing(_arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        raise FileNotFoundError("/usr/bin/security")

    monkeypatch.setattr(keychain, "_run_security", missing)

    with pytest.raises(keyring.errors.PasswordSetError):
        keychain.write(keyring, SERVICE, "oauth_v1_x", "new")
    assert keychain.forget(keyring, SERVICE, "oauth_v1_x") is False
    assert held.held == {(SERVICE, "oauth_v1_x"): "what is there"}


@_the_tool_fails
def test_an_item_macos_own_tool_did_not_delete_is_not_said_to_be_gone(
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tool: _Tool,
    logged: str,
) -> None:
    _keychain_on(monkeypatch, "darwin")
    held.held[(EARLIER_SERVICE, "oauth_v1_x")] = "an earlier version's"
    ran = _refusing(held, -25244, monkeypatch, tool=tool)

    assert keychain.forget(keyring, EARLIER_SERVICE, "oauth_v1_x") is False

    assert held.held == {(EARLIER_SERVICE, "oauth_v1_x"): "an earlier version's"}
    assert ran == [["delete-generic-password", "-s", EARLIER_SERVICE, "-a", "oauth_v1_x"]]
    assert logged in caplog.text


def test_on_a_mac_a_delete_that_fails_for_another_reason_leaves_the_item_and_says_so(
    held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A keychain that is locked, say: not macOS's word for an item that
    is not there, and not one the tool is run for."""
    _keychain_on(monkeypatch, "darwin")
    held.held[(SERVICE, "oauth_v1_x")] = "what is there"
    ran = _refusing(held, -25308, monkeypatch)

    assert keychain.forget(keyring, SERVICE, "oauth_v1_x") is False
    assert (held.held, ran) == ({(SERVICE, "oauth_v1_x"): "what is there"}, [])


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_an_item_the_keychain_does_not_hold_is_gone(
    held: Keychain, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """As every keychain but macOS's says it, with no status: on the Mac
    jobs too, where the tests' stand-ins say it so."""
    _keychain_on(monkeypatch, platform)

    assert keychain.forget(keyring, SERVICE, "never-stored") is True


@_the_tool_fails
def test_a_move_says_in_its_log_that_the_earlier_sign_in_is_still_there(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tool: _Tool,
    logged: str,
) -> None:
    _keychain_on(monkeypatch, "darwin")
    store = KeychainTokenStore(_config(tmp_path))
    record = store._record("the-access", "the-refresh")
    held.held[(EARLIER_SERVICE, store._record_key)] = record
    _refusing(held, -25244, monkeypatch, tool=tool)

    assert asyncio.run(store.get_access_token()) == "the-access"

    assert held.held == {
        (SERVICE, store._record_key): record,
        (EARLIER_SERVICE, store._record_key): record,
    }
    assert "could not be removed (it is still there)" in caplog.text
    assert "the-access" not in caplog.text and "the-refresh" not in caplog.text


@_the_tool_fails
def test_a_sign_out_fails_where_the_earlier_sign_in_is_still_there(
    tmp_path: Path,
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tool: _Tool,
    logged: str,
) -> None:
    """Said to be done, the sign-out was undone by the next read, which
    found the earlier sign-in and carried it over: the computer read as
    signed in, with a sign-in AutoGPT had just ended. It fails with the
    words it has for any sign-in it could not remove."""
    _keychain_on(monkeypatch, "darwin")
    config = _config(tmp_path)
    store = KeychainTokenStore(config)
    new, earlier = (SERVICE, store._record_key), (EARLIER_SERVICE, store._record_key)
    held.held[new] = held.held[earlier] = store._record("access", "refresh")
    ran = _refusing(held, -25244, monkeypatch, own=frozenset({new}), tool=tool)
    sent = _autogpt_takes_every_revocation(monkeypatch)

    assert asyncio.run(cli._cmd_revoke(config)) == 1

    assert "Token revocation did not complete" in capsys.readouterr().out
    assert sent == ["access", "refresh"]
    assert held.held == {earlier: store._record("access", "refresh")}
    assert ran == [["delete-generic-password", "-s", EARLIER_SERVICE, "-a", store._record_key]]


def test_a_sign_out_tries_each_name_though_one_is_still_there(
    tmp_path: Path, held: Keychain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _keychain_on(monkeypatch, "darwin")
    store = KeychainTokenStore(_config(tmp_path))
    new, earlier = (SERVICE, store._record_key), (EARLIER_SERVICE, store._record_key)
    held.held[new] = held.held[earlier] = store._record("access", "refresh")

    def deletes_the_earlier_one_alone(arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        if arguments[2] == SERVICE:
            return subprocess.CompletedProcess(arguments, 1)
        del held.held[(arguments[2], arguments[4])]
        return subprocess.CompletedProcess(arguments, 0)

    _refusing(held, -25244, monkeypatch, tool=deletes_the_earlier_one_alone)

    with pytest.raises(keyring.errors.PasswordDeleteError, match="could not be removed"):
        asyncio.run(store.clear_tokens())

    assert held.held == {new: store._record("access", "refresh")}


@_the_tool_fails
def test_removal_does_not_say_deleted_of_a_sign_in_that_is_still_there(
    held: Keychain,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tool: _Tool,
    logged: str,
) -> None:
    _keychain_on(monkeypatch, "darwin")
    kept = KeptSignIn(SERVICE, "oauth_v1_x", "https://example.com/revoke", "a-client")
    held.held[(SERVICE, kept.entry)] = "not a sign-in that can be revoked"
    _refusing(held, -25244, monkeypatch, tool=tool)

    assert auth.end_kept_sign_in(kept, seconds=5) == auth.Ended("kept", in_turn=True)

    assert held.held == {(SERVICE, kept.entry): "not a sign-in that can be revoked"}
    assert "could not be deleted from this computer's keychain" in caplog.text


def test_every_test_is_kept_from_macos_own_keychain_tool() -> None:
    """It deletes from the login keychain of whoever runs it."""
    with pytest.raises(AssertionError, match="real keychain tool"):
        keychain._run_security(["delete-generic-password", "-s", "a", "-a", "b"])


def test_the_tool_is_given_only_the_two_names(
    monkeypatch: pytest.MonkeyPatch, the_real_keychain_tool: Callable[[list[str]], object]
) -> None:
    ran: list[tuple[list[str], dict[str, object]]] = []

    def run(argv: list[str], **how: object) -> subprocess.CompletedProcess[bytes]:
        ran.append((argv, how))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)

    the_real_keychain_tool(["delete-generic-password", "-s", SERVICE, "-a", "an-account"])

    ((argv, how),) = ran
    assert argv == [
        "/usr/bin/security",
        "delete-generic-password",
        "-s",
        SERVICE,
        "-a",
        "an-account",
    ]
    assert how["stdin"] is subprocess.DEVNULL and how["timeout"] == 15.0


def test_what_the_keychain_holds_never_reaches_a_log(
    tmp_path: Path,
    held: Keychain,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = KeychainTokenStore(_config(tmp_path))
    held.held[(EARLIER_SERVICE, store._record_key)] = store._record("the-access", "the-refresh")

    def refuses(_service: str, _account: str, value: str) -> None:
        raise keyring.errors.PasswordSetError(f"could not store {value}")

    monkeypatch.setattr(keyring, "set_password", refuses)

    assert asyncio.run(store.get_access_token()) == "the-access"
    assert "could not be moved" in caplog.text
    assert "the-access" not in caplog.text and "the-refresh" not in caplog.text
    assert (
        json.loads(held.held[(EARLIER_SERVICE, store._record_key)])["access_token"] == "the-access"
    )


# ── The check on a Mac ───────────────────────────────────────────────────────

SCRIPTS = PACKAGE.parent / "scripts"


def _the_check() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_macos_keychain", SCRIPTS / "check_macos_keychain.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ci_runs_the_keychain_check_on_its_macs() -> None:
    """Nothing here can ask the real macOS keychain anything: the check
    that does runs on the Mac jobs, after the tests."""
    workflow = PACKAGE.parent.parent / ".github" / "workflows" / "local-executor-ci.yml"
    steps = workflow.read_text(encoding="utf-8")

    assert (
        "        if: runner.os == 'macOS'\n        run: python scripts/check_macos_keychain.py\n"
    ) in steps
    assert (SCRIPTS / "macos_keychain_probe.c").is_file()


@pytest.mark.parametrize(
    ("platform", "on_actions", "argv"),
    [("linux", "true", []), ("win32", "true", ["--on-this-mac"]), ("darwin", "", [])],
)
def test_the_check_runs_only_on_a_mac_and_only_where_it_is_meant_to(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    on_actions: str,
    argv: list[str],
) -> None:
    """It writes to the login keychain of whoever runs it: on a person's
    Mac it does nothing until it is told to."""
    check = _the_check()
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "argv", ["check_macos_keychain.py", *argv])
    monkeypatch.setenv("GITHUB_ACTIONS", on_actions)
    monkeypatch.setattr(check, "Check", lambda _folder: pytest.fail("the check ran"))

    assert check.main() == 2
    assert capsys.readouterr().out.startswith(
        ("This check is for macOS.", "Not on GitHub Actions.")
    )


def test_the_check_keeps_to_items_of_its_own() -> None:
    """Never a real install's: an address that is nobody's, an audit key
    under an account of its own, and no item named without an account,
    which macOS's tool would take for any account of that name."""
    check = _the_check()
    real = KeychainTokenStore(ShimConfig())._record_key
    made = check.Check(Path("nowhere"))

    assert check.AUDIT_ACCOUNT != AUDIT_KEY and check.ADDRESS.endswith(".invalid")
    assert made.names() == [(SERVICE, check.AUDIT_ACCOUNT), (EARLIER_SERVICE, check.AUDIT_ACCOUNT)]
    made.record = "oauth_v1_of_the_check"
    assert all(account and account not in (real, AUDIT_KEY) for _service, account in made.names())
    assert len(made.names()) == 4
