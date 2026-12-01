"""What the tray program does when Setup, the updater or Windows' list of
installed apps starts it (tray.hooks): each such start is answered before
the tray's own, the first start after an install is told from the later
ones, and removing the app takes with it what the app set up."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pytest

from autogpt_local_executor import auth, install, local_state
from autogpt_local_executor.auth import KeptSignIn, KeychainTokenStore
from autogpt_local_executor.config import ShimConfig, load_config
from autogpt_local_executor.tray import app, hooks, windows

PREVIEW = "https://preview.autogpt.example.test"


def _config(address: str | None = None, **more: Any) -> ShimConfig:
    return load_config(overrides={"platform_url": address, **more} if address else more)


def _kept(address: str | None = None) -> KeptSignIn:
    return KeychainTokenStore(_config(address)).kept()


@pytest.fixture
def own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The program's folders, of the test's own, and its log."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    logs = tmp_path / "logs"
    monkeypatch.setattr(install, "default_stdout_log", lambda: logs / "shim.out.log")
    # The program's log is set up once for a process: not for the tests'.
    monkeypatch.setattr(hooks, "_log_to_the_trays_file", lambda: None)
    return tmp_path / "own" / "tray"


# ── A start of Velopack's own ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--platform-url", "https://autogpt.example.test"],
        ["--quit"],
        ["--config", "--veloapp-install"],
        ["veloapp-install", "0.12.1"],
        # A moment's name with no version after it, or with something that
        # is none: not how Velopack starts the program.
        ["--veloapp-uninstall"],
        ["--veloapp-install"],
        ["--veloapp-uninstall", ""],
        ["--veloapp-uninstall", "now"],
        ["--veloapp-uninstall", "--quit"],
        ["--veloapp-uninstall", "--platform-url", "https://autogpt.example.test"],
        ["--veloapp-install", "1.2"],
        ["--veloapp-something-new"],
        # After the tray's own options.
        ["--platform-url", "https://autogpt.example.test", "--veloapp-uninstall", "0.12.1"],
    ],
)
def test_a_start_that_is_not_velopacks_is_not_answered_here(
    arguments: list[str], own: Path
) -> None:
    """It is the tray's own start, which refuses an option it doesn't
    know. Nothing is removed, and nothing noted."""
    removed: list[bool] = []

    assert hooks.answer(arguments, remove=lambda: removed.append(True)) is None
    assert removed == [] and not own.exists()


@pytest.mark.parametrize("version", ["0.12.1", "0.0.1-dev.42", "1.0.0-rc.1+build.5"])
@pytest.mark.parametrize(
    "moment",
    [hooks.AFTER_INSTALL, hooks.BEFORE_UPDATE, hooks.AFTER_UPDATE, hooks.BEFORE_REMOVAL],
)
def test_each_of_velopacks_starts_ends_with_0(moment: str, version: str, own: Path) -> None:
    """Setup tells a person that the install went wrong for any other
    code."""
    removed: list[bool] = []

    assert hooks.answer([moment, version], remove=lambda: removed.append(True)) == 0
    assert removed == ([True] if moment == hooks.BEFORE_REMOVAL else [])
    assert (own / hooks.FIRST_START).exists() is (moment == hooks.AFTER_INSTALL)


@pytest.mark.parametrize(
    "moment",
    [
        # One a later Velopack might add, which this version knows nothing of.
        "--veloapp-something-new",
        # Not as Velopack spells the four: what they do is not done.
        "--VeloApp-Uninstall",
        "--VELOAPP-INSTALL",
        "--veloapp-uninstall-",
        "--veloapp-uninstalled",
        "--veloapp-",
    ],
)
def test_any_other_name_of_that_kind_is_answered_with_nothing_done(
    moment: str, own: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A tray that came up in the middle of an update would be ended by
    the updater a moment later."""
    removed: list[bool] = []
    caplog.set_level(logging.INFO)

    assert hooks.answer([moment, "0.12.1"], remove=lambda: removed.append(True)) == 0

    assert removed == [] and not (own / hooks.FIRST_START).exists()
    assert f"{moment} is no moment this version knows: nothing is done" in caplog.text


def test_the_name_of_the_removal_alone_removes_nothing(
    own: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`autogpt-tray.exe --veloapp-uninstall`, typed at a terminal: the
    tray's own start, which knows no such option and ends there. (It used
    to take the start-at-login entry, the sign-ins and the app's state.)"""
    removed: list[bool] = []
    monkeypatch.setattr(hooks, "remove_from_this_account", lambda: removed.append(True))

    def never(*_given: Any, **_options: Any) -> Any:
        raise AssertionError("the tray's own start went on")

    for name in ("_shell", "Tray", "load_config"):
        monkeypatch.setattr(app, name, never)
    monkeypatch.setattr(local_state, "take_lock", never)

    for arguments in (["--veloapp-uninstall"], ["--veloapp-install"], ["--veloapp-uninstall", "x"]):
        with pytest.raises(SystemExit) as refused:
            app.main(arguments)
        assert refused.value.code == 2

    assert removed == [] and not own.exists()


def test_the_four_moments_are_the_ones_velopack_names() -> None:
    assert (hooks.AFTER_INSTALL, hooks.AFTER_UPDATE, hooks.BEFORE_UPDATE, hooks.BEFORE_REMOVAL) == (
        "--veloapp-install",
        "--veloapp-updated",
        "--veloapp-obsolete",
        "--veloapp-uninstall",
    )
    assert set(hooks.HOOK_SECONDS) == {
        hooks.AFTER_INSTALL,
        hooks.AFTER_UPDATE,
        hooks.BEFORE_UPDATE,
        hooks.BEFORE_REMOVAL,
    }
    # The sign-outs end well inside the time Velopack gives a removal.
    assert hooks.SIGN_OUT_SECONDS < hooks.HOOK_SECONDS[hooks.BEFORE_REMOVAL] / 2


def test_a_part_that_fails_still_ends_with_0(own: Path, caplog: pytest.LogCaptureFixture) -> None:
    def fails() -> None:
        raise OSError("the registry said no")

    assert hooks.answer([hooks.BEFORE_REMOVAL, "0.12.1"], remove=fails) == 0
    assert "Could not finish what --veloapp-uninstall asks" in caplog.text


def test_an_install_notes_that_the_next_start_is_the_first(own: Path) -> None:
    assert hooks.answer([hooks.AFTER_INSTALL, "0.12.1"]) == 0

    assert (own / hooks.FIRST_START).is_file()


@pytest.mark.parametrize("moment", [hooks.BEFORE_UPDATE, hooks.AFTER_UPDATE])
def test_an_update_notes_nothing(moment: str, own: Path) -> None:
    """A dialog at the start after each weekly update would be one a person
    learns to close without reading."""
    assert hooks.answer([moment, "0.12.2"]) == 0

    assert not (own / hooks.FIRST_START).exists()


@pytest.mark.parametrize(
    "moment",
    [hooks.AFTER_INSTALL, hooks.BEFORE_UPDATE, hooks.AFTER_UPDATE, hooks.BEFORE_REMOVAL],
)
def test_the_program_answers_before_anything_of_its_own_start(
    moment: str, own: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No lock, no tray, no window, no daemon: the same `main` a person's
    start runs, which here must not get as far as any of them."""

    def never(*_given: Any, **_options: Any) -> Any:
        raise AssertionError("the tray's own start was reached")

    for name in ("_shell", "Tray", "load_config"):
        monkeypatch.setattr(app, name, never)
    monkeypatch.setattr(local_state, "take_lock", never)
    monkeypatch.setattr(subprocess, "Popen", never)
    monkeypatch.setattr(hooks, "remove_from_this_account", lambda: None)

    assert app.main([moment, "0.12.1"]) == 0


def test_the_builds_entry_answers_before_it_loads_the_tray() -> None:
    entry = Path(__file__).parent.parent / "packaging" / "standalone" / "tray_entry.py"
    text = entry.read_text(encoding="utf-8")

    assert text.index("hooks.answer(sys.argv[1:])") < text.index("tray.app import main")


# ── The first start ──────────────────────────────────────────────────────────


def test_the_first_start_is_the_one_after_an_install_and_only_that_one(own: Path) -> None:
    environ: dict[str, str] = {}
    assert hooks.take_first_start(own, environ) is False

    hooks.note_first_start(own)

    assert hooks.take_first_start(own, environ) is True
    assert hooks.take_first_start(own, environ) is False
    assert not (own / hooks.FIRST_START).exists()


def test_setups_own_word_makes_a_first_start_too(own: Path) -> None:
    """Setup starts the app itself when a person opened it, and says so in
    the app's environment. What the app starts is not told the same."""
    environ = {"VELOPACK_FIRSTRUN": "true", "PATH": "x"}

    assert hooks.take_first_start(own, environ) is True
    assert environ == {"PATH": "x"}
    assert hooks.take_first_start(own, environ) is False


def test_a_silent_install_makes_the_next_start_the_first_without_setups_word(
    own: Path,
) -> None:
    """Setup run with --silent starts nothing, so no start ever has its
    word: the note the install left is what there is to go by."""
    assert hooks.answer([hooks.AFTER_INSTALL, "0.12.1"]) == 0

    assert hooks.take_first_start(own, {}) is True


def test_the_updaters_word_is_taken_out_of_the_environment() -> None:
    environ = {"VELOPACK_RESTART": "true", "PATH": "x"}

    assert hooks.take_restarted(environ) is True
    assert environ == {"PATH": "x"}
    assert hooks.take_restarted(environ) is False


# ── Which sign-ins the app was used with ─────────────────────────────────────


def test_each_start_writes_down_where_its_sign_in_is_kept_and_revoked(own: Path) -> None:
    """In the token store's own words, so that what removal goes by is
    what a sign-in is stored under."""
    hooks.remember(own, _config())
    hooks.remember(own, _config(PREVIEW))
    hooks.remember(own, _config())

    default, preview = hooks.remembered(own)
    assert [default, preview] == [_kept(), _kept(PREVIEW)]
    assert preview.service == auth.KEYCHAIN_SERVICE
    assert preview.entry == KeychainTokenStore(_config(PREVIEW))._record_key != default.entry
    assert preview.revoke_url == auth.CredentialScope.from_config(_config(PREVIEW)).revoke_url
    assert preview.revoke_url == f"{PREVIEW}/api/oauth/revoke"
    assert preview.client_id == _config(PREVIEW).oauth_client_id


def test_every_address_is_kept_however_many(own: Path) -> None:
    """One that was left out would be a sign-in that removal leaves in the
    keychain. (The list was once cut to its newest eight.)"""
    addresses = [f"https://p{number}.example.test" for number in range(40)]
    for address in addresses:
        hooks.remember(own, _config(address))

    assert hooks.remembered(own) == [_kept(address) for address in addresses]


def test_a_list_that_cant_be_written_is_said_in_the_log(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def full(_path: Path, _data: bytes) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local_state, "write_file", full)

    hooks.remember(own, _config(PREVIEW))

    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "could not be written down for the app's removal" in caplog.text
    assert "No space left on device" in caplog.text


@pytest.mark.parametrize(
    "held",
    [
        b"",
        b"{",
        b'{"a": 1}',
        b'[["--platform-url", "https://p.example.test"]]',
        b'[{"service": "s", "entry": "e", "revoke_url": 1, "client_id": "c"}, "no", null]',
    ],
)
def test_a_file_that_is_not_the_list_is_read_as_what_it_holds_of_one(
    own: Path, held: bytes
) -> None:
    own.mkdir(parents=True)
    whole = asdict(_kept(PREVIEW))
    (own / hooks.SIGN_INS).write_bytes(held)
    assert hooks.remembered(own) == []

    (own / hooks.SIGN_INS).write_bytes(json.dumps([{"entry": "alone"}, whole, 7]).encode())
    assert hooks.remembered(own) == [_kept(PREVIEW)]


# ── Removal ──────────────────────────────────────────────────────────────────


class _Keychain:
    """Stands in for the keychain: what it holds, and what was asked of it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.held: dict[tuple[str, str], str] = {}
        self.deleted: list[tuple[str, str]] = []
        monkeypatch.setattr(auth.keyring, "get_password", self._get)
        monkeypatch.setattr(auth.keyring, "delete_password", self._delete)

    def sign_in(self, config: ShimConfig, access: str = "access", refresh: str = "refresh") -> None:
        store = KeychainTokenStore(config)
        self.held[(auth.KEYCHAIN_SERVICE, store._record_key)] = store._record(access, refresh)

    def _get(self, service: str, name: str) -> str | None:
        return self.held.get((service, name))

    def _delete(self, service: str, name: str) -> None:
        self.deleted.append((service, name))
        self.held.pop((service, name), None)


class _AutoGPT:
    """Stands in for the addresses AutoGPT is asked at: what was posted
    where, and how each answers."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.posted: list[tuple[str, dict[str, str]]] = []
        self.status = 200
        self.fails: Exception | None = None
        self.holds = threading.Event()
        self.holds.set()
        autogpt = self

        class Client:
            def __init__(self, **options: Any) -> None:
                self.options = options

            def __enter__(self) -> Client:
                return self

            def __exit__(self, *_error: object) -> None:
                return None

            def post(self, url: str, *, json: dict[str, str]) -> httpx.Response:
                autogpt.posted.append((url, json))
                autogpt.holds.wait(30)
                if autogpt.fails is not None:
                    raise autogpt.fails
                return httpx.Response(autogpt.status, request=httpx.Request("POST", url))

        monkeypatch.setattr(auth.httpx, "Client", Client)


@pytest.fixture
def no_lock_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored sign-in's turn is taken in a folder of the test's own."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))


def test_ending_a_kept_sign_in_asks_autogpt_and_then_deletes_it(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    """As `autogpt-shim revoke` does it, with no configuration loaded:
    both tokens, to the address the sign-in was made with."""
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    keychain.sign_in(_config())

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=5) == "revoked"

    address = f"{PREVIEW}/api/oauth/revoke"
    assert autogpt.posted == [
        (address, auth._revocation("the-access-token", "access_token", "autogpt-local-executor")),
        (address, auth._revocation("the-refresh-token", "refresh_token", "autogpt-local-executor")),
    ]
    assert autogpt.posted[0][1]["client_secret"] == ""
    # That address's record, and no other's.
    assert keychain.deleted == [(auth.KEYCHAIN_SERVICE, _kept(PREVIEW).entry)]
    assert list(keychain.held) == [(auth.KEYCHAIN_SERVICE, _kept().entry)]


@pytest.mark.parametrize(
    ("how", "logged"),
    [
        ("refuses", "AutoGPT was not asked to end a sign-in: HTTPStatusError"),
        ("is not reached", "AutoGPT was not asked to end a sign-in: ConnectError"),
        ("gives no answer", "AutoGPT gave no answer in time"),
        ("has no time left", "No time left to ask AutoGPT to end a sign-in"),
    ],
)
def test_a_kept_sign_in_is_deleted_whether_or_not_autogpt_answered(
    how: str,
    logged: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_lock_files: None,
) -> None:
    """Left in the keychain, it would outlive the app: nothing on the
    computer would show it, and nothing would ever delete it."""
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    seconds = 5.0
    if how == "refuses":
        autogpt.status = 503
    elif how == "is not reached":
        autogpt.fails = httpx.ConnectError("no route to the-access-token")
    elif how == "gives no answer":
        autogpt.holds.clear()
        seconds = 0.05
    else:
        seconds = 0.0

    try:
        assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=seconds) == "deleted"
    finally:
        autogpt.holds.set()

    assert keychain.deleted == [(auth.KEYCHAIN_SERVICE, _kept(PREVIEW).entry)]
    assert keychain.held == {}
    assert logged in caplog.text
    assert bool(autogpt.posted) is (how != "has no time left")
    # Nothing of the sign-in itself is written to the log.
    assert "the-access-token" not in caplog.text and "the-refresh-token" not in caplog.text


def test_with_no_sign_in_kept_nothing_is_sent_and_nothing_deleted(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=5) == "none"
    assert autogpt.posted == [] and keychain.deleted == []


@pytest.mark.parametrize("what", ["another address", "another client", "no sign-in at all"])
def test_tokens_go_only_to_the_address_the_stored_sign_in_names(
    what: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_lock_files: None,
) -> None:
    """The entry binds a sign-in to the deployment it was made with. A
    note of where to revoke that says otherwise is not followed: the entry
    is deleted, and nothing is sent anywhere."""
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    written = asdict(_kept(PREVIEW))
    if what == "another address":
        written["revoke_url"] = "https://elsewhere.example.test/api/oauth/revoke"
    elif what == "another client":
        written["client_id"] = "another-app"
    else:
        keychain.held[(written["service"], written["entry"])] = "not a record"

    assert auth.end_kept_sign_in(KeptSignIn(**written), seconds=5) == "deleted"

    assert autogpt.posted == []
    assert keychain.deleted == [(auth.KEYCHAIN_SERVICE, _kept(PREVIEW).entry)]
    assert "the-access-token" not in caplog.text


def test_a_keychain_that_cant_be_read_is_still_asked_to_delete(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, no_lock_files: None
) -> None:
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)

    def locked(_service: str, _name: str) -> str:
        raise RuntimeError("the keychain is locked")

    monkeypatch.setattr(auth.keyring, "get_password", locked)

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=5) == "deleted"
    assert autogpt.posted == []
    assert keychain.deleted == [(auth.KEYCHAIN_SERVICE, _kept(PREVIEW).entry)]
    assert "A kept sign-in could not be read: RuntimeError" in caplog.text


def test_the_sign_out_and_the_removal_send_autogpt_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    """`autogpt-shim revoke` and the app's removal: one description of
    what a revocation is, which neither can come to differ from."""
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW), "a", "r")
    by_the_command: list[tuple[str, dict[str, str]]] = []

    class AsyncClient:
        async def __aenter__(self) -> AsyncClient:
            return self

        async def __aexit__(self, *_error: object) -> None:
            return None

        async def post(self, url: str, *, json: dict[str, str]) -> httpx.Response:
            by_the_command.append((url, json))
            return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(auth.httpx, "AsyncClient", AsyncClient)
    monkeypatch.setattr(auth.keyring, "set_password", lambda *_given: None)
    import asyncio

    config = _config(PREVIEW)
    assert asyncio.run(auth.OAuthFlow(config, KeychainTokenStore(config)).revoke_tokens()) is True
    keychain.sign_in(_config(PREVIEW), "a", "r")

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=5) == "revoked"

    assert autogpt.posted == by_the_command and len(by_the_command) == 2


def test_removal_ends_the_sign_in_though_its_config_file_is_gone(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app was started with a config file that named the address, and
    the file was deleted before the app was removed: nothing is loaded at
    removal, so nothing is missed. (The sign-in used to be left in the
    keychain, and AutoGPT never asked.)"""
    file = tmp_path / "preview.toml"
    file.write_text(f'platform_url = "{PREVIEW}"\n', encoding="utf-8")
    config = load_config(config_path=file)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(config, "the-access-token", "the-refresh-token")
    hooks.remember(own, config)
    file.unlink()

    def never(*_given: Any, **_options: Any) -> Any:
        raise AssertionError("a configuration was loaded")

    monkeypatch.setattr("autogpt_local_executor.config.load_config", never)
    monkeypatch.setattr(hooks, "_stop_starting_at_login", lambda: None)

    hooks.remove_from_this_account()

    assert [url for url, _body in autogpt.posted] == [f"{PREVIEW}/api/oauth/revoke"] * 2
    assert keychain.held == {} and len(keychain.deleted) == 1


def test_removal_ends_the_sign_in_of_each_address_the_app_was_started_for() -> None:
    ended: list[tuple[KeptSignIn, float]] = []

    def end(kept: KeptSignIn, *, seconds: float) -> str:
        ended.append((kept, seconds))
        return "revoked"

    hooks.sign_out([_kept(), _kept(PREVIEW), _kept()], end=end)

    assert [kept for kept, _seconds in ended] == [_kept(), _kept(PREVIEW)]
    assert all(0 < seconds <= hooks.SIGN_OUT_SECONDS for _kept_one, seconds in ended)


def test_the_sign_outs_share_the_time_velopack_allows() -> None:
    """Velopack ends a removal's hook after a minute, and what comes after
    the sign-outs would not be done. One that finds no time left is still
    deleted from this computer, which is the callee's to do."""
    now = [0.0]
    given: list[float] = []

    def slow(_kept: KeptSignIn, *, seconds: float) -> str:
        given.append(seconds)
        now[0] += 20.0
        return "deleted"

    hooks.sign_out(
        [_kept(), _kept(PREVIEW), _kept("https://third.example.test")],
        seconds=25.0,
        end=slow,
        clock=lambda: now[0],
    )

    assert given == [25.0, 5.0, 0.0]


def test_a_sign_in_that_cant_be_deleted_doesnt_keep_the_next_from_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ended: list[KeptSignIn] = []

    def end(kept: KeptSignIn, *, seconds: float) -> str:
        if kept == _kept():
            raise RuntimeError("the keychain is locked, with the-access-token")
        ended.append(kept)
        return "deleted"

    hooks.sign_out([_kept(), _kept(PREVIEW)], end=end)

    assert ended == [_kept(PREVIEW)]
    assert "could not be deleted from this computer: RuntimeError" in caplog.text
    assert "the-access-token" not in caplog.text


def test_removal_takes_what_the_app_set_up_and_leaves_what_a_person_keeps(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "own"
    hooks.remember(own, _config(PREVIEW))
    state = folder / "state" / "0123456789abcdef"
    local_state.pause(state)
    local_state.write_file(state / "tray.json", b'{"computer_use": true}')
    kept = [folder / "audit.log", folder / "cua-driver" / "config.json", folder / "config.toml"]
    for file in kept:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("a person's", encoding="utf-8")
    done: list[Any] = []
    monkeypatch.setattr(hooks, "_stop_starting_at_login", lambda: done.append("login"))
    monkeypatch.setattr(hooks, "sign_out", lambda signed_in: done.append(signed_in))

    hooks.remove_from_this_account()

    # Each address the app was started for, and no other.
    assert done == ["login", [_kept(PREVIEW)]]
    assert not own.exists() and not (folder / "state").exists()
    assert [file.read_text(encoding="utf-8") for file in kept] == ["a person's"] * 3


def test_one_part_of_the_removal_failing_doesnt_stop_the_others(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks.remember(own, _config(PREVIEW))
    signed_out: list[Any] = []

    def no_registry() -> None:
        raise OSError("the registry said no")

    monkeypatch.setattr(hooks, "_stop_starting_at_login", no_registry)
    monkeypatch.setattr(hooks, "sign_out", signed_out.append)

    hooks.remove_from_this_account()

    assert signed_out == [[_kept(PREVIEW)]]
    assert not own.exists()
    assert "A part of the removal could not be done" in caplog.text


# ── The entry that starts the app at login ───────────────────────────────────

_PROGRAM = r"C:\Users\Ada\AppData\Local\AutoGPTLocalPC\current\autogpt-tray.exe"


@pytest.mark.parametrize(
    ("entry", "its_own"),
    [
        (_PROGRAM, True),
        (f'"{_PROGRAM}"', True),
        (f'"{_PROGRAM}" --platform-url https://preview.autogpt.example.test', True),
        (f"{_PROGRAM} --config C:\\c.toml", True),
        (f'  "{_PROGRAM.upper()}" --platform-url x', True),
        # Another copy of the tray program, unpacked from the download.
        (r'"C:\Tools\autogpt-shim\autogpt-tray.exe"', False),
        (r"C:\Tools\autogpt-shim\autogpt-tray.exe --platform-url x", False),
        # A program that only names this one among its options.
        (f'"C:\\other.exe" "{_PROGRAM}"', False),
        ("", False),
        ('""', False),
    ],
)
def test_an_entry_is_this_apps_when_it_starts_this_apps_program(
    entry: str, its_own: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever options follow it: at a removal the options the entry was
    written with are not known."""
    import ntpath

    monkeypatch.setattr(windows.os.path, "normcase", ntpath.normcase)

    assert windows.starts(entry, _PROGRAM) is its_own


@pytest.mark.skipif(sys.platform == "win32", reason="the registry is Windows'")
def test_off_windows_there_is_no_entry_to_take_away() -> None:
    assert windows.forget_login_entry(_PROGRAM) is False


def test_the_note_and_the_list_are_written_for_their_owner_alone(own: Path) -> None:
    hooks.note_first_start(own)
    hooks.remember(own, _config(PREVIEW))

    assert json.loads((own / hooks.SIGN_INS).read_bytes()) == [asdict(_kept(PREVIEW))]
    # Where it is kept and where it is ended, and nothing of the sign-in.
    assert set(asdict(_kept(PREVIEW))) == {"service", "entry", "revoke_url", "client_id"}
    if sys.platform != "win32":
        for name in (hooks.FIRST_START, hooks.SIGN_INS):
            assert (own / name).stat().st_mode & 0o077 == 0


def test_a_start_of_velopacks_is_written_to_the_trays_log(
    own: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    hooks.answer([hooks.AFTER_UPDATE, "0.12.2", "more"])

    assert "Started for --veloapp-updated 0.12.2" in caplog.text
