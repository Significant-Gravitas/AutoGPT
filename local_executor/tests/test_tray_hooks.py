"""What the tray program does when Setup, the updater or Windows' list of
installed apps starts it (tray.hooks): each such start is answered before
the tray's own, the first start after an install is told from the later
ones, and removing the app takes with it what the app set up."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from autogpt_local_executor import auth, install, local_state
from autogpt_local_executor.audit import _file_lock
from autogpt_local_executor.auth import Ended, KeptSignIn, KeychainTokenStore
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


@pytest.mark.parametrize(
    "why",
    [
        PermissionError(13, "The process cannot access the file"),
        OSError(28, "No space left on device"),
        RuntimeError("the log's folder is not where it should be"),
    ],
)
def test_a_log_that_cant_be_had_keeps_nothing_from_being_done(
    own: Path, monkeypatch: pytest.MonkeyPatch, why: Exception
) -> None:
    """The log is set up by itself. Where it can't be, a removal that ended
    with 0 having done nothing left the entry that starts the app at
    login, the sign-ins and the state on the computer, after the app."""

    def no_log() -> None:
        raise why

    monkeypatch.setattr(hooks, "_log_to_the_trays_file", no_log)
    removed: list[bool] = []

    assert hooks.answer([hooks.BEFORE_REMOVAL, "0.12.1"], remove=lambda: removed.append(True)) == 0
    assert removed == [True]
    # And an install still leaves its note that the next start is the first.
    assert hooks.answer([hooks.AFTER_INSTALL, "0.12.1"]) == 0
    assert (own / hooks.FIRST_START).is_file()


def test_a_folder_for_the_log_that_cant_be_made_doesnt_stop_a_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the program's own way of setting its log up, and a file where
    the folder of the logs would be."""
    in_the_way = tmp_path / "in-the-way"
    in_the_way.write_text("a file", encoding="utf-8")
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    monkeypatch.setattr(install, "default_stdout_log", lambda: in_the_way / "logs" / "out.log")
    with pytest.raises(OSError):
        hooks._log_to_the_trays_file()
    removed: list[bool] = []
    monkeypatch.setattr(hooks, "remove_from_this_account", lambda: removed.append(True))

    assert app.main([hooks.BEFORE_REMOVAL, "0.12.1"]) == 0

    assert removed == [True]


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


def test_each_start_writes_down_which_state_folder_is_its_address(own: Path) -> None:
    """Removal takes those folders away, and no other: `state` holds one
    for every address of the account, whichever program made it."""
    another = "https://another.autogpt.example.test"
    hooks.remember(own, _config())
    hooks.remember(own, _config(PREVIEW))
    hooks.remember(own, _config())

    assert hooks.state_folders(own) == [
        local_state.folder(_config()).name,
        local_state.folder(_config(PREVIEW)).name,
    ]
    assert local_state.folder(_config(another)).name not in hooks.state_folders(own)
    written = json.loads((own / hooks.SIGN_INS).read_bytes())
    assert written == [
        {**asdict(_kept()), "state": local_state.folder(_config()).name},
        {**asdict(_kept(PREVIEW)), "state": local_state.folder(_config(PREVIEW)).name},
    ]
    # The folder's name alone, as local_state makes one.
    assert all(re.fullmatch(r"[0-9a-f]{16}", name) for name in hooks.state_folders(own))


def test_a_list_from_before_the_state_folder_was_written_down_is_added_to(own: Path) -> None:
    """Its sign-in is ended at a removal as before, once. The folder is
    known from the next start for that address on."""
    own.mkdir(parents=True)
    (own / hooks.SIGN_INS).write_bytes(json.dumps([asdict(_kept(PREVIEW))]).encode())
    assert hooks.remembered(own) == [_kept(PREVIEW)] and hooks.state_folders(own) == []

    hooks.remember(own, _config(PREVIEW))

    assert hooks.remembered(own) == [_kept(PREVIEW)]
    assert hooks.state_folders(own) == [local_state.folder(_config(PREVIEW)).name]


@pytest.mark.parametrize(
    "named",
    [
        "..",
        ".",
        "",
        "../../logs",
        "..\\..\\logs",
        "0123456789abcdef/..",
        "0123456789abcdef/../../logs",
        "/",
        "C:\\Users",
        "0123456789ABCDEF",
        "0123456789abcde",
        "0123456789abcdef0",
        "0123456789abcdeg",
        " 0123456789abcdef",
        "0123456789abcdef\n",
        7,
        None,
        ["0123456789abcdef"],
    ],
)
def test_a_state_folder_is_taken_by_its_own_kind_of_name_and_never_as_a_path(
    own: Path, tmp_path: Path, named: Any
) -> None:
    """Removal deletes the folder the list names: a name that is not a
    state folder's is not followed, wherever it would lead."""
    folder = tmp_path / "own"
    kept = [folder / "logs" / "audit.log", folder / "state" / "0123456789abcdef" / "paused"]
    for file in kept:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("another program's", encoding="utf-8")
    own.mkdir(parents=True, exist_ok=True)
    (own / hooks.SIGN_INS).write_bytes(
        json.dumps([{**asdict(_kept(PREVIEW)), "state": named}]).encode()
    )

    assert hooks.state_folders(own) == []
    # The sign-in it is written beside is ended all the same.
    assert hooks.remembered(own) == [_kept(PREVIEW)]

    hooks._forget_state(folder, hooks.state_folders(own))

    assert not own.exists()
    assert [file.read_text(encoding="utf-8") for file in kept] == ["another program's"] * 2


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


def _reads_refused(monkeypatch: pytest.MonkeyPatch, own: Path, times: int) -> list[int]:
    """Have the list's file refuse the next `times` reads, as Windows
    refuses a file that another program has open: how many reads are left
    to refuse, in a list of one."""
    left, read = [times], Path.read_bytes

    def refused(path: Path) -> bytes:
        if path == own / hooks.SIGN_INS and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "The process cannot access the file", str(path))
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", refused)
    monkeypatch.setattr(hooks.time, "sleep", lambda _seconds: None)
    return left


def test_a_list_that_cant_be_read_is_not_written_over(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A list that could not be read was taken for an empty one, and came
    back with the address of this start alone: removal then left every
    earlier sign-in in the keychain, and its state folder on the disk. It
    is left as it is, which the log says, and this start's address is
    written down in a file of its own beside it: an app removed before
    its next start goes by both."""
    hooks.remember(own, _config(PREVIEW))
    before = (own / hooks.SIGN_INS).read_bytes()
    left = _reads_refused(monkeypatch, own, 1_000)

    hooks.remember(own, _config("https://second.example.test"))
    # And the same file for the same start, however often.
    hooks.remember(own, _config("https://second.example.test"))

    assert "could not be read, so it is left as it is" in caplog.text
    assert "The process cannot access the file" in caplog.text
    left[0] = 0
    assert (own / hooks.SIGN_INS).read_bytes() == before
    assert not (own / (hooks.SIGN_INS + hooks.UNREADABLE)).exists()
    [also] = own.glob(hooks.ALSO)
    assert json.loads(also.read_bytes()) == [
        {
            **asdict(_kept("https://second.example.test")),
            hooks.STATE: local_state.folder(_config("https://second.example.test")).name,
        }
    ]
    # Removal, with no start in between, ends both and takes both states away.
    assert hooks.remembered(own) == [_kept(PREVIEW), _kept("https://second.example.test")]
    assert len(hooks.state_folders(own)) == 2

    # A later start that can read the list adds to it as ever, once.
    hooks.remember(own, _config("https://second.example.test"))
    hooks.remember(own, _config("https://third.example.test"))
    assert hooks.remembered(own) == [
        _kept(PREVIEW),
        _kept("https://second.example.test"),
        _kept("https://third.example.test"),
    ]


def test_a_file_beside_the_list_that_cant_be_read_keeps_removal_from_all_of_it(
    own: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """What it holds is a sign-in too: removal that went by the rest
    would delete the folder it is in."""
    hooks.remember(own, _config(PREVIEW))
    (own / hooks.ALSO.replace("*", "0123456789abcdef")).write_bytes(b"{")

    with pytest.raises(OSError, match="sign-ins.0123456789abcdef.json"):
        hooks._held(own)

    assert hooks.remembered(own) == []
    assert "could not be read" in caplog.text


def test_a_list_that_cant_be_set_aside_is_not_written_over_either(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Where the move failed, the new list was written all the same, over
    the file that was to be kept."""
    own.mkdir(parents=True)
    (own / hooks.SIGN_INS).write_bytes(b"{")
    replace = os.replace

    def refused(source: Any, target: Any) -> None:
        if str(target).endswith(hooks.UNREADABLE):
            raise PermissionError(13, "Access is denied", str(target))
        replace(source, target)

    monkeypatch.setattr(hooks.os, "replace", refused)

    hooks.remember(own, _config(PREVIEW))

    assert (own / hooks.SIGN_INS).read_bytes() == b"{"
    assert "could not be set aside" in caplog.text and "Access is denied" in caplog.text
    [also] = own.glob(hooks.ALSO)
    assert json.loads(also.read_bytes())[0]["entry"] == _kept(PREVIEW).entry


def test_a_read_that_is_refused_for_a_moment_is_made_again(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks.remember(own, _config(PREVIEW))
    left = _reads_refused(monkeypatch, own, hooks.READ_TRIES - 1)

    hooks.remember(own, _config("https://second.example.test"))

    assert left == [0] and caplog.text == ""
    assert hooks.remembered(own) == [_kept(PREVIEW), _kept("https://second.example.test")]
    # Removal reads it the same way.
    left[0] = hooks.READ_TRIES - 1
    assert len(hooks.remembered(own)) == 2 and len(hooks.state_folders(own)) == 2


def test_removal_says_when_the_list_cant_be_read(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks.remember(own, _config(PREVIEW))
    _reads_refused(monkeypatch, own, 1_000)

    assert hooks.remembered(own) == []

    assert "The list of this computer's sign-ins could not be read" in caplog.text


@pytest.mark.parametrize("held", [b"", b"{", b'{"a": 1}', b"\xff\xfe"])
def test_a_file_that_holds_no_list_is_set_aside_and_a_new_list_begun(
    own: Path, held: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    """Nothing in it is an entry that removal could use, and left in
    place no start could ever be written down again."""
    own.mkdir(parents=True)
    (own / hooks.SIGN_INS).write_bytes(held)

    hooks.remember(own, _config(PREVIEW))

    assert hooks.remembered(own) == [_kept(PREVIEW)]
    assert (own / (hooks.SIGN_INS + hooks.UNREADABLE)).read_bytes() == held
    assert "is not one that can be read" in caplog.text


def test_a_state_folder_that_cant_be_removed_is_said_and_the_others_still_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Removal deleted what it could and said nothing of the rest: an app
    installed again then started paused, or with computer use on, with
    nothing to show why. A folder that is already gone is what was wanted."""
    folder = tmp_path / "own"
    held, goes, gone = "0" * 16, "1" * 16, "2" * 16
    for name in (held, goes):
        (folder / "state" / name).mkdir(parents=True)
        (folder / "state" / name / "paused").touch()
    (folder / "tray").mkdir()
    remove = shutil.rmtree

    def denied(path: Path, **more: Any) -> None:
        if Path(path).name == held:
            raise PermissionError(13, "Access is denied", str(path))
        remove(path, **more)

    monkeypatch.setattr(hooks.shutil, "rmtree", denied)

    hooks._forget_state(folder, [held, goes, gone])

    assert not (folder / "tray").exists() and not (folder / "state" / goes).exists()
    assert (folder / "state" / held / "paused").exists()
    [said] = [record.getMessage() for record in caplog.records]
    assert str(folder / "state" / held) in said and "Access is denied" in said


# ── Removal ──────────────────────────────────────────────────────────────────


class _Keychain:
    """Stands in for the keychain: what it holds, and what was asked of it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.held: dict[tuple[str, str], str] = {}
        self.deleted: list[tuple[str, str]] = []
        # Called as an entry is about to be deleted.
        self.at_delete: Callable[[], object] = lambda: None
        monkeypatch.setattr(auth.keyring, "get_password", self._get)
        monkeypatch.setattr(auth.keyring, "delete_password", self._delete)

    def sign_in(self, config: ShimConfig, access: str = "access", refresh: str = "refresh") -> None:
        store = KeychainTokenStore(config)
        self.held[(auth.KEYCHAIN_SERVICE, store._record_key)] = store._record(access, refresh)

    def _get(self, service: str, name: str) -> str | None:
        return self.held.get((service, name))

    def _delete(self, service: str, name: str) -> None:
        if (service, name) not in self.held:
            # As a keychain answers for an entry it does not hold. A
            # sign-in is looked for, and deleted, under the name people
            # read and under the one an earlier version kept it under.
            raise auth.keyring.errors.PasswordDeleteError(name)
        self.at_delete()
        # Gone before it is said to be: a test that waits for the word and
        # then stores something there would have it taken away again.
        self.held.pop((service, name), None)
        self.deleted.append((service, name))


class _AutoGPT:
    """Stands in for the addresses AutoGPT is asked at: what was posted
    where, and how each answers."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.posted: list[tuple[str, dict[str, str]]] = []
        self.status = 200
        # How a request about one kind of token is answered, where not
        # with `status`: the two are sent at the same time, in no order.
        self.answers: dict[str, int] = {}
        self.fails: Exception | None = None
        self.holds = threading.Event()
        self.holds.set()
        # Set once a request has arrived.
        self.asked = threading.Event()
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
                autogpt.asked.set()
                autogpt.holds.wait(30)
                if autogpt.fails is not None:
                    raise autogpt.fails
                status = autogpt.answers.get(json["token_type_hint"], autogpt.status)
                return httpx.Response(status, request=httpx.Request("POST", url))

        monkeypatch.setattr(auth.httpx, "Client", Client)


def _sent(autogpt: _AutoGPT) -> list[tuple[str, str]]:
    """Where each token was sent, a sign-in's two in the order access
    token, refresh token: they are sent at the same time."""
    sent = [(url, body["token"]) for url, body in autogpt.posted]
    pairs = [sorted(sent[at : at + 2]) for at in range(0, len(sent), 2)]
    return [one for pair in pairs for one in pair]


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

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=30) == Ended("revoked", in_turn=True)

    address = f"{PREVIEW}/api/oauth/revoke"
    assert sorted(autogpt.posted, key=lambda sent: sent[1]["token_type_hint"]) == [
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
    seconds = 30.0
    if how == "refuses":
        autogpt.status = 503
    elif how == "is not reached":
        autogpt.fails = httpx.ConnectError("no route to the-access-token")
    elif how == "gives no answer":
        autogpt.holds.clear()
        _the_wait_is_given_up_once(autogpt.asked, monkeypatch)

    try:
        assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=seconds) == Ended(
            "deleted", in_turn=True
        )
    finally:
        autogpt.holds.set()

    assert keychain.deleted == [(auth.KEYCHAIN_SERVICE, _kept(PREVIEW).entry)]
    assert keychain.held == {}
    assert logged in caplog.text
    assert autogpt.posted
    # Nothing of the sign-in itself is written to the log.
    assert "the-access-token" not in caplog.text and "the-refresh-token" not in caplog.text


def test_autogpt_is_asked_before_an_entry_goes_however_little_time_is_left(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    """With none of removal's time left, the entry was deleted with
    AutoGPT never asked: the sign-in went on being accepted, and nothing
    was left on this computer to end it with. A sign-in is given a few
    seconds of its own, in its turn and without it, in the first pass and
    in the look that follows. And the requests come before the delete."""
    # More of its own than the few it has: never used up here, where the
    # address answers at once, and not run out by a runner that stalls.
    monkeypatch.setattr(auth, "_ASK_SECONDS_AT_LEAST", 30.0)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    kept = _kept(PREVIEW)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    was = dict(keychain.held)
    asked_by_the_delete: list[int] = []
    keychain.at_delete = lambda: asked_by_the_delete.append(len(autogpt.posted))

    # Without the turn: asked at once all the same, and nothing deleted.
    with _file_lock(_lock_file(kept)):
        assert auth.end_kept_sign_in(kept, seconds=0.0) == Ended("revoked", in_turn=False)
    assert len(autogpt.posted) == 2 and keychain.held == was and asked_by_the_delete == []

    assert auth.end_kept_sign_in(kept, seconds=0.0) == Ended("revoked", in_turn=True)
    assert len(autogpt.posted) == 4 and keychain.held == {}
    # And the look that follows a pass without the turn, the same.
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    assert auth.end_what_was_stored_since(kept, seconds=0.0) == "revoked"
    assert len(autogpt.posted) == 6 and keychain.held == {}
    assert asked_by_the_delete == [4, 6], "an entry went before both of its tokens were sent"


def test_a_keychain_that_is_slow_to_read_takes_none_of_the_time_to_ask(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    """The least time to ask was counted from before the keychain was
    read: a read that took longer left none, and the entry was deleted
    with AutoGPT never asked."""
    # Long, and never used up: the two requests are made at once, and a
    # runner that stalls for a few seconds has them made all the same.
    monkeypatch.setattr(auth, "_ASK_SECONDS_AT_LEAST", 30.0)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    kept = _kept(PREVIEW)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    now = [1000.0]

    def slow(service: str, name: str) -> str | None:
        now[0] += 60.0
        return keychain._get(service, name)

    monkeypatch.setattr(auth.keyring, "get_password", slow)
    # The clock the deadline goes by, moved on by the read alone. (Waits
    # on threads and events are real, and short.)
    monkeypatch.setattr(auth, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep))

    assert auth.end_kept_sign_in(kept, seconds=0.0) == Ended("revoked", in_turn=True)
    assert len(autogpt.posted) == 2 and keychain.held == {}


@pytest.mark.parametrize("fails", ["access_token", "refresh_token"])
def test_each_token_is_sent_whatever_becomes_of_the_others_request(
    fails: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_lock_files: None,
) -> None:
    """This computer's copy is deleted next, so a refresh token that was
    not sent, because the access token's request had failed, could never
    be sent again. Ended at AutoGPT is said only where it took both."""
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    autogpt.answers = {fails: 503}

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=30) == Ended("deleted", in_turn=True)

    address = f"{PREVIEW}/api/oauth/revoke"
    assert _sent(autogpt) == [(address, "the-access-token"), (address, "the-refresh-token")]
    assert keychain.held == {}
    assert caplog.text.count("AutoGPT was not asked to end a sign-in: HTTPStatusError") == 1


def test_a_request_that_gets_no_answer_doesnt_keep_the_other_from_being_sent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, no_lock_files: None
) -> None:
    """Sent one after the other, an access token's request that was still
    waiting for its answer when the time ran out meant the refresh token
    was never sent: and that is the one whose end ends the sign-in."""
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    waits, asked, the_other_sent = threading.Event(), threading.Event(), threading.Event()
    post = auth.httpx.Client.post

    def held_up(client: Any, url: str, *, json: dict[str, str]) -> httpx.Response:
        if json["token_type_hint"] == "access_token":
            asked.set()
            waits.wait(30)
        answer = post(client, url, json=json)
        if json["token_type_hint"] == "refresh_token":
            the_other_sent.set()
        return answer

    monkeypatch.setattr(auth.httpx.Client, "post", held_up)
    sent_by_then: list[str] = []
    _the_wait_is_given_up_once(
        asked,
        monkeypatch,
        # Once the refresh token's request has been made, for which there
        # is time enough where the two are under way together, and which
        # never comes where the second waits for the first.
        then=lambda: sent_by_then.extend(body["token"] for _url, body in autogpt.posted),
        before_it_is_given_up=the_other_sent,
    )

    try:
        assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=30) == Ended("deleted", in_turn=True)
    finally:
        waits.set()

    # By the time the wait for the access token's answer was given up,
    # and not begun only then: that wait is for all the time there is.
    assert sent_by_then == ["the-refresh-token"]
    assert "AutoGPT gave no answer in time" in caplog.text


def _the_wait_is_given_up_once(
    asked: threading.Event,
    monkeypatch: pytest.MonkeyPatch,
    then: Callable[[], object] = lambda: None,
    before_it_is_given_up: threading.Event | None = None,
    the_first: int | None = None,
) -> None:
    """Have removal's wait for AutoGPT's answers end a moment after
    `asked` is set, however much time removal was given: the request that
    is held up has then begun. With the whole of removal cut to a
    twentieth of a second, a thread that was slow to start never asked,
    and the test failed before what it is about. `then` is called as the
    first of those waits is given up.

    Every wait, or `the_first` so many of them (a sign-in has two, one for
    each token): the waits after those have the time removal gave them."""
    given_up: list[bool] = []
    waits = [0]

    class Thread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            cut = self.name == "ends-a-sign-in" and (the_first is None or waits[0] < the_first)
            if self.name == "ends-a-sign-in":
                waits[0] += 1
            if cut:
                asked.wait(30)
                if before_it_is_given_up is not None:
                    # For this too, where it comes at all.
                    before_it_is_given_up.wait(5)
                timeout = 0.2
            super().join(timeout)
            if cut and not given_up:
                given_up.append(True)
                then()

    monkeypatch.setattr(auth.threading, "Thread", Thread)


def test_with_no_sign_in_kept_nothing_is_sent_and_nothing_deleted(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=30) == Ended("none", in_turn=True)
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

    assert auth.end_kept_sign_in(KeptSignIn(**written), seconds=30) == Ended(
        "deleted", in_turn=True
    )

    assert autogpt.posted == []
    assert keychain.deleted == [(auth.KEYCHAIN_SERVICE, _kept(PREVIEW).entry)]
    assert "the-access-token" not in caplog.text


def test_a_keychain_that_cant_be_read_is_still_asked_to_delete(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, no_lock_files: None
) -> None:
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    keychain.sign_in(_config(PREVIEW))

    def locked(_service: str, _name: str) -> str:
        raise RuntimeError("the keychain is locked")

    monkeypatch.setattr(auth.keyring, "get_password", locked)

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=30) == Ended("deleted", in_turn=True)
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

    assert auth.end_kept_sign_in(_kept(PREVIEW), seconds=30) == Ended("revoked", in_turn=True)

    in_the_same_order = sorted(autogpt.posted, key=lambda sent: sent[1]["token_type_hint"])
    assert in_the_same_order == by_the_command and len(by_the_command) == 2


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


def _never_again(kept: KeptSignIn, *, seconds: float) -> str | None:
    raise AssertionError(f"a sign-in that was ended in its turn was waited for: {kept}")


def test_removal_ends_the_sign_in_of_each_address_the_app_was_started_for() -> None:
    ended: list[tuple[KeptSignIn, float]] = []

    def end(kept: KeptSignIn, *, seconds: float) -> Ended:
        ended.append((kept, seconds))
        return Ended("revoked", in_turn=True)

    # With no other program in the way, nothing is waited for afterwards.
    hooks.sign_out([_kept(), _kept(PREVIEW), _kept()], end=end, again=_never_again)

    assert [kept for kept, _seconds in ended] == [_kept(), _kept(PREVIEW)]
    assert all(0 < seconds <= hooks.SIGN_OUT_SECONDS for _kept_one, seconds in ended)


def test_the_sign_outs_share_the_time_velopack_allows() -> None:
    """Velopack ends a removal's hook after a minute, and what comes after
    the sign-outs would not be done. One that finds no time left is still
    deleted from this computer, which is the callee's to do."""
    now = [0.0]
    given: list[float] = []

    def slow(_kept: KeptSignIn, *, seconds: float) -> Ended:
        given.append(seconds)
        now[0] += 20.0
        return Ended("deleted", in_turn=True)

    hooks.sign_out(
        [_kept(), _kept(PREVIEW), _kept("https://third.example.test")],
        seconds=25.0,
        end=slow,
        again=_never_again,
        clock=lambda: now[0],
    )

    # Each an equal share of what is left when its turn comes.
    assert given == [pytest.approx(25.0 / 3), 2.5, 0.0]


def test_a_sign_in_that_cant_be_deleted_doesnt_keep_the_next_from_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ended: list[KeptSignIn] = []

    def end(kept: KeptSignIn, *, seconds: float) -> Ended:
        if kept == _kept():
            raise RuntimeError("the keychain is locked, with the-access-token")
        ended.append(kept)
        return Ended("deleted", in_turn=True)

    hooks.sign_out([_kept(), _kept(PREVIEW)], end=end, again=_never_again)

    assert ended == [_kept(PREVIEW)]
    assert "could not be deleted from this computer: RuntimeError" in caplog.text
    assert "the-access-token" not in caplog.text


# ── A sign-in that another program is in the middle of changing ──────────────


def _lock_file(kept: KeptSignIn) -> Path:
    """The stored sign-in's lock file, which every process takes for its
    turn, in its folder as the first process to take it makes that."""
    file = auth._lock_file(kept.entry)
    file.parent.mkdir(parents=True, exist_ok=True)
    return file


def _refreshed(config: ShimConfig) -> str:
    """The pair a refresh of `config`'s sign-in would store."""
    return KeychainTokenStore(config)._record("the-new-access-token", "the-new-refresh-token")


def test_another_programs_refresh_is_waited_for_before_the_entry_is_deleted(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Another program of the account (a copy of the command-line program
    that is not in the app's folder, so Velopack did not end it) is in the
    middle of a refresh: it has the stored sign-in's turn, has read the
    pair and has not written the new one yet. Removal does not wait for
    it to ask AutoGPT: that is done at once, for the pair it reads. The
    entry it leaves alone until it has the turn, since what that program
    stores a moment later would otherwise be deleted unread, or be left
    in the keychain with nobody having asked AutoGPT to end it. Then it
    ends what is there, and deletes it."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(auth, "_END_TURN_SECONDS", 0.05)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    config, kept = _config(PREVIEW), _kept(PREVIEW)
    keychain.sign_in(config, "the-access-token", "the-refresh-token")
    name = (kept.service, kept.entry)
    was = dict(keychain.held)
    removing = threading.Thread(target=lambda: hooks.sign_out([kept], seconds=60.0))

    # Held as another process holds it: through a handle of its own.
    with _file_lock(_lock_file(kept)):
        removing.start()
        give_up = time.monotonic() + 30
        # Said once the pass without the turn is over: what it did is done.
        while "AutoGPT ended this computer's sign-in" not in caplog.text:
            assert time.monotonic() < give_up, "removal waited for the other program"
            time.sleep(0.005)
        assert keychain.held == was and keychain.deleted == [], "written to outside its turn"
        # The other program's write, and then its turn's end.
        keychain.held[name] = _refreshed(config)
    removing.join(30)

    assert not removing.is_alive()
    assert keychain.held == {}, "the pair the other program stored was left in the keychain"
    assert keychain.deleted == [name]
    address = f"{PREVIEW}/api/oauth/revoke"
    assert _sent(autogpt) == [
        (address, "the-access-token"),
        (address, "the-refresh-token"),
        (address, "the-new-access-token"),
        (address, "the-new-refresh-token"),
    ]
    assert f"AutoGPT ended this computer's sign-in at {address}. Another program" in caplog.text
    assert f"Ended this computer's sign-in at {address}, once the program" in caplog.text
    assert "may be left" not in caplog.text
    assert "the-new-access-token" not in caplog.text


def test_a_pair_another_program_stores_while_autogpt_is_asked_is_not_deleted_unread(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same refresh, whose write lands sooner: while removal, which
    doesn't have the turn, is asking AutoGPT to end the pair it read,
    which can take most of its time. Removal then deleted the entry, the
    new pair with it: nobody asked AutoGPT to end that one, the look
    afterwards found nothing, and the log said nothing, while the other
    program went on using it."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(auth, "_END_TURN_SECONDS", 0.05)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    config, kept = _config(PREVIEW), _kept(PREVIEW)
    keychain.sign_in(config, "the-access-token", "the-refresh-token")
    name = (kept.service, kept.entry)
    removing = threading.Thread(target=lambda: hooks.sign_out([kept], seconds=60.0))
    autogpt.holds.clear()

    with _file_lock(_lock_file(kept)):
        removing.start()
        give_up = time.monotonic() + 30
        while len(autogpt.posted) < 2:
            assert time.monotonic() < give_up, "removal waited for the other program"
            time.sleep(0.005)
        # The other program's write, while AutoGPT has not answered yet,
        # and then AutoGPT's answer, still in that program's turn.
        assert keychain.deleted == []
        keychain.held[name] = _refreshed(config)
        autogpt.holds.set()
        # Said once the pass without the turn is over: what it did is done.
        while "AutoGPT ended this computer's sign-in" not in caplog.text:
            assert time.monotonic() < give_up, "AutoGPT's answers were not taken"
            time.sleep(0.005)
        assert keychain.held == {name: _refreshed(config)}, "the new pair was deleted unread"
        assert keychain.deleted == []
    removing.join(30)

    assert not removing.is_alive()
    assert keychain.held == {}, "the pair the other program stored was left in the keychain"
    assert keychain.deleted == [name]
    address = f"{PREVIEW}/api/oauth/revoke"
    assert _sent(autogpt) == [
        (address, "the-access-token"),
        (address, "the-refresh-token"),
        (address, "the-new-access-token"),
        (address, "the-new-refresh-token"),
    ]
    assert f"Ended this computer's sign-in at {address}, once the program" in caplog.text
    assert "may be left" not in caplog.text
    assert "the-new-access-token" not in caplog.text


@pytest.mark.parametrize("has_stored_its_own", [False, True])
def test_a_turn_another_program_keeps_for_all_of_removals_time_is_said_in_the_log(
    own: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    has_stored_its_own: bool,
) -> None:
    """A refresh that never ends, or a new pair its program can't store
    and keeps the turn for. AutoGPT is still asked at once to end what is
    kept, and the removal ends in its time. The entry stays, with what
    that program has stored or will: it is that program's sign-in too.
    The log says whose it is and what ends it, in words a person can act
    on."""
    monkeypatch.setattr(auth, "_END_TURN_SECONDS", 0.05)
    # Time enough for AutoGPT to be asked on a runner that stalls: what
    # removal waits out here is the turn, for the 0.4 s it is given.
    monkeypatch.setattr(auth, "_ASK_SECONDS_AT_LEAST", 30.0)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    config, kept = _config(PREVIEW), _kept(PREVIEW)
    keychain.sign_in(config, "the-access-token", "the-refresh-token")
    if has_stored_its_own:
        keychain.held[(kept.service, kept.entry)] = _refreshed(config)
    was = dict(keychain.held)

    with _file_lock(_lock_file(kept)):
        began = time.monotonic()
        hooks.sign_out([kept], seconds=0.4)
        took = time.monotonic() - began

    assert keychain.held == was and keychain.deleted == []
    assert len(autogpt.posted) == 2, "AutoGPT was asked at once, turn or no turn"
    assert 0.3 < took < 20, f"it waits for the turn for the time it has, and no longer ({took})"
    said = hooks.MAY_BE_LEFT % kept.revoke_url
    assert said in caplog.text
    for words in (
        f"A sign-in for {PREVIEW}/api/oauth/revoke may be left on this computer",
        "autogpt-shim, that runs from outside the app's folder",
        "stop that program, then run `autogpt-shim revoke`",
    ):
        assert words in said
    assert "the-access-token" not in caplog.text


@pytest.mark.parametrize(("status", "said"), [(200, "revoked"), (503, "kept")])
def test_without_its_turn_nothing_is_written_to_the_keychain(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None, status: int, said: str
) -> None:
    """The keychain can't compare and delete in one step. Deleted where
    it still held what was read, a pair that the program with the turn
    stored between that look and the delete went unread: nobody asked
    AutoGPT to end it, and the look that follows found nothing. The entry
    is read once, AutoGPT is asked, and that is all."""
    monkeypatch.setattr(auth, "_END_TURN_SECONDS", 0.05)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    autogpt.status = status
    kept = _kept(PREVIEW)
    keychain.sign_in(_config(PREVIEW), "the-access-token", "the-refresh-token")
    was = dict(keychain.held)
    reads: list[str] = []

    def read(service: str, name: str) -> str | None:
        reads.append(name)
        return keychain._get(service, name)

    monkeypatch.setattr(auth.keyring, "get_password", read)

    with _file_lock(_lock_file(kept)):
        assert auth.end_kept_sign_in(kept, seconds=30) == Ended(said, in_turn=False)

    assert len(reads) == 1 and len(autogpt.posted) == 2
    assert keychain.held == was and keychain.deleted == []

    # The look that follows, in the turn, deletes it whatever AutoGPT says.
    assert auth.end_what_was_stored_since(kept, seconds=30) == (
        "revoked" if status == 200 else "deleted"
    )
    assert keychain.held == {} and keychain.deleted == [(kept.service, kept.entry)]


def test_in_its_turn_the_entry_is_deleted_whatever_it_holds_by_then(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    """No look follows a pass that had the turn, so nothing is left for
    one: the entry goes, as it did, also where the turn kept nobody out
    (a folder whose lock file can't be used)."""
    keychain, _autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    config, kept = _config(PREVIEW), _kept(PREVIEW)
    keychain.sign_in(config, "the-access-token", "the-refresh-token")
    name = (kept.service, kept.entry)

    def asked(_kept: KeptSignIn, _stored: str, _give_up: float) -> bool:
        keychain.held[name] = _refreshed(config)
        return True

    monkeypatch.setattr(auth, "_ask_to_revoke", asked)

    assert auth.end_kept_sign_in(kept, seconds=30) == Ended("revoked", in_turn=True)
    assert keychain.held == {} and keychain.deleted == [name]


def test_an_address_that_never_answers_takes_none_of_the_other_sign_ins_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The first of two is a deployment that is gone. Given all the time
    there was, it used it up, and the second sign-in was deleted from this
    computer with its address, which answers at once, never asked. Each has
    an equal share of what is left when its turn comes.

    By the clock removal is given, which the address that never answers
    moves on by all it was allowed: how the time is shared is arithmetic.
    This was counted on a stopwatch, with real waits and four seconds for
    the two. A runner that stalled for two of them, with nothing wrong,
    left the second sign-in no time, and the test failed. The real waits
    are the next test's, with time to spare."""
    caplog.set_level(logging.INFO)
    now = [0.0]
    given: list[tuple[KeptSignIn, float]] = []
    gone, there = _kept("https://gone.example.test"), _kept(PREVIEW)

    def end(kept: KeptSignIn, *, seconds: float) -> Ended:
        given.append((kept, seconds))
        if kept == gone:
            # It never answers: all it was given goes by.
            now[0] += seconds
            return Ended("deleted", in_turn=True)
        return Ended("revoked", in_turn=True)

    hooks.sign_out([gone, there], seconds=4.0, end=end, clock=lambda: now[0])

    # Half each: the first no more than its share, the second all of its own.
    assert given == [(gone, 2.0), (there, 2.0)]
    assert f"Ended this computer's sign-in at {there.revoke_url}" in caplog.text
    assert f"Deleted this computer's sign-in for {gone.revoke_url}" in caplog.text


def test_after_an_address_that_never_answers_the_next_sign_in_is_still_asked(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same two with nothing stood in for removal itself: the first
    address is asked and never answers, removal gives up on it, and the
    second, whose address answers at once, is asked with both of its
    tokens and ended.

    With time to spare, so that nothing here rests on a few seconds of a
    runner's time: a minute for the two, and the wait for the first given
    up as soon as its address has been asked, which leaves the second
    nearly all of it."""
    caplog.set_level(logging.INFO)
    keychain, autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    gone, there = "https://gone.example.test", PREVIEW
    for address in (gone, there):
        keychain.sign_in(_config(address), "an-access-token", "a-refresh-token")
    post = auth.httpx.Client.post
    asked, over = threading.Event(), threading.Event()

    def no_answer_from_the_first(client: Any, url: str, *, json: dict[str, str]) -> httpx.Response:
        if url.startswith(gone):
            asked.set()
            over.wait(300)
        return post(client, url, json=json)

    monkeypatch.setattr(auth.httpx.Client, "post", no_answer_from_the_first)
    # The first sign-in's two waits, and not the second's.
    _the_wait_is_given_up_once(asked, monkeypatch, the_first=2)

    try:
        hooks.sign_out([_kept(gone), _kept(there)], seconds=60.0)
    finally:
        over.set()

    assert "AutoGPT gave no answer in time when asked to end a sign-in" in caplog.text
    assert f"Deleted this computer's sign-in for {gone}/api/oauth/revoke" in caplog.text
    assert f"Ended this computer's sign-in at {there}/api/oauth/revoke" in caplog.text
    assert keychain.held == {}
    # Both of the second's tokens reached its address.
    assert sorted(body["token_type_hint"] for url, body in autogpt.posted if there in url) == [
        "access_token",
        "refresh_token",
    ]


def test_one_programs_long_refresh_takes_no_time_from_the_other_sign_ins(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every sign-in is ended first, and only then is any waited for: the
    wait for one program's turn would otherwise use up the time the next
    address's revocation needs. The waiting shares what is left."""
    caplog.set_level(logging.INFO)
    now = [0.0]
    did: list[tuple[str, KeptSignIn, float]] = []
    busy, held_for_good, free = _kept(), _kept("https://third.example.test"), _kept(PREVIEW)

    def end(kept: KeptSignIn, *, seconds: float) -> Ended:
        did.append(("end", kept, seconds))
        now[0] += 3.0
        return Ended("revoked", in_turn=kept == free)

    def again(kept: KeptSignIn, *, seconds: float) -> str | None:
        did.append(("again", kept, seconds))
        now[0] += 10.0
        return "deleted" if kept == busy else None

    hooks.sign_out(
        [busy, held_for_good, free], seconds=25.0, end=end, again=again, clock=lambda: now[0]
    )

    assert did == [
        ("end", busy, pytest.approx(25.0 / 3)),
        ("end", held_for_good, 11.0),
        ("end", free, 19.0),
        ("again", busy, 8.0),
        ("again", held_for_good, 6.0),
    ]
    assert f"Deleted this computer's sign-in for {busy.revoke_url}, once the program" in caplog.text
    assert hooks.MAY_BE_LEFT % held_for_good.revoke_url in caplog.text
    assert hooks.MAY_BE_LEFT % busy.revoke_url not in caplog.text
    assert hooks.MAY_BE_LEFT % free.revoke_url not in caplog.text


def test_a_sign_in_ended_without_its_turn_says_so_and_one_with_it_does_not(
    monkeypatch: pytest.MonkeyPatch, no_lock_files: None
) -> None:
    monkeypatch.setattr(auth, "_END_TURN_SECONDS", 0.05)
    keychain, _autogpt = _Keychain(monkeypatch), _AutoGPT(monkeypatch)
    kept = _kept(PREVIEW)
    keychain.sign_in(_config(PREVIEW))

    with _file_lock(_lock_file(kept)):
        assert auth.end_kept_sign_in(kept, seconds=30) == Ended("revoked", in_turn=False)
        assert keychain.deleted == [], "its entry is not deleted outside its turn"
        # Nothing is looked at again without the turn: that was done.
        keychain.held[(kept.service, kept.entry)] = _refreshed(_config(PREVIEW))
        looked: list[str] = []
        monkeypatch.setattr(auth.keyring, "get_password", lambda *_given: looked.append("read"))
        assert auth.end_what_was_stored_since(kept, seconds=0.1) is None
        assert looked == [] and keychain.deleted == []

    monkeypatch.setattr(auth.keyring, "get_password", keychain._get)
    assert auth.end_what_was_stored_since(kept, seconds=30) == "revoked"
    assert keychain.held == {} and len(keychain.deleted) == 1
    # And with nothing stored since, there is nothing to end.
    assert auth.end_what_was_stored_since(kept, seconds=30) == "none"
    assert len(keychain.deleted) == 1


def test_removal_takes_what_the_app_set_up_and_leaves_what_a_person_keeps(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "own"
    hooks.remember(own, _config(PREVIEW))
    state = local_state.folder(_config(PREVIEW))
    assert state.parent == folder / "state"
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
    # With no other address's state there, the folder they are in goes too.
    assert not own.exists() and not (folder / "state").exists()
    assert [file.read_text(encoding="utf-8") for file in kept] == ["a person's"] * 3


def test_removal_leaves_the_state_of_an_address_the_app_was_never_started_for(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`state` holds a folder for every address of the account. One for
    another address is a daemon's that `autogpt-shim start` runs from
    somewhere else, which removing the app does not stop: with its pause
    deleted, it connected again at its next look."""
    hooks.remember(own, _config())
    hooks.remember(own, _config(PREVIEW))
    another = _config("https://another.autogpt.example.test")
    for config in (_config(), _config(PREVIEW), another):
        local_state.pause(local_state.folder(config))
        local_state.write_file(local_state.folder(config) / "status.json", b"{}")
    monkeypatch.setattr(hooks, "_stop_starting_at_login", lambda: None)
    monkeypatch.setattr(hooks, "sign_out", lambda signed_in: None)

    hooks.remove_from_this_account()

    assert not own.exists()
    assert not local_state.folder(_config()).exists()
    assert not local_state.folder(_config(PREVIEW)).exists()
    theirs = local_state.folder(another)
    assert local_state.is_paused(theirs), "the other daemon is still paused"
    assert sorted(file.name for file in theirs.iterdir()) == ["paused", "status.json"]
    assert [folder.name for folder in (tmp_path / "own" / "state").iterdir()] == [theirs.name]


@pytest.mark.parametrize("unreadable", ["refused", "no list"])
def test_removal_keeps_a_list_it_cant_read_and_what_the_list_names(
    own: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, unreadable: str
) -> None:
    """Taken for an empty one, removal ended no sign-in and took no state
    away, and then deleted the folder the list is in: the only word of
    what it had left behind. The list stays, for the removal of an app
    installed again to go by. What starts at login still goes: that names
    a program that is about to be gone."""
    hooks.remember(own, _config(PREVIEW))
    state = local_state.folder(_config(PREVIEW))
    local_state.pause(state)
    was = (own / hooks.SIGN_INS).read_bytes()
    refused = [0]
    if unreadable == "refused":
        refused = _reads_refused(monkeypatch, own, 1_000)
    else:
        was = b'{"not": "a list"}'
        (own / hooks.SIGN_INS).write_bytes(was)
    done: list[Any] = []
    monkeypatch.setattr(hooks, "_stop_starting_at_login", lambda: done.append("login"))
    monkeypatch.setattr(hooks, "sign_out", lambda signed_in: done.append(signed_in))

    hooks.remove_from_this_account()

    assert done == ["login"]
    assert "could not be read, so none was ended" in caplog.text
    refused[0] = 0
    assert (own / hooks.SIGN_INS).read_bytes() == was
    assert local_state.is_paused(state)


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

    assert json.loads((own / hooks.SIGN_INS).read_bytes()) == [
        {**asdict(_kept(PREVIEW)), "state": local_state.folder(_config(PREVIEW)).name}
    ]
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
