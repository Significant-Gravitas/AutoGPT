"""What the tray program does when Setup, the updater or Windows' list of
installed apps starts it (tray.hooks): each such start is answered before
the tray's own, the first start after an install is told from the later
ones, and removing the app takes with it what the app set up."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import auth, install, local_state, packaged
from autogpt_local_executor.config import load_config
from autogpt_local_executor.tray import app, hooks, windows

PREVIEW = ["--platform-url", "https://preview.autogpt.example.test"]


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
    ],
)
def test_a_start_of_the_trays_own_is_not_answered_here(arguments: list[str], own: Path) -> None:
    assert hooks.answer(arguments) is None
    assert not own.exists()


@pytest.mark.parametrize(
    "moment",
    [
        hooks.AFTER_INSTALL,
        hooks.BEFORE_UPDATE,
        hooks.AFTER_UPDATE,
        hooks.BEFORE_REMOVAL,
        # As Velopack compares them: without regard to case.
        "--VeloApp-Updated",
        # One a later Velopack might add, which this version knows nothing of.
        "--veloapp-something-new",
    ],
)
def test_each_of_velopacks_starts_ends_with_0(moment: str, own: Path) -> None:
    """Setup tells a person that the install went wrong for any other
    code."""
    removed: list[bool] = []

    assert hooks.answer([moment, "0.12.1"], remove=lambda: removed.append(True)) == 0
    assert removed == ([True] if moment == hooks.BEFORE_REMOVAL else [])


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


# ── Which platforms the app was used for ─────────────────────────────────────


def test_the_options_of_each_start_are_remembered_once(own: Path) -> None:
    hooks.remember(own, [])
    hooks.remember(own, PREVIEW)
    hooks.remember(own, [])

    assert hooks.remembered(own) == [PREVIEW, []]


def test_only_so_many_are_remembered(own: Path) -> None:
    for number in range(hooks.MOST_REMEMBERED + 3):
        hooks.remember(own, ["--platform-url", f"https://p{number}.example.test"])

    kept = hooks.remembered(own)
    assert len(kept) == hooks.MOST_REMEMBERED
    assert kept[-1] == ["--platform-url", f"https://p{hooks.MOST_REMEMBERED + 2}.example.test"]


@pytest.mark.parametrize("held", [b"", b"{", b'{"a": 1}', b'[["ok"], "no", [1], null]'])
def test_a_file_that_is_not_the_list_is_read_as_what_it_holds_of_one(
    own: Path, held: bytes
) -> None:
    own.mkdir(parents=True)
    (own / hooks.STARTED_WITH).write_bytes(held)

    assert hooks.remembered(own) == ([["ok"]] if b"ok" in held else [])


def test_the_options_name_a_config_file_and_a_platform() -> None:
    assert hooks.settings([]) == (None, {})
    assert hooks.settings(
        [*PREVIEW, "--config", "C:\\c.toml", "--platform-oauth-url", "https://a.example.test"]
    ) == (
        Path("C:\\c.toml"),
        {
            "platform_url": "https://preview.autogpt.example.test",
            "platform_oauth_url": "https://a.example.test",
        },
    )


# ── Removal ──────────────────────────────────────────────────────────────────


class _Ran:
    def __init__(self, failure: Exception | None = None) -> None:
        self.commands: list[list[str]] = []
        self.options: list[dict[str, Any]] = []
        self.failure = failure

    def __call__(self, command: list[str], **options: Any) -> Any:
        self.commands.append(command)
        self.options.append(options)
        if self.failure is not None:
            raise self.failure
        return subprocess.CompletedProcess(command, 0)


def test_removal_signs_out_each_platform_the_app_was_started_for() -> None:
    ran, forgotten = _Ran(), []

    hooks.sign_out([[], PREVIEW, []], run=ran, forget=forgotten.append)

    shim = packaged.shim_command()
    assert ran.commands == [[*shim, "revoke"], [*shim, *PREVIEW, "revoke"]]
    assert forgotten == [[], PREVIEW]
    for options in ran.options:
        # No window, no terminal, and an end.
        assert options["creationflags"] == hooks.NO_WINDOW
        assert options["stdin"] == subprocess.DEVNULL
        assert 0 < options["timeout"] <= hooks.SIGN_OUT_SECONDS


@pytest.mark.parametrize(
    "failure",
    [subprocess.TimeoutExpired(["revoke"], 25), OSError("no such program")],
)
def test_a_sign_in_is_deleted_whether_or_not_autogpt_was_reached(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    """Left in the keychain, it would outlive the app: nothing on the
    computer would show it, and nothing would ever delete it."""
    forgotten: list[Sequence[str]] = []

    hooks.sign_out([PREVIEW], run=_Ran(failure), forget=forgotten.append)

    assert forgotten == [PREVIEW]
    assert "AutoGPT was not asked to end a sign-in" in caplog.text


def test_the_sign_outs_share_the_time_velopack_allows() -> None:
    """Velopack ends a removal's hook after a minute, and what comes after
    the sign-outs would not be done."""
    now = [0.0]
    ran, forgotten = _Ran(), []

    def slow(command: list[str], **options: Any) -> Any:
        now[0] += 20.0
        return ran(command, **options)

    hooks.sign_out(
        [[], PREVIEW, ["--config", "other.toml"]],
        seconds=25.0,
        run=slow,
        forget=forgotten.append,
        clock=lambda: now[0],
    )

    assert [options["timeout"] for options in ran.options] == [25.0, 5.0]
    # The third is not asked of AutoGPT, and is deleted here all the same.
    assert forgotten == [[], PREVIEW, ["--config", "other.toml"]]


def test_a_sign_in_that_cant_be_deleted_doesnt_keep_the_next_from_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    forgotten: list[Sequence[str]] = []

    def forget(options: Sequence[str]) -> None:
        if not options:
            raise RuntimeError("the keychain is locked")
        forgotten.append(options)

    hooks.sign_out([[], PREVIEW], run=_Ran(), forget=forget)

    assert forgotten == [PREVIEW]
    assert "could not be deleted from this computer: the keychain is locked" in caplog.text


def test_deleting_a_sign_in_takes_that_platforms_record_and_no_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        auth.keyring, "delete_password", lambda service, name: deleted.append((service, name))
    )

    hooks.forget_sign_in(PREVIEW)

    config = load_config(overrides={"platform_url": PREVIEW[1]})
    assert deleted == [(auth.KEYCHAIN_SERVICE, auth.KeychainTokenStore(config)._record_key)]
    assert deleted[0][1] != auth.KeychainTokenStore(load_config())._record_key


def test_removal_takes_what_the_app_set_up_and_leaves_what_a_person_keeps(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "own"
    hooks.remember(own, PREVIEW)
    state = folder / "state" / "0123456789abcdef"
    local_state.pause(state)
    local_state.write_file(state / "tray.json", b'{"computer_use": true}')
    kept = [folder / "audit.log", folder / "cua-driver" / "config.json", folder / "config.toml"]
    for file in kept:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("a person's", encoding="utf-8")
    done: list[Any] = []
    monkeypatch.setattr(hooks, "_stop_starting_at_login", lambda: done.append("login"))
    monkeypatch.setattr(hooks, "sign_out", lambda started_with: done.append(started_with))

    hooks.remove_from_this_account()

    # The default platform, and each one the app was started for.
    assert done == ["login", [[], PREVIEW]]
    assert not own.exists() and not (folder / "state").exists()
    assert [file.read_text(encoding="utf-8") for file in kept] == ["a person's"] * 3


def test_one_part_of_the_removal_failing_doesnt_stop_the_others(
    own: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hooks.remember(own, PREVIEW)
    signed_out: list[Any] = []

    def no_registry() -> None:
        raise OSError("the registry said no")

    monkeypatch.setattr(hooks, "_stop_starting_at_login", no_registry)
    monkeypatch.setattr(hooks, "sign_out", signed_out.append)

    hooks.remove_from_this_account()

    assert signed_out == [[[], PREVIEW]]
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
    hooks.remember(own, PREVIEW)

    assert json.loads((own / hooks.STARTED_WITH).read_bytes()) == [PREVIEW]
    if sys.platform != "win32":
        for name in (hooks.FIRST_START, hooks.STARTED_WITH):
            assert (own / name).stat().st_mode & 0o077 == 0


def test_a_start_of_velopacks_is_written_to_the_trays_log(
    own: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    hooks.answer([hooks.AFTER_UPDATE, "0.12.2", "more"])

    assert "Started for --veloapp-updated 0.12.2" in caplog.text
