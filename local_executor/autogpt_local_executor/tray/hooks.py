"""What the tray program does when Setup, the updater or Windows' list of
installed apps starts it, in place of its own start.

On Windows the app is installed and updated by Velopack
(scripts/pack_windows_setup.py). At four moments Velopack runs the app's
main program, which is the tray program, with `--veloapp-<moment>
<version>`, waits for it to end and goes on: after an install, before and
after an update, and before the app is removed. Such a start is answered
here (`answer`), before anything of the tray's own start: it takes no lock,
shows no window, starts no daemon, and always ends with 0, since Setup
tells a person that the install went wrong for any other code. Velopack
ends one that takes too long (HOOK_SECONDS).

- After an install, a note is left that the next start is the first
  (FIRST_START). Setup starts the app itself when a person opened it, and
  says so in the app's environment, but a Setup run with `--silent` starts
  nothing: the note is what makes the first start a person makes the first.
- Before the app is removed (`remove`), what it set up on the account goes
  with it: its entry among what starts at login, the sign-in, and its own
  state. The folder with the logs, the config file a person wrote and the
  audit log are left, on purpose (README.md, "Removing it").
- Around an update there is nothing to do: the tray program stopped the
  daemon before it handed over (app.Tray._update).

The tray program also writes down here which platforms it was started for
(`remember`), so that removing the app can sign each of them out.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# How Velopack names a start that is one of its own, and the four it makes.
PREFIX = "--veloapp-"
AFTER_INSTALL = "--veloapp-install"
BEFORE_UPDATE = "--veloapp-obsolete"
AFTER_UPDATE = "--veloapp-updated"
BEFORE_REMOVAL = "--veloapp-uninstall"
# How long Velopack waits for each before it ends the program (1.2.161:
# commands/install.rs, apply_windows_impl.rs and uninstall.rs).
HOOK_SECONDS = {AFTER_INSTALL: 30, BEFORE_UPDATE: 15, AFTER_UPDATE: 15, BEFORE_REMOVAL: 60}
# How long removal spends asking AutoGPT to end this computer's sign-ins,
# all of them together: well inside the 60 seconds, with the rest of the
# removal still to do. What is kept on this computer is deleted whether or
# not AutoGPT answered.
SIGN_OUT_SECONDS = 25.0
# What Setup sets in the environment of the app it starts after an install.
FIRST_RUN_VARIABLE = "VELOPACK_FIRSTRUN"
# And the updater, in the environment of the app it starts after an update.
RESTARTED_VARIABLE = "VELOPACK_RESTART"
# In the tray program's own folder: the note that the next start is the
# first after an install, and the options the program was started with.
FIRST_START = "first-start"
STARTED_WITH = "started-with.json"
# How many different sets of options are kept: a person has one platform,
# and somebody trying previews a few.
MOST_REMEMBERED = 8
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def answer(arguments: Sequence[str], *, remove: Callable[[], None] | None = None) -> int | None:
    """Do what a start of Velopack's own asks, and say what the program
    ends with: 0. None for any other start, which is the tray's own.

    A moment this version knows nothing of is answered the same way, with
    nothing done: a tray that came up in the middle of an update would be
    ended by the updater a moment later."""
    if not arguments or not arguments[0].lower().startswith(PREFIX):
        return None
    moment = arguments[0].lower()
    try:
        _log_to_the_trays_file()
        logger.info("Started for %s", " ".join(arguments[:2]))
        if moment == AFTER_INSTALL:
            note_first_start(_own())
        elif moment == BEFORE_REMOVAL:
            (remove or remove_from_this_account)()
    except Exception:
        # Nothing of this may fail an install or stop a removal.
        logger.exception("Could not finish what %s asks", moment)
    return 0


def _own() -> Path:
    from .. import local_state

    return local_state.own_folder() / "tray"


def _log_to_the_trays_file() -> None:
    """Into the file the tray program writes (app.main), which is where a
    person looks for what the app did."""
    from .. import install

    logs = install.default_stdout_log().parent
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=logs / "tray.log",
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


# ── The first start ──────────────────────────────────────────────────────────


def note_first_start(own: Path) -> None:
    from .. import local_state

    local_state.write_file(own / FIRST_START, b"")


def take_first_start(own: Path, environ: Any = None) -> bool:
    """Whether this start is the first since Setup installed the app, by
    the note the install left or by Setup's word in the environment. Asked
    once: the note is gone afterwards, and nothing the program starts is
    told that it is a first start."""
    environ = os.environ if environ is None else environ
    by_setup = environ.pop(FIRST_RUN_VARIABLE, None) is not None
    try:
        (own / FIRST_START).unlink()
    except FileNotFoundError:
        return by_setup
    except OSError as exc:
        # Can't be taken away, so it would be there at every start.
        logger.warning("The note of a first start could not be removed: %s", exc)
        return by_setup
    return True


def take_restarted(environ: Any = None) -> bool:
    """Whether the updater started this program, after an update that went
    in or one that didn't. Taken out of the environment, as above."""
    environ = os.environ if environ is None else environ
    return environ.pop(RESTARTED_VARIABLE, None) is not None


# ── Which platforms the app was used for ─────────────────────────────────────


def remembered(own: Path) -> list[list[str]]:
    """The sets of options the tray program was started with, newest
    last."""
    try:
        kept = json.loads((own / STARTED_WITH).read_bytes())
    except (OSError, ValueError):
        return []
    if not isinstance(kept, list):
        return []
    return [
        options
        for options in kept
        if isinstance(options, list) and all(isinstance(option, str) for option in options)
    ]


def remember(own: Path, arguments: Sequence[str]) -> None:
    """Write down the options this start was made with (which platform,
    which config file): each names a sign-in that removing the app ends."""
    from .. import local_state

    kept = [options for options in remembered(own) if options != list(arguments)]
    kept = [*kept, list(arguments)][-MOST_REMEMBERED:]
    with contextlib.suppress(OSError):
        local_state.write_file(own / STARTED_WITH, json.dumps(kept).encode("utf-8"))


# ── Removal ──────────────────────────────────────────────────────────────────


def remove_from_this_account() -> None:
    """Before Velopack deletes the app's folder: take away what the app
    set up outside it. Velopack has ended every program of the app by now,
    and ends this one if it is still running after a minute."""
    from .. import local_state, packaged

    packaged.restore_environment_for_children()
    own = _own()
    for step in (
        _stop_starting_at_login,
        lambda: sign_out([[], *remembered(own)]),
        lambda: _forget_state(local_state.own_folder()),
    ):
        try:
            step()
        except Exception:
            logger.exception("A part of the removal could not be done")


def _stop_starting_at_login() -> None:
    """The entry that starts this app at login, which would name a program
    that is gone. One that starts another copy of the tray program (a
    download unpacked elsewhere) is that copy's, and stays."""
    if sys.platform != "win32":
        return
    from .. import packaged
    from . import windows

    if windows.forget_login_entry(packaged.tray_command()[0]):
        logger.info("Removed the entry that started AutoGPT at login")


def sign_out(
    started_with: Sequence[Sequence[str]],
    *,
    seconds: float = SIGN_OUT_SECONDS,
    run: Callable[..., Any] = subprocess.run,
    forget: Callable[[Sequence[str]], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """End this computer's sign-in for each platform the app was started
    for: ask AutoGPT to revoke it, as the menu's Sign out does (the command
    line's own `revoke`), within `seconds` for all of them, and delete
    what this computer keeps of it whether or not that was answered. A
    sign-in left in the keychain would outlive the app."""
    from .. import packaged

    seen: list[list[str]] = []
    give_up = clock() + seconds
    for options in started_with:
        if list(options) in seen:
            continue
        seen.append(list(options))
        left = give_up - clock()
        if left >= 1:
            try:
                run(
                    [*packaged.shim_command(), *options, "revoke"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=left,
                    creationflags=NO_WINDOW,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("AutoGPT was not asked to end a sign-in: %s", type(exc).__name__)
        else:
            logger.warning("No time left to ask AutoGPT to end a sign-in")
        try:
            (forget or forget_sign_in)(options)
        except Exception as exc:
            logger.warning("A sign-in could not be deleted from this computer: %s", exc)


def settings(options: Sequence[str]) -> tuple[Path | None, dict[str, str]]:
    """The config file and the settings that a set of the tray program's
    options names (app.main)."""
    config_file: Path | None = None
    overrides: dict[str, str] = {}
    for option, value in zip(options[::2], options[1::2]):
        if option == "--config":
            config_file = Path(value)
        elif option in ("--platform-url", "--platform-oauth-url"):
            overrides[option.removeprefix("--").replace("-", "_")] = value
    return config_file, overrides


def forget_sign_in(options: Sequence[str]) -> None:
    """Delete the sign-in this computer keeps for the platform `options`
    name, without a word to that platform."""
    from ..auth import KeychainTokenStore
    from ..config import load_config

    config_file, overrides = settings(options)
    KeychainTokenStore(load_config(config_path=config_file, overrides=overrides))._delete_record()


def _forget_state(own_folder: Path) -> None:
    """What the app kept for itself: whether it was paused, whether
    computer use was on, what the tray last showed. An app installed again
    starts as a new one does. The logs, the config file and the audit log
    are elsewhere in the folder, and stay."""
    for name in ("tray", "state"):
        shutil.rmtree(own_folder / name, ignore_errors=True)


__all__ = [
    "AFTER_INSTALL",
    "AFTER_UPDATE",
    "BEFORE_REMOVAL",
    "BEFORE_UPDATE",
    "FIRST_RUN_VARIABLE",
    "FIRST_START",
    "HOOK_SECONDS",
    "RESTARTED_VARIABLE",
    "SIGN_OUT_SECONDS",
    "answer",
    "forget_sign_in",
    "note_first_start",
    "remember",
    "remembered",
    "remove_from_this_account",
    "settings",
    "sign_out",
    "take_first_start",
    "take_restarted",
]
