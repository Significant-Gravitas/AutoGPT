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
ends one that takes too long (HOOK_SECONDS). What it does is written to the
tray program's log, and is done just the same where that log can't be had.

On a Mac, Velopack makes none of the four: its updater there swaps the
app and opens it, and macOS has no list an app is removed through. The
app answers the same starts all the same. The one for a removal is how a
Mac's app is asked to take away what it set up on the account before it
is thrown away (`AutoGPT --veloapp-uninstall <version>`): nothing runs
when an app is dragged to the Trash, so that is the only moment there is.

A start is one of those four only by its exact name with a version after
it, which is how Velopack makes them. What one of them does is not to be
had by a spelling near it, or by the name alone: removal takes the
sign-ins and the app's state with it.

- After an install, a note is left that the next start is the first
  (FIRST_START). Setup starts the app itself when a person opened it, and
  says so in the app's environment, but a Setup run with `--silent` starts
  nothing: the note is what makes the first start a person makes the first.
- Before the app is removed (`remove`), what it set up on the account goes
  with it: its entry among what starts at login, the sign-in, and its own
  state, which is the tray program's folder and the state folder of each
  address it was started for. A state folder for any other address is
  another program's (a daemon that `autogpt-shim start` runs from
  somewhere else), and stays, with that daemon's pause in it. The folder
  with the logs, the config file a person wrote and the audit log are
  left, on purpose (README.md, "Removing it").
- Around an update there is nothing to do: the tray program stopped the
  daemon before it handed over (app.Tray._update).

The tray program also writes down here, each time it starts, where the
sign-in for the address it was started for is kept, where AutoGPT is
asked to end it and which folder that address's daemon keeps its state in
(`remember`), so that removing the app can end each sign-in and take each
of those folders away with no configuration to load: the config file a
start named may be gone by then, or name another address.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..auth import Ended, KeptSignIn
    from ..config import ShimConfig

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
# How long removal spends ending this computer's sign-ins, all of them
# together: asking AutoGPT to end each, and then waiting for any that
# another program was in the middle of changing (sign_out). Well inside the
# 60 seconds, with the rest of the removal still to do. What is kept on this
# computer is deleted whether or not AutoGPT answered. With no other program
# in the way, none of it is spent waiting.
SIGN_OUT_SECONDS = 25.0
# What Setup sets in the environment of the app it starts after an install.
FIRST_RUN_VARIABLE = "VELOPACK_FIRSTRUN"
# And the updater, in the environment of the app it starts after an update.
RESTARTED_VARIABLE = "VELOPACK_RESTART"
# In the tray program's own folder: the note that the next start is the
# first after an install, and where the sign-in of each address the program
# was started for is kept and revoked.
FIRST_START = "first-start"
# The note that the app's first window was answered on this account, where
# no installer says which start is the first (started_before).
STARTED = "started"
SIGN_INS = "sign-ins.json"
# What a list that holds something else than a list is set aside as, its
# name with this after it (remember).
UNREADABLE = ".unreadable"
# Beside the list, a list of one entry for a start that could not read the
# list, and so could not add to it (remember): named for the entry, so
# that the same start writes the same file. Removal goes by all of them.
ALSO = "sign-ins.*.json"
# How often a list that is refused is read again, a twenty-fifth of a
# second apart.
READ_TRIES = 25
# In each entry of that list, beside where the sign-in is: the name of the
# folder the daemon for that address keeps its state in (local_state.folder).
# A name of that folder's own kind and nothing else, since removal deletes
# the folder it names: never a path.
STATE = "state"
_STATE_NAME = re.compile(r"[0-9a-f]{16}")


def answer(arguments: Sequence[str], *, remove: Callable[[], None] | None = None) -> int | None:
    """Do what a start of Velopack's own asks, and say what the program
    ends with: 0. None for any other start, which is the tray's own.

    A start of Velopack's is `--veloapp-<moment>` and then a version. What
    a moment asks is done only for one of the four names, spelled exactly
    as Velopack spells it: `--veloapp-uninstall` alone, or under another
    spelling, removes nothing. Any other `--veloapp-` name with a version
    after it is a moment this version knows nothing of (one a later
    Velopack adds), and is answered the same way with nothing done: a tray
    that came up in the middle of an update would be ended by the updater
    a moment later. Anything else is no start of Velopack's, and goes to
    the tray's own start, which refuses an option it doesn't know."""
    if len(arguments) < 2 or not arguments[0].lower().startswith(PREFIX):
        return None
    from .updates import is_version

    moment, version = arguments[0], arguments[1]
    if not is_version(version):
        return None
    # By itself, and not with the work below: where the log can't be had
    # (its folder can't be made, the file can't be opened), a removal would
    # otherwise end with 0 having removed nothing, and the entry that
    # starts the app at login, the sign-ins and the state would outlive the
    # app. Nothing is then there to say so in.
    with contextlib.suppress(Exception):
        _log_to_the_trays_file()
    try:
        logger.info("Started for %s %s", moment, version)
        if moment == AFTER_INSTALL:
            note_first_start(_own())
        elif moment == BEFORE_REMOVAL:
            (remove or remove_from_this_account)()
        elif moment not in HOOK_SECONDS:
            logger.info("%s is no moment this version knows: nothing is done", moment)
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


def started_before(own: Path) -> bool:
    """Whether the window that says the app is here was answered on this
    account before, by the note that leaves (note_started). For a Mac,
    where no installer leaves a note of an install (note_first_start): the
    app is opened from wherever it was put, and it says that it is here
    until a person has seen it say so."""
    return (own / STARTED).exists()


def note_started(own: Path) -> None:
    """Note that the window that says the app is here was answered: the
    next start is no first one. OSError where the note can't be written,
    and the window then comes again."""
    from .. import local_state

    local_state.write_file(own / STARTED, b"")


def take_restarted(environ: Any = None) -> bool:
    """Whether the updater started this program, after an update that went
    in or one that didn't. Taken out of the environment, as above."""
    environ = os.environ if environ is None else environ
    return environ.pop(RESTARTED_VARIABLE, None) is not None


# ── Which sign-ins the app was used with ─────────────────────────────────────


def _written_down(own: Path) -> list[dict[str, str]]:
    """The list as it is kept (_held), for what only reads it: empty where
    it can't be read, which is said in the log."""
    try:
        return _held(own)
    except (OSError, ValueError) as exc:
        logger.warning("The list of this computer's sign-ins could not be read: %s", exc)
        return []


def _held(own: Path) -> list[dict[str, str]]:
    """The list as it is kept, in the order it was written: for each start
    the tray program made for an address, where that address's sign-in is
    kept and revoked (the names of auth.KeptSignIn) and, under STATE, the
    name of its state folder. Only entries that are whole. An entry from
    before the folder was written down has none, and neither has one whose
    name for it is not a state folder's. After it, what the files beside
    it hold (ALSO).

    Empty where there is no file: no start has written one. A file that
    is there and can't be read is not that, and neither is one that holds
    something else than a list: OSError, and for the list itself
    ValueError."""
    entries = _listed(own / SIGN_INS)
    for also in sorted(own.glob(ALSO)):
        try:
            entries.extend(_listed(also))
        except ValueError as exc:
            raise OSError(f"{also.name}: {exc}") from exc
    return entries


def _listed(file: Path) -> list[dict[str, str]]:
    """The whole entries `file` holds (_held). Read again for a second or
    so where it is refused, since Windows refuses a file that another
    program has open that instant."""
    from ..auth import KeptSignIn

    for tries_left in reversed(range(READ_TRIES)):
        try:
            kept = file.read_bytes()
        except FileNotFoundError:
            return []
        except OSError:
            if not tries_left:
                raise
            time.sleep(0.04)
        else:
            break
    held = json.loads(kept)
    if not isinstance(held, list):
        raise ValueError("it holds no list")
    names = [field.name for field in fields(KeptSignIn)]
    entries: list[dict[str, str]] = []
    for one in held:
        if not isinstance(one, dict) or not all(isinstance(one.get(name), str) for name in names):
            continue
        entry = {name: one[name] for name in names}
        state = one.get(STATE)
        if isinstance(state, str) and _STATE_NAME.fullmatch(state):
            entry[STATE] = state
        entries.append(entry)
    return entries


def remembered(own: Path) -> list[KeptSignIn]:
    """Where the sign-in of each address the tray program was started for
    is kept and revoked, in the order they were first written down."""
    return _sign_ins(_written_down(own))


def state_folders(own: Path) -> list[str]:
    """The names of the state folders of the addresses the tray program
    was started for: the app's own state, which its removal takes away.
    No other folder beside them is the app's."""
    return _states(_written_down(own))


def _sign_ins(held: list[dict[str, str]]) -> list[KeptSignIn]:
    from ..auth import KeptSignIn

    names = [field.name for field in fields(KeptSignIn)]
    return list(dict.fromkeys(KeptSignIn(**{name: one[name] for name in names}) for one in held))


def _states(held: list[dict[str, str]]) -> list[str]:
    return list(dict.fromkeys(one[STATE] for one in held if STATE in one))


def remember(own: Path, config: ShimConfig) -> None:
    """Write down where the sign-in for the address this start was made
    for is kept, where AutoGPT is asked to end it, and which folder the
    daemon for that address keeps its state in: what removing the app
    needs to end that sign-in and to take that state away, with no
    configuration to load. The first two are the token store's own word
    (auth.KeychainTokenStore.kept), so that what is written is what a
    sign-in is stored under, and the folder is local_state's.

    Every address, however many: one left out is a sign-in that removal
    leaves in the keychain. A list that can't be written is said in the
    log, since nothing else would show it.

    Added to what the list holds, and never written over a list that could
    not be read: taken for an empty one, that list came back with this
    address alone, and removal left every earlier sign-in in the keychain.
    The list is then left as it is, and this address is written down in a
    file of its own beside it (ALSO), which removal reads with the list:
    an app removed before its next start would otherwise leave this
    address's sign-in behind. One that holds something else than a list
    has no entry removal could use: it is set aside, and a new list begun,
    and where it can't be set aside it is left as well."""
    from .. import local_state
    from ..auth import KeychainTokenStore

    entry = {**asdict(KeychainTokenStore(config).kept()), STATE: local_state.folder(config).name}
    try:
        held = _held(own)
    except OSError as exc:
        logger.warning(
            "The list of this computer's sign-ins could not be read, so it is left as it "
            "is, and this start is written down beside it: %s",
            exc,
        )
        _write_down(own / _also(entry), [entry])
        return
    except ValueError as exc:
        try:
            os.replace(own / SIGN_INS, own / (SIGN_INS + UNREADABLE))
        except OSError as stays:
            logger.warning(
                "The list of this computer's sign-ins is not one that can be read (%s), "
                "and could not be set aside (%s). It is left as it is, and this start is "
                "written down beside it.",
                exc,
                stays,
            )
            _write_down(own / _also(entry), [entry])
            return
        logger.warning(
            "The list of this computer's sign-ins is not one that can be read (%s). "
            "It is set aside as %s, and a new one begun.",
            exc,
            SIGN_INS + UNREADABLE,
        )
        held = []
    if entry in held:
        return
    _write_down(own / SIGN_INS, [*held, entry])


def _also(entry: dict[str, str]) -> str:
    """The name of the file beside the list that holds `entry` alone."""
    named = hashlib.sha256(json.dumps(entry, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return ALSO.replace("*", named)


def _write_down(file: Path, entries: list[dict[str, str]]) -> None:
    from .. import local_state

    try:
        local_state.write_file(file, json.dumps(entries).encode("utf-8"))
    except OSError as exc:
        logger.warning(
            "This computer's sign-in could not be written down for the app's removal, "
            "which then leaves it in the keychain: %s",
            exc,
        )


# ── Removal ──────────────────────────────────────────────────────────────────


def remove_from_this_account() -> None:
    """Before Velopack deletes the app's folder: take away what the app
    set up outside it. Velopack has ended every program of the app by now,
    and ends this one if it is still running after a minute.

    The list of what the app was started for is read once, for the
    sign-ins and for the state folders alike. Where it is there and can't
    be read, neither is touched, and the list stays where it is: taken
    for an empty one, removal ended no sign-in, and then deleted the
    folder the list is in, the only word of what it had left behind. An
    app installed again adds to that list, and its removal goes by all of
    it."""
    from .. import local_state

    own = _own()
    steps: list[Callable[[], object]] = [_stop_starting_at_login, _forget_what_was_fetched]
    try:
        held = _held(own)
    except (OSError, ValueError) as exc:
        logger.warning(
            "The list of this computer's sign-ins could not be read, so none was ended and "
            "what the app kept for itself was left, the list with it, in %s: %s",
            own,
            exc,
        )
    else:
        steps += [
            lambda: sign_out(_sign_ins(held)),
            lambda: _forget_state(local_state.own_folder(), _states(held)),
        ]
    for step in steps:
        try:
            step()
        except Exception:
            logger.exception("A part of the removal could not be done")


def _stop_starting_at_login() -> None:
    """The entry that starts this app at login, which would name a program
    that is gone. One that starts another copy of the tray program (a
    download unpacked elsewhere) is that copy's, and stays."""
    from .. import packaged

    program = packaged.tray_command()[0]
    forgotten = False
    if sys.platform == "darwin":
        from . import macos

        forgotten = macos.forget_login_entry(program)
    elif sys.platform == "win32":
        from . import windows

        forgotten = windows.forget_login_entry(program)
    if forgotten:
        logger.info("Removed the entry that started AutoGPT at login")


def fetched_folder(home: Path | None = None) -> Path:
    """Where Velopack keeps the versions a Mac's app fetched, with what it
    notes of them: outside the app, under the app's ID (Velopack 1.2.161,
    locator.rs)."""
    from .updates import APP_ID

    return (home or Path.home()) / "Library" / "Caches" / "velopack" / APP_ID


def _forget_what_was_fetched() -> None:
    """On a Mac, the versions the app fetched: Velopack keeps them outside
    the app, and nothing of Velopack's runs at a Mac's removal to take
    them away. On Windows they are in the folder Velopack deletes."""
    if sys.platform != "darwin":
        return
    fetched = fetched_folder()
    if fetched.is_dir():
        shutil.rmtree(fetched)
        logger.info("Removed the versions AutoGPT had fetched, in %s", fetched)


# What the log says where another program kept a stored sign-in's turn for
# as long as the removal could wait: whose sign-in may be left, and what
# ends it. With the address AutoGPT is asked at to end that sign-in.
MAY_BE_LEFT = (
    "A sign-in for %s may be left on this computer. Another AutoGPT Local PC program was "
    "signing in, or refreshing its sign-in, for all the time the removal had: a copy of "
    "the command-line program, autogpt-shim, that runs from outside the app's folder, "
    "which removing the app does not stop. The sign-in is that program's as well, and "
    "stays in this account's keychain with whatever that program stores when it is done. "
    "To end it: stop that program, then run `autogpt-shim revoke` with the options it "
    "was started with."
)


def sign_out(
    kept: Sequence[KeptSignIn],
    *,
    seconds: float = SIGN_OUT_SECONDS,
    end: Callable[..., Ended] | None = None,
    again: Callable[..., str | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """End this computer's sign-in for each address the app was started
    for: read what the keychain holds for it, ask AutoGPT to revoke that,
    within `seconds` for all of them, and delete the entry whether or not
    that was answered (auth.end_kept_sign_in). A sign-in left in the
    keychain would outlive the app.

    By what was written down when the app started, and by nothing else:
    no configuration is loaded, so a config file that was moved, deleted
    or changed since changes nothing. One that can't be ended doesn't keep
    the next from it.

    Each has an equal share of the time that is left when its turn comes
    (_share), so that an address that does not answer takes none of the
    others' time.

    AutoGPT is asked to end each at once, whoever has its turn. Where
    another program had it (a copy of the command-line program that is
    not in the app's folder, which Velopack therefore did not end, in the
    middle of a refresh or a sign-in), the entry is not deleted then:
    nothing is written to the keychain outside the turn, and what that
    program stores a moment later would otherwise go unread. So, once
    AutoGPT has been asked about every sign-in, those are waited for with
    the time that is left, and the keychain is looked at again in their
    turn: what is found is ended and deleted
    (auth.end_what_was_stored_since). After the others, so that one
    program's long refresh takes no time from the rest. Where the time
    runs out with a turn still the other program's, the entry stays, as
    that program's, and the log says that a sign-in may be left, and how
    to end it (MAY_BE_LEFT)."""
    from ..auth import end_kept_sign_in, end_what_was_stored_since

    give_up = clock() + seconds
    not_in_turn: list[KeptSignIn] = []
    each = list(dict.fromkeys(kept))
    for number, one in enumerate(each):
        try:
            ended = (end or end_kept_sign_in)(one, seconds=_share(give_up - clock(), each[number:]))
        except Exception as exc:
            # Its kind and not its text, which can hold what the keychain held.
            logger.warning(
                "A sign-in could not be deleted from this computer: %s", type(exc).__name__
            )
            continue
        if not ended.in_turn:
            # Still in the keychain: what became of it is said at the look
            # that follows.
            not_in_turn.append(one)
            if ended.said == "revoked":
                logger.info(
                    "AutoGPT ended this computer's sign-in at %s. Another program has its "
                    "turn, so what this computer keeps of it goes once that program is done",
                    one.revoke_url,
                )
        elif ended.said == "revoked":
            logger.info("Ended this computer's sign-in at %s", one.revoke_url)
        elif ended.said == "deleted":
            logger.warning(
                "Deleted this computer's sign-in for %s, which AutoGPT was not asked to end "
                "or gave no answer about",
                one.revoke_url,
            )
    for number, one in enumerate(not_in_turn):
        try:
            said = (again or end_what_was_stored_since)(
                one, seconds=_share(give_up - clock(), not_in_turn[number:])
            )
        except Exception as exc:
            logger.warning(
                "A sign-in could not be deleted from this computer: %s", type(exc).__name__
            )
            continue
        if said is None:
            logger.warning(MAY_BE_LEFT, one.revoke_url)
        elif said == "revoked":
            logger.info(
                "Ended this computer's sign-in at %s, once the program that had its turn "
                "was done",
                one.revoke_url,
            )
        elif said == "deleted":
            logger.warning(
                "Deleted this computer's sign-in for %s, once the program that had its turn "
                "was done, which AutoGPT was not asked to end or gave no answer about",
                one.revoke_url,
            )


def _share(left: float, still_to_do: Sequence[object]) -> float:
    """What one sign-in gets of the time that is `left`, with those
    `still_to_do`, itself among them: an equal part. Given all of it, an
    address that did not answer (a deployment that is gone) used it up,
    and the sign-ins after it were deleted from this computer with their
    address never asked. What one does not use is the next one's."""
    return max(left, 0.0) / max(len(still_to_do), 1)


def _forget_state(own_folder: Path, states: Sequence[str]) -> None:
    """What the app kept for itself: what the tray last showed and, for
    each address it was started for (`states`, the names of their state
    folders), whether it was paused and whether computer use was on. An
    app installed again starts as a new one does. The logs, the config
    file and the audit log are elsewhere in the folder, and stay.

    Only those state folders. `state` holds one for every address of this
    account, whichever program made it: a daemon that `autogpt-shim start`
    runs from somewhere else, for another address, keeps its pause in its
    own, and would connect again at its next look if the pause went. The
    folder they are all in goes only where that leaves it empty."""
    for folder in (own_folder / "tray", *(own_folder / "state" / name for name in states)):
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            # Gone already, which is what was wanted.
            continue
        except OSError as exc:
            # Said, and the others still go: an app installed again would
            # otherwise start paused, or with computer use on, with nothing
            # to show why.
            logger.warning("%s could not be removed, and is left: %s", folder, exc)
    with contextlib.suppress(OSError):
        (own_folder / "state").rmdir()


__all__ = [
    "AFTER_INSTALL",
    "ALSO",
    "AFTER_UPDATE",
    "BEFORE_REMOVAL",
    "BEFORE_UPDATE",
    "FIRST_RUN_VARIABLE",
    "FIRST_START",
    "HOOK_SECONDS",
    "MAY_BE_LEFT",
    "RESTARTED_VARIABLE",
    "SIGN_INS",
    "SIGN_OUT_SECONDS",
    "STARTED",
    "UNREADABLE",
    "answer",
    "note_first_start",
    "note_started",
    "remember",
    "remembered",
    "remove_from_this_account",
    "sign_out",
    "started_before",
    "state_folders",
    "take_first_start",
    "take_restarted",
]
