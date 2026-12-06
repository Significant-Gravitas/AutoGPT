"""The app that an installer put in place keeps itself up to date.

On Windows the app is installed by Velopack's Setup
(scripts/pack_windows_setup.py), and Velopack is what replaces it with a
newer version: its package looks at a place that holds a release's files,
fetches the newer package and checks it against the size and the SHA-256
the release's feed gives, and its updater (Update.exe, beside the app)
swaps the app's folder and starts the app again. On a Mac the app is
packed by the same tool (scripts/pack_macos_app.py), and the updater is
inside the app (UpdateMac): it puts the newer app where the one that runs
is, in one step, and opens it. What is decided here is when, and what of
a feed is taken at all (unlike_ours):

- The app looks when it starts and about every LOOK_SECONDS after, at the
  newest platform release's files (RELEASES), or at the place the
  `update_source` setting names, which is for testing. A build that is for
  no release looks nowhere unless that setting says where.
- What it finds is fetched in the background, and put in place only when
  nothing is using this computer, which the daemon that has the connection
  says for itself (app.Tray._update_if_idle). Until then the menu says an
  update is ready, and a person can have it put in place at once.
- A version fetched and not yet put in place when the app last ended is
  put in place at the next start, before the daemon starts
  (Updates.begin), unless a daemon that something else started is running.
- Before a version is handed to the updater, nothing of the app but this
  program may still be running from the app's folder: the updater ends
  every program it finds there (Updates.put_in_place).
- A look and a version going in never wait for each other. A look can
  take as long as its fetch, and what is put in place while one is under
  way is put off instead, before the daemon is asked to stop
  (Updates.no_look_meanwhile). What is handed over is what Velopack says
  is fetched at that moment.
- Only ever a newer version, and only ever a whole package: a part-package
  made against the release before would be laid over whatever this
  computer has, with nothing to tell that it fits.
- Nothing that goes wrong is shown to a person. It is written to the tray
  program's log, and the next look tries again.

Where no installer put the app in place (the download unpacked by hand,
the Mac's app as the build alone makes it, a run from source, Linux)
there is none of this: `installed` gives None.

`Velopack` is the only part that calls Velopack, and `Updates` is tested
without it.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import random
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .. import packaged

logger = logging.getLogger(__name__)

# Where the newest platform release's files are: the address the install
# scripts take their downloads from. A release with no Windows files (a
# week whose build failed) answers 404 here, and the next look tries again.
RELEASES = "https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/"
# How long after the app starts it first looks, and how often after that: a
# few times a day, each look up to LOOK_JITTER_SECONDS early or late, so
# that the computers of a release don't all ask at the same minute.
FIRST_LOOK_SECONDS = 5.0
LOOK_SECONDS = 6 * 60 * 60.0
LOOK_JITTER_SECONDS = 30 * 60.0
# How long an update that could not be put in place waits before the app
# tries by itself again. The menu's entry stays meanwhile.
TRY_AGAIN_SECONDS = LOOK_SECONDS
# How long after the daemon said that this computer is in use the app asks
# it again.
ASK_AGAIN_SECONDS = 60.0
# How long the app waits, before it hands a version over, for its other
# programs to have ended (a daemon that was just stopped, and what that
# daemon had started).
ALONE_SECONDS = 15.0
# The longest a look or a fetch may take over the network. Velopack's own
# default is no limit, and a connection that stalled would hold every later
# look behind it.
FETCH_SECONDS = 30 * 60

# What Velopack knows the app by, and the feed it reads: the packers' own
# PACK_ID and CHANNEL (scripts/pack_windows_setup.py and
# scripts/pack_macos_app.py, which a build machine runs without this
# package; the tests hold each to this). One name on every OS, and a feed
# for each OS and processor, so that a release holds all of them side by
# side: `releases.win-x64.json`, `releases.osx-arm64.json`.
APP_ID = "AutoGPTLocalPC"
CHANNELS = {"win32": "win-x64", "darwin": "osx-arm64"}
# This system's, or None where no installer puts the app (Linux): there is
# no feed to read there, and nothing here reads one (`installed`).
CHANNEL = CHANNELS.get(sys.platform)
# What the Mac's updater is told to start the app with, after the app's own
# options, so that the app knows the updater started it. On Windows the
# updater says so in the app's environment (hooks.RESTARTED_VARIABLE). A
# Mac's updater sets the same variable for `open`, which starts the app,
# and macOS gives an app that is opened none of what the opener had.
RESTARTED_OPTION = "--after-update"
# Velopack's updater inside a Mac's app, beside the app's own programs.
MAC_UPDATER = "UpdateMac"
_SHA256 = re.compile(r"[0-9A-Fa-f]{64}")

# major.minor.patch, with what follows a `-` (and nothing of what follows a
# `+`, which orders nothing).
_VERSION = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z.-]+)?"
)


def _order(version: str) -> tuple[Any, ...] | None:
    """`version` as something that sorts the way versions do, or None for
    text that is not a version."""
    found = _VERSION.fullmatch(version)
    if found is None:
        return None
    # A version with nothing after it is above the same one with a `-`.
    early = [
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in (found[4].split(".") if found[4] else [])
    ]
    return (int(found[1]), int(found[2]), int(found[3]), 0 if early else 1, early)


def is_version(text: str) -> bool:
    """Whether `text` is a version, as Velopack writes one."""
    return _order(text) is not None


def package_name(version: str) -> str:
    """The file a release's whole package for `version` is, as the packer
    names it. On a system that has no installed app there is no such
    file, and asking for its name is a mistake of the caller's."""
    if CHANNEL is None:
        raise RuntimeError(f"No app is installed on {sys.platform}, so it has no package to name")
    return f"{APP_ID}-{version}-{CHANNEL}-full.nupkg"


def unlike_ours(entry: Any) -> str | None:
    """Why a feed's entry for a package is not one this app's own packer
    makes, or None for one that is.

    Looked at before anything is fetched, since Velopack takes each of
    these from the feed as it finds it: it asks for the file by whatever
    the name is, joined to the address the feed came from, and writes it
    under that name in the app's folder of packages, so a name that is an
    address of its own, or a path, takes the fetch or the file somewhere
    else. And with no SHA-256 given it holds the file to the feed's SHA-1
    alone. So: the file's name is exactly the one the packer gives this
    app's package of that version, which is a bare name; the SHA-256 is 64
    hex digits; and the size is above zero."""
    version, name = getattr(entry, "Version", None), getattr(entry, "FileName", None)
    if not isinstance(version, str) or not is_version(version):
        return f"its version is {_quoted(version)}"
    if name != package_name(version):
        return f"its file is named {_quoted(name)}, not {package_name(version)}"
    sha256 = getattr(entry, "SHA256", None)
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        return f"its SHA-256 is {_quoted(sha256)}, not 64 hex digits"
    size = getattr(entry, "Size", None)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return f"its size is {_quoted(size)}"
    return None


def _quoted(value: Any) -> str:
    """What a feed gave, for the log: on one line, and not at length."""
    shown = repr(value)
    return shown if len(shown) <= 120 else shown[:117] + "..."


def newer(version: str, than: str) -> bool:
    """Whether `version` is a later one than `than`. False when either is
    not a version: what can't be told to be newer is not put in place."""
    one, other = _order(version), _order(than)
    return one is not None and other is not None and one > other


@dataclass(frozen=True)
class Fetched:
    """A newer version whose package is on this computer, checked, and not
    put in place yet. `package` is Velopack's own word for it."""

    version: str
    package: Any = field(default=None, compare=False)


class Source(Protocol):
    """What Velopack does for an install (Velopack, below)."""

    def version(self) -> str:
        """The version that is installed."""

    def fetched(self) -> Fetched | None:
        """A newer version that was fetched and is not in place yet."""

    def look(self) -> Fetched | None:
        """Look for a newer version and fetch it: the one fetched, or None
        where the installed one is the newest there is."""

    def put_in_place(self, fetched: Fetched, arguments: Sequence[str]) -> None:
        """Hand `fetched` to the updater, which waits for this program to
        end, swaps the app's folder and starts the app with `arguments`."""


class Updates:
    """When the app looks, and whether a version it fetched may go in.

    `tick` runs on the thread that draws, once a second, and waits for
    nothing: a look is a thread of its own. `ready` is what the menu shows."""

    def __init__(
        self,
        source: Source,
        *,
        looks: bool = True,
        clock: Callable[[], float] = time.monotonic,
        jitter: Callable[[float, float], float] = random.uniform,
        in_a_thread: Callable[[Callable[[], None]], None] | None = None,
        others: Callable[[], Sequence[str]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._source = source
        self._looks = looks
        self._clock = clock
        self._jitter = jitter
        # The app's other programs that are running from its folder now,
        # each named for the log.
        self._others = others or (lambda: ())
        self._sleep = sleep
        self._in_a_thread = in_a_thread or _in_a_thread
        self._next_look = clock() + FIRST_LOOK_SECONDS
        # Held by a look for as long as it takes, and for a version that is
        # being put in place, from before the daemon is asked to stop
        # (no_look_meanwhile). Always taken without waiting: neither waits
        # for the other.
        self._looking = threading.Lock()
        # The thread that holds it for a version that is being put in place.
        self._putting: int | None = None
        # Not tried by the app itself before this, after a try that failed.
        self._not_before = 0.0
        self.ready: Fetched | None = None
        try:
            self.version: str | None = source.version()
        except Exception as exc:
            logger.warning("Could not read which version is installed: %s", exc)
            self.version = None

    def begin(
        self, arguments: Sequence[str], *, restarted: bool, daemon_runs: bool = False
    ) -> bool:
        """At the app's start, before the daemon's: put in place a version
        that was fetched before the app last ended. True when it was handed
        over, and the program is to end at once.

        Not when the updater started this program: then a version still
        waiting is one that did not go in a moment ago, and handing it over
        again would have the app start and end without end. It waits as
        any update does, and the app tries again after TRY_AGAIN_SECONDS.

        And not while a daemon runs for this computer's connection
        (`daemon_runs`), which something else started, since this program
        has started none yet: a chat may be using the computer through it.
        The version waits as any other does."""
        try:
            fetched = self._source.fetched()
        except Exception as exc:
            # Whether a version went in is then not known, and not said.
            logger.warning("Could not look at what was fetched: %s", exc)
            return False
        waiting = self._accepted(fetched)
        if waiting is None:
            if restarted and fetched is None:
                logger.info("Updated: this is version %s", self.version)
            return False
        self.ready = waiting
        if restarted:
            logger.warning(
                "Version %s is fetched and could not be put in place. Velopack's own log "
                "says why. The app tries again later.",
                waiting.version,
            )
            self._not_before = self._clock() + TRY_AGAIN_SECONDS
            return False
        if daemon_runs:
            logger.info(
                "Version %s is fetched. A connection that was not started from this app "
                "is running, so it is not put in place now.",
                waiting.version,
            )
            return False
        logger.info("Putting version %s in place, which was fetched earlier", waiting.version)
        return self.put_in_place(arguments)

    def tick(self) -> None:
        """Start a look when one is due. Not while a version is being put
        in place, or while the look before it is still under way: it is
        started once that is over."""
        if not self._looks or self._clock() < self._next_look or self._looking.locked():
            return
        early_or_late = self._jitter(-LOOK_JITTER_SECONDS, LOOK_JITTER_SECONDS)
        self._next_look = self._clock() + LOOK_SECONDS + early_or_late
        self._in_a_thread(self.look)

    def look(self) -> None:
        """Look for a newer version and fetch it. One look at a time: a
        fetch over a slow line can outlast the wait for the next."""
        if not self._looking.acquire(blocking=False):
            # A version began to be put in place between `tick`'s look at
            # the lock and this thread's start. `tick` had put the next
            # look about six hours off before it started this one, which
            # is not made: it is due still, and `tick` starts it once the
            # lock is free.
            self._next_look = self._clock()
            return
        try:
            found = self._accepted(self._safely(self._source.look, "look for an update"))
        finally:
            self._looking.release()
        # Said once the look is over: the app may put it in place the moment
        # it is ready, which it does only with no look under way.
        if found is not None and found != self.ready:
            logger.info(
                "Version %s is fetched. It is put in place when nothing is using this computer.",
                found.version,
            )
            self.ready = found

    @contextlib.contextmanager
    def no_look_meanwhile(self) -> Iterator[bool]:
        """For putting the version that is ready in place: whether that may
        begin now, and, where it may, no look starts until this is left.

        False while a look is under way, asked without waiting. A look
        holds Velopack for as long as its fetch takes, FETCH_SECONDS at the
        most, and a version put in place behind it would wait that long
        with the daemon already stopped: this computer disconnected for
        the whole of a download, and at its end a version handed over that
        the look has replaced. So the app asks here first, before it asks
        anything of the daemon, and puts the version off where the answer
        is no (put_off_for_a_look)."""
        if not self._looking.acquire(blocking=False):
            yield False
            return
        self._putting = threading.get_ident()
        try:
            yield True
        finally:
            self._putting = None
            self._looking.release()

    def put_off_for_a_look(self) -> None:
        """A look is under way, so the version that is ready is not put in
        place now. The app tries again as it does after the daemon said
        that this computer is in use."""
        ready = self.ready
        logger.info(
            "Version %s waits: the app is looking for a newer one right now",
            ready.version if ready is not None else None,
        )
        self.put_off(ASK_AGAIN_SECONDS)

    def due(self, idle: bool) -> bool:
        """Whether the app should put the version that is ready in place
        now, by itself."""
        return self.ready is not None and idle and self._clock() >= self._not_before

    def put_off(self, seconds: float) -> None:
        """Not tried by the app itself for `seconds`: the daemon said that
        this computer is in use, or a look is under way."""
        self._not_before = self._clock() + seconds

    def put_in_place(self, arguments: Sequence[str]) -> bool:
        """Hand the version that is ready to the updater. True when it took
        it: the program then ends, and the updater starts the app again
        with `arguments`. False when it didn't, which is written down, and
        the app goes on as it was.

        Not while another program of the app is running from the app's
        folder: the updater ends every program it finds there, whatever
        that program is in the middle of. They are waited for, for
        ALONE_SECONDS, and with one still there nothing is handed over.

        And not while a look is under way, which is never waited for: the
        version is put off (no_look_meanwhile). The app asks that before it
        stops the daemon, and holds looks off from then on; asked here
        again for a caller that didn't.

        What is handed over is what Velopack says is fetched now, asked
        after the wait for the other programs and not before: a look that
        fetched a later version has taken the package of the one before
        it away, and that one can no longer go in."""
        if self.ready is None:
            return False
        if self._putting == threading.get_ident():
            return self._hand_to_the_updater(arguments)
        with self.no_look_meanwhile() as free:
            if not free:
                self.put_off_for_a_look()
                return False
            return self._hand_to_the_updater(arguments)

    def _hand_to_the_updater(self, arguments: Sequence[str]) -> bool:
        """put_in_place, with no look under way and none to start."""
        ready = self.ready
        if ready is None:
            return False
        try:
            still = self._still_running()
            if still:
                raise RuntimeError(f"still running from the app's folder: {', '.join(still)}")
            fetched = self._accepted(self._source.fetched())
            if fetched is None:
                # Nothing to offer in the menu either, until a look finds it.
                self.ready = None
                raise RuntimeError("its package is no longer among what was fetched")
            if fetched != ready:
                logger.info(
                    "Version %s was fetched since, and is put in place and not %s",
                    fetched.version,
                    ready.version,
                )
            self.ready = ready = fetched
            self._source.put_in_place(ready, arguments)
        except Exception as exc:
            logger.warning("Version %s could not be put in place: %s", ready.version, exc)
            self._not_before = self._clock() + TRY_AGAIN_SECONDS
            return False
        return True

    def _still_running(self) -> list[str]:
        """The app's other programs that are still running from its folder
        once ALONE_SECONDS have been waited for them."""
        give_up = self._clock() + ALONE_SECONDS
        while True:
            still = list(self._others())
            if not still or self._clock() >= give_up:
                return still
            self._sleep(0.25)

    def _accepted(self, found: Fetched | None) -> Fetched | None:
        """`found` if it is a later version than the one installed: never
        an earlier one, whatever a source offers."""
        if found is None:
            return None
        if self.version is None or not newer(found.version, self.version):
            logger.warning(
                "Version %s is not newer than %s, so it is not put in place",
                found.version,
                self.version,
            )
            return None
        return found

    @staticmethod
    def _safely(work: Callable[[], Fetched | None], what: str) -> Fetched | None:
        """No network, a release with no files for Windows, a package that
        isn't the one its feed describes, a full disk, an update of
        Velopack's already under way: each is one line in the log."""
        try:
            return work()
        except Exception as exc:
            logger.warning("Could not %s: %s", what, exc)
            return None


def _in_a_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="looks-for-an-update", daemon=True).start()


class Velopack:
    """Source, by Velopack's package. Its calls are made one at a time
    (the package refuses a second one while a fetch is under way). A look
    has the turn for as long as its fetch takes, so a version is handed
    over only where the turn is free, and is never made to wait for it."""

    def __init__(self, package: Any, manager: Any) -> None:
        self._package = package
        self._manager = manager
        self._one_at_a_time = threading.Lock()

    def version(self) -> str:
        with self._one_at_a_time:
            return str(self._manager.get_current_version())

    def fetched(self) -> Fetched | None:
        with self._one_at_a_time:
            return self._fetched()

    def _fetched(self) -> Fetched | None:
        waiting = self._manager.get_update_pending_restart()
        return None if waiting is None else Fetched(str(waiting.Version), waiting)

    def look(self) -> Fetched | None:
        with self._one_at_a_time:
            found = self._manager.check_for_updates()
            if found is None:
                return None
            unlike = unlike_ours(found.TargetFullRelease)
            if unlike is not None:
                raise ValueError(
                    f"the feed's entry is not one this app's packer makes ({unlike}), "
                    "so nothing was fetched"
                )
            # The whole package, whatever else the feed lists: it is the one
            # Velopack checks against the feed's SHA-256.
            whole = self._package.UpdateInfo(found.TargetFullRelease, [], False, None)
            self._manager.download_updates(whole)
            return self._fetched()

    def put_in_place(self, fetched: Fetched, arguments: Sequence[str]) -> None:
        # Without waiting. Updates keeps a look and this apart already; a
        # caller that didn't is refused, not held for a fetch's length.
        if not self._one_at_a_time.acquire(blocking=False):
            raise RuntimeError("a look for a newer version is under way")
        try:
            # With no window of the updater's own.
            self._manager.wait_exit_then_apply_updates(
                fetched.package, True, True, started_again_with(arguments)
            )
        finally:
            self._one_at_a_time.release()


def started_again_with(arguments: Sequence[str], platform: str | None = None) -> list[str]:
    """What the updater starts the app with once the version is in: the
    options the app was started with, and on a Mac the word that says the
    updater started it (RESTARTED_OPTION), once."""
    again = [argument for argument in arguments if argument != RESTARTED_OPTION]
    if (platform or sys.platform) == "darwin":
        again.append(RESTARTED_OPTION)
    return again


def source_of(setting: str | None) -> str | None:
    """Where this app looks for a newer version: where the setting says, or
    for a build made for a release the newest platform release, or nowhere
    (a pull request's build, which a release must not replace unasked)."""
    if setting:
        return setting
    return RELEASES if packaged.release() else None


def installed(setting: str | None = None) -> Updates | None:
    """The updates of this app, where an installer put it in place: Setup
    on Windows, and on a Mac the app as scripts/pack_macos_app.py packed
    it, with Velopack's updater inside. None anywhere else: no look is
    made, and the menu has no entry for an update."""
    if not packaged.is_packaged():
        return None
    on_a_mac = sys.platform == "darwin"
    if sys.platform != "win32" and not (on_a_mac and packaged.in_a_mac_app()):
        return None
    try:
        package = importlib.import_module("velopack")
    except ImportError:
        return None
    where = source_of(setting)
    try:
        # A place to look is asked for even where the app looks nowhere.
        source: Any = where or ""
        if where and where.lower().startswith("https://"):
            source = package.HttpSource(where, package.HttpOptions([], FETCH_SECONDS * 1000))
        never_older = package.UpdateOptions(False, -1, None)
        manager = package.UpdateManager(source, never_older)
        # A download unpacked by hand, on Windows. Velopack calls every
        # Mac's app that: there the sign of an app it packed is that it
        # finds its updater and its note of the version inside, and it has
        # refused by now where it did not.
        if not on_a_mac and manager.get_is_portable():
            return None
    except Exception as exc:
        if _has_setups_updater():
            # Setup did install this app, and Velopack still could not be
            # set up for it: a call of ours that its package doesn't take,
            # say. That is no download unpacked by hand but an app that
            # will not be kept up to date, and is said as that.
            logger.warning(
                "Setup installed this app, and it is not kept up to date: Velopack could "
                "not be set up (%s: %s)",
                type(exc).__name__,
                exc,
            )
        else:
            # Velopack finds no install around this program: the download
            # unpacked by hand.
            logger.info("Not installed by Setup, so not kept up to date (%s)", exc)
        return None
    try:
        # What Velopack asks of an app at its start. It names the process
        # to Windows as the Start menu's entry does. A version that waits
        # is put in place by begin(), not here, where it would show the
        # updater's window.
        package.App().set_auto_apply_on_startup(False).run()
    except Exception as exc:
        logger.warning("Velopack's own start did not finish: %s", exc)
    logger.info(
        "Put in place by its installer. Looks for a newer version at: %s", where or "nowhere"
    )
    # The folder Setup installed the app into: besides the build's own
    # folder it holds the updater and the Start menu's starter, and the
    # updater ends every program that runs from it. On a Mac, the app
    # itself: the updater puts another one in its place, and a program
    # that still ran from it would run on from files that are gone.
    return Updates(
        Velopack(package, manager),
        looks=where is not None,
        others=_others_in(packaged.installed_in()),
    )


def _has_setups_updater() -> bool:
    """Whether the updater an installer puts with the app is there: the
    sign of an install that Velopack should have found. On Windows it is
    beside the app's folder, and on a Mac among the app's own programs."""
    if sys.platform == "darwin":
        return os.path.isfile(
            os.path.join(packaged.installed_in(), "Contents", "MacOS", MAC_UPDATER)
        )
    return os.path.isfile(os.path.join(packaged.installed_in(), "Update.exe"))


def _others_in(folder: str) -> Callable[[], Sequence[str]]:
    def others() -> Sequence[str]:
        if sys.platform == "darwin":
            from . import macos

            return macos.programs_running_from(folder, but=os.getpid())
        from . import windows

        return windows.programs_running_from(folder, but=os.getpid())

    return others


__all__ = [
    "ALONE_SECONDS",
    "APP_ID",
    "ASK_AGAIN_SECONDS",
    "CHANNEL",
    "CHANNELS",
    "FIRST_LOOK_SECONDS",
    "LOOK_JITTER_SECONDS",
    "LOOK_SECONDS",
    "MAC_UPDATER",
    "RELEASES",
    "RESTARTED_OPTION",
    "TRY_AGAIN_SECONDS",
    "Fetched",
    "Source",
    "Updates",
    "Velopack",
    "installed",
    "is_version",
    "newer",
    "package_name",
    "source_of",
    "started_again_with",
    "unlike_ours",
]
