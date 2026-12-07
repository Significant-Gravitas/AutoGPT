#!/usr/bin/env python3
"""Prove the Mac's installer that scripts/pack_macos_app.py made, on the
Mac that made it.

    python scripts/check_macos_install.py dist/AutoGPT-macos-arm64.zip \\
        --setup dist/mac-setup --pictures pictures

It does what a person's Mac does with the one file they downloaded, in
the account it runs as, and then what that Mac does in the weeks after:

- macOS's Installer installs the app for the account, with no
  administrator, into the account's Applications folder, and opens it:
  only once the Installer is done with it, so that macOS has no reason
  to ask "Installer.app would like to modify apps on your Mac". The
  check holds that order, and that macOS's privacy log has no word of
  such a question. The question itself can come up only on a Mac whose
  System Integrity Protection is on, which a build machine's is not.
  Every file of the installed app is the checked app's byte for byte, but
  for the two Velopack adds: its updater and its note of the version.
- The first start says that the app is here, in its window, and turns
  start at login on: the entry names the app where the Installer put it.
- A newer version that is fetched while that window is up waits until
  the window is answered. Meanwhile the menu offers it.
- Once the window is answered, with nothing using the Mac, the app
  updates itself: it ends, Velopack's updater puts the newer app where
  the old one was, in the same place, and opens it. The app that comes
  back is the newer version, knows that the updater started it, shows no
  first window again, and starts at login as before.
- The installer opened again over the app that runs has it quit first,
  and puts its own version in place, which then updates itself a second
  time with no window to wait for.
- Removal, which on a Mac is a start of the app's own that the check
  makes (tray/hooks.py), takes the entry that starts the app at login
  and the app's own folder with it. Its name with no version removes
  nothing. The app itself is then thrown away as a person throws it away.

The later version is made here, from the same app, under a version above
the one being checked that is no release's. It goes nowhere.

The install is a real one, in the account's own folders, where a
person's is: macOS opens an app with none of the environment of whoever
opened it, so what the app is to be told (where it keeps its own folder,
which platform, where it looks for a newer version, a keychain that
keeps nothing) is told to the account's session itself (`launchctl
setenv`), and taken back however the check ends, short of being killed
outright. So the check is run only on an account that doesn't have the
app, and removes what it installed whatever happens.

Each step is also a picture, as in scripts/check_macos_app.py.

macOS only, on Apple silicon.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import os
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from build_standalone import MAC_APP, RELEASE_TAG
from check_macos_app import (
    FIRST_WINDOW,
    LOGIN_AGENT,
    SIGNED_OUT_MENU,
    App,
    Pictures,
    around,
    first_window,
    not_now,
)
from check_standalone import NO_PLATFORM, expect, failures, read_json, until
from pack_macos_app import (
    COMPONENT,
    FEED,
    SETUP,
    UPDATER,
    VERSION_NOTE,
    package_name,
)
from pack_windows_setup import PACK_ID, version_of_no_release, version_of_release

# The menu's entry for a version that is fetched (UPDATE_READY in
# tray/model.py, which a test holds this to), and what the app's log says
# once the updater has started the newer version (tray/updates.py).
UPDATE_READY = "An update is ready: install now"
UPDATED = "Updated: this is version"
# The start that asks the app to take away what it set up on the account
# (BEFORE_REMOVAL in tray/hooks.py).
REMOVAL = "--veloapp-uninstall"
# What the account's session is told for the apps it opens, and what each
# is told: nothing of this account's own is then read or written but the
# app, its login entry, its log and what Velopack keeps of fetched
# packages, each of which is taken away at the end.
OWN = "AUTOGPT_SHIM_FALLBACK_DIR"
SOURCE = "AUTOGPT_SHIM_UPDATE_SOURCE"
PLATFORM = "AUTOGPT_SHIM_PLATFORM_URL"
KEYRING = "PYTHON_KEYRING_BACKEND"
# Where Velopack keeps what an installed app fetched (1.2.161: locator.rs).
FETCHED = Path("Library", "Caches", "velopack", PACK_ID)
# Where the tray program's log is (install.default_stdout_log's folder).
LOGS = Path("Library", "Logs", "autogpt-local-executor")
# Where Velopack's updater writes what it did (1.2.161: logging.rs): under
# the app's ID once it has found the app, and under its own name before.
UPDATER_LOGS = (
    Path("Library", "Logs", f"velopack_{PACK_ID}.log"),
    Path("Library", "Logs", "velopack.log"),
)
# What the folder of pictures says of itself.
TAKEN_BY = (
    "Taken by scripts/check_macos_install.py, with nobody at the machine: macOS's own "
    "Installer, and the app it installed in the machine's account, which is started for "
    "a platform nothing answers at and looks for a newer version in a folder the check made."
)
# macOS's log of its installs, and the line it writes when one has ended:
# after everything the Installer does to what it installed.
INSTALL_LOG = Path("/var/log/install.log")
END_OF_INSTALL = "PackageKit: ----- End install -----"
# What macOS's privacy log calls being asked whether a program may change
# other apps (App Management): the question "Installer.app would like to
# modify apps on your Mac" is that service's.
MODIFY_APPS = "kTCCServiceSystemPolicyAppBundles"
# How long the app has for each thing it does by itself.
PATIENCE = 180.0


def later_version(version: str, number: int) -> str:
    """A version above `version` that is no release's: the next patch,
    with what marks it as the check's."""
    found = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if found is None:
        raise SystemExit(f"{version} is no version to make a later one of")
    major, minor, patch = (int(part) for part in found.groups())
    return f"{major}.{minor}.{patch + 1}-check.{number}"


def files_of(app: Path) -> dict[str, str]:
    """Every file of an app, by its path inside the app, with its SHA-256:
    a link by where it points."""
    held = {}
    for path in sorted(app.rglob("*")):
        name = path.relative_to(app).as_posix()
        if path.is_symlink():
            held[name] = "-> " + os.readlink(path)
        elif path.is_file():
            held[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return held


# What Velopack adds to an app it packs: its updater among the app's
# programs, its note of the version among the app's resources, and a link
# to that note beside the updater.
ADDED = (UPDATER.as_posix(), VERSION_NOTE.as_posix())
ADDED_LINK = "Contents/MacOS/sq.version"


def unlike_the_app(checked: dict[str, str], installed: dict[str, str]) -> list[str]:
    """How an installed app differs from the app that was checked, but for
    what Velopack adds to an app it packs (ADDED)."""
    differences = [
        f"{name} is not the checked app's"
        for name in checked
        if installed.get(name) != checked[name]
    ]
    differences += [
        f"{name} is in no checked app"
        for name in installed
        if name not in checked and name not in (*ADDED, ADDED_LINK)
    ]
    differences += [f"{name} is missing" for name in ADDED if name not in installed]
    return differences


def version_noted(app: Path) -> str | None:
    """The version Velopack's note in an app says it is."""
    try:
        found = re.search(
            r"<version>([^<]+)</version>", (app / VERSION_NOTE).read_text(encoding="utf-8")
        )
    except OSError:
        return None
    return found[1] if found else None


# What the account's session is told with.
LAUNCHCTL = "/bin/launchctl"


def installs_ended(log: str) -> list[datetime.datetime]:
    """When macOS ended each install its log tells of, by the log's own
    times, which count in whole seconds and say their zone."""
    ended = []
    for line in log.splitlines():
        stamp = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)([+-]\d\d)(\d\d)?\s", line)
        if stamp is not None and END_OF_INSTALL in line:
            written = f"{stamp[1]}{stamp[2]}{stamp[3] or '00'}"
            ended.append(datetime.datetime.strptime(written, "%Y-%m-%d %H:%M:%S%z"))
    return ended


def began_at(lstart: str) -> datetime.datetime | None:
    """When a process began, from what `ps -o lstart=` says of it: in this
    computer's own time, to the second. None where it says nothing."""
    try:
        began = datetime.datetime.strptime(" ".join(lstart.split()), "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return None
    return began.astimezone()


def opened_once_done(
    log: str, began: datetime.datetime | None, since: datetime.datetime
) -> tuple[bool, str]:
    """Whether the app, whose program began at `began`, was opened only
    after macOS's Installer had ended the install it made since `since`,
    and what there is to say of it.

    An app that was opened is one macOS asks its person about before
    another program changes it, and the Installer is not done with the
    app when its scripts end. Opened by the installer's own script, the
    app made macOS ask "Installer.app would like to modify apps on your
    Mac" (SECRT-4000). Both clocks count in whole seconds, so the app is
    held to a later second than the install's end."""
    ended = [at for at in installs_ended(log) if at >= since]
    if not ended:
        return False, "macOS's log tells of no install that ended since the check began"
    if began is None:
        return False, "when the app's program began could not be told"
    said = f"the install ended at {ended[-1]:%H:%M:%S%z}, and the app began at {began:%H:%M:%S%z}"
    return began > ended[-1], said


def asked_to_modify_apps(log: str) -> list[str]:
    """The lines of macOS's privacy log in which it was asked whether a
    program may change other apps. Not those of a reset of that answer,
    which a person makes by hand (`tccutil`)."""
    return [
        line
        for line in log.splitlines()
        if MODIFY_APPS in line and "tccutil[" not in line and "TCCAccessReset" not in line
    ]


def privacy_log(since: datetime.datetime) -> str | None:
    """What macOS's privacy log says of changing apps since `since`. None
    where the log could not be read, with or without the administrator."""
    show = ["/usr/bin/log", "show", "--info", "--style", "compact"]
    show += ["--start", since.astimezone().strftime("%Y-%m-%d %H:%M:%S")]
    show += [
        "--predicate",
        f'subsystem == "com.apple.TCC" AND eventMessage CONTAINS "{MODIFY_APPS}"',
    ]
    for command in (show, ["/usr/bin/sudo", "-n", *show]):
        try:
            read = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if read.returncode == 0:
            return read.stdout
    return None


def now() -> datetime.datetime:
    """This moment, to the second, as the logs the check reads count it."""
    return datetime.datetime.now().astimezone().replace(microsecond=0)


class Session:
    """What the account's session tells the apps it opens, for as long as
    the check runs and not a moment longer: every app the account opens
    meanwhile is told the same, a keychain that keeps nothing among it. So
    each thing is taken back however the check ends: at its end, where its
    set-up fails part of the way, and where it is interrupted or told to
    end (end_as_one_interrupted)."""

    def __init__(self, told: dict[str, str]) -> None:
        self.told = dict(told)
        self._telling: list[str] = []

    def __enter__(self) -> Session:
        try:
            for name, value in self.told.items():
                # Noted before it is told: a telling that was cut short
                # may have been heard.
                self._telling.append(name)
                subprocess.run([LAUNCHCTL, "setenv", name, value], check=True)
        except BaseException:
            self.take_back()
            raise
        return self

    def take_back(self) -> None:
        """Take back each thing that was told, the last first. Whatever
        becomes of one, the others are still taken back, and a second
        call has nothing left to do."""
        while self._telling:
            name = self._telling.pop()
            with contextlib.suppress(OSError):
                subprocess.run([LAUNCHCTL, "unsetenv", name], check=False)

    def __exit__(self, *_exc: object) -> None:
        self.take_back()


def end_as_one_interrupted() -> None:
    """Have a check that is told to end (its job is cancelled, its
    terminal is closed) end as one that is interrupted at the keyboard
    does: with an exception, on whose way out everything the check set up
    is taken back, what it told the session and what it installed. A
    check that is killed outright has no way out: what it told the
    session then stays until the account logs out (`launchctl unsetenv`
    takes each back by hand)."""

    def ended(number: int, _frame: object) -> None:
        raise SystemExit(128 + number)

    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, ended)


def end_what_runs_from(app: Path | str) -> None:
    """Ask each process whose program is a file of the app to stop: told
    by that file's path as `ps` writes it, held to the app's letter for
    letter. A path is no pattern (scripts/pack_macos_app.py, PREINSTALL)."""
    listed = subprocess.run(
        ["/bin/ps", "-axo", "pid=,comm="],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    for line in listed.stdout.splitlines():
        number, _blank, program = line.strip().partition(" ")
        if number.isdigit() and program.strip().startswith(f"{app}/"):
            with contextlib.suppress(OSError):
                os.kill(int(number), signal.SIGTERM)


class Installed(App):
    """The installed app, which macOS opens: the check starts none of it
    as its own process, and knows the one that runs by what it writes."""

    def __init__(self, app: Path, scratch: Path, session: Session, work: Path) -> None:
        at_home = dict(os.environ, **session.told)
        super().__init__(app, scratch, at_home, work, own=Path(session.told[OWN]))
        self.env = at_home
        self.log = self.home / LOGS / "tray.log"
        self._read_to = 0

    def pid(self) -> int:
        pid = self.said().get("pid")
        return pid if isinstance(pid, int) else 0

    def version(self) -> str | None:
        version = self.said().get("version")
        return version if isinstance(version, str) else None

    def new_audit_log(self) -> None:
        """Take the connection's audit log away, where a Mac keeps it, so
        that the next connection starts a new one."""
        for log in (self.home / LOGS).glob("audit.log*"):
            log.unlink(missing_ok=True)

    def connections_said(self) -> list[dict[str, object]]:
        """The last word of each connection the app has kept, for a check
        that failed: what phase it is in, and why."""
        said = (read_json(path) for path in (self.own / "state").glob("*/status.json"))
        kept = ("phase", "reason", "problem", "pid", "written_at")
        return [{name: word.get(name) for name in kept if name in word} for word in said]

    def began(self) -> datetime.datetime | None:
        """When the app's program that runs now began."""
        said = subprocess.run(
            ["/bin/ps", "-o", "lstart=", "-p", str(self.pid())],
            stdin=subprocess.DEVNULL,
            env=dict(os.environ, LC_ALL="C"),
            capture_output=True,
            text=True,
            check=False,
        )
        return began_at(said.stdout)

    def open(self) -> None:
        """Open the app as a person does."""
        subprocess.run(["/usr/bin/open", str(self.app)], check=True)

    def runs(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def quits(self) -> bool:
        """Ask the app that runs to quit, and wait until it has."""
        pid = self.pid()
        asked = subprocess.run(
            [str(self.program), "--quit"], env=self.env, cwd=self.work, check=False, timeout=120
        )
        return asked.returncode == 0 and until(lambda: not pid or not self.runs(pid), 60)

    def logged(self, wanted: str, seconds: float = PATIENCE) -> str | None:
        """Wait for a line in the app's log that holds `wanted`, among
        what it wrote since this was last asked."""
        found: list[str] = []

        def there() -> bool:
            try:
                text = self.log.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return False
            new, self._read_to = text[self._read_to :], len(text)
            found.extend(line for line in new.splitlines() if wanted in line)
            return bool(found)

        return found[0] if until(there, seconds) else None


@contextlib.contextmanager
def a_new_audit_log_for_each_connection(app: Installed) -> Iterator[None]:
    """The check's keychain keeps nothing, the audit log's key among it,
    and a connection that finds a log signed with a key it can't get back
    says that a setting keeps AutoGPT from starting. The other checks give
    each connection a new log before they start the app. This one starts
    the app itself not once (macOS's Installer and the updater do), so for
    as long as it runs the log is taken away whenever the connection that
    last said anything of itself has ended: once for what it last said, so
    never the log of the connection after it."""
    done = threading.Event()

    def keep_taking() -> None:
        taken: set[tuple[object, object]] = set()
        while not done.wait(0.1):
            for path in (app.own / "state").glob("*/status.json"):
                said = read_json(path)
                pid, last = said.get("pid"), (said.get("pid"), said.get("written_at"))
                if isinstance(pid, int) and last not in taken and not app.runs(pid):
                    taken.add(last)
                    app.new_audit_log()

    taking = threading.Thread(target=keep_taking, name="new-audit-logs", daemon=True)
    taking.start()
    try:
        yield
    finally:
        done.set()
        taking.join(10)


def make_later(archive: Path, version: str, into: Path, work: Path) -> Path:
    """The same app packed as `version`, as a release's files in `into`."""
    packer = Path(__file__).resolve().parent / "pack_macos_app.py"
    subprocess.run(
        [sys.executable, str(packer), str(archive), "--out", str(into), "--work", str(work)]
        + ["--version", version],
        check=True,
    )
    return into


def check_the_installer_opens(setup: Path, pictures: Pictures) -> None:
    """The installer as macOS opens it for a person, before anything is
    installed: a picture of its first window, and nothing more. What it
    then does is asked of macOS's `installer` below, which does the same
    with nobody to click."""
    opened = subprocess.run(["/usr/bin/open", "-a", "Installer", str(setup)], check=False)
    up = opened.returncode == 0 and until(
        lambda: subprocess.run(
            ["/usr/bin/pgrep", "-x", "Installer"], capture_output=True, check=False
        ).returncode
        == 0,
        60,
    )
    if up:
        time.sleep(6)
        pictures.take("19-the-installer", "the installer, as macOS opens it")
    else:
        print("note  macOS's Installer did not open the file here: no picture of it", flush=True)
    subprocess.run(["/usr/bin/pkill", "-x", "Installer"], check=False)
    until(
        lambda: subprocess.run(
            ["/usr/bin/pgrep", "-x", "Installer"], capture_output=True, check=False
        ).returncode
        != 0,
        30,
    )


def check_install(
    app: Installed, setup: Path, checked: Path, version: str, pictures: Pictures
) -> None:
    """The Installer puts the app in the account's Applications folder and
    opens it, and the app's first start does what a first start does."""
    since = now()
    installed = subprocess.run(
        ["/usr/sbin/installer", "-pkg", str(setup), "-target", "CurrentUserHomeDirectory"],
        capture_output=True,
        text=True,
        check=False,
    )
    expect(
        installed.returncode == 0 and app.program.is_file(),
        f"macOS's Installer installs the app for this account, with no administrator, into "
        f"{app.app.parent} ({installed.returncode}: {(installed.stdout + installed.stderr)[-300:]!r})",
    )
    if not app.program.is_file():
        return
    differences = unlike_the_app(files_of(checked), files_of(app.app))
    expect(
        not differences,
        f"every file of the installed app is the checked app's, but for Velopack's updater and "
        f"its note of the version ({differences[:6]})",
    )
    expect(
        version_noted(app.app) == version,
        f"the installed app is version {version} ({version_noted(app.app)!r})",
    )
    expect(
        app.settles("Not signed in.", PATIENCE) and app.runs(app.pid()),
        f"the Installer opened the app, which runs from where it was installed "
        f"({app.said().get('tooltip')!r})",
    )
    check_opened_once_done(app, since, "the app")
    expect(
        app.version() == version,
        f"the app that runs knows it is installed, as version {version} ({app.version()!r})",
    )
    first_window(
        app,
        pictures,
        FIRST_WINDOW,
        "20-first-window-after-the-installer",
        "the first start of the app the installer put in place",
    )
    entry = app.home / LOGIN_AGENT
    held = plistlib.loads(entry.read_bytes()) if entry.is_file() else {}
    expect(
        until(lambda: app.row_said("Start at login") == (True, True), 30)
        and held.get("ProgramArguments") == [str(app.program)],
        f"its first start turned start at login on, for the app where the Installer put it "
        f"({held.get('ProgramArguments')})",
    )


def check_opened_once_done(app: Installed, since: datetime.datetime, what: str) -> None:
    """The order that keeps macOS from asking "Installer.app would like to
    modify apps on your Mac" (opened_once_done)."""
    try:
        log = INSTALL_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        log = ""
        print(f"note  macOS's install log could not be read: {exc}", flush=True)
    ok, said = opened_once_done(log, app.began(), since)
    expect(
        ok,
        f"{what} was opened only once macOS's Installer had ended the install, so that the "
        f"Installer changes nothing of an app that was opened ({said})",
    )


def check_nothing_asked_to_modify_apps(since: datetime.datetime) -> None:
    """macOS was not asked, while the check installed, updated and
    removed, whether a program may change other apps: neither as a
    question on the screen nor as one answered for the person."""
    protects = subprocess.run(
        ["/usr/bin/csrutil", "status"], capture_output=True, text=True, check=False
    ).stdout.strip()
    if "enabled" not in protects:
        print(
            "note  System Integrity Protection is off on this Mac "
            f"({protects!r}). macOS then asks nothing before an app is changed, so its "
            "question can't come up here: what this run holds is the order that causes it.",
            flush=True,
        )
    log = privacy_log(since)
    if log is None:
        print("note  macOS's privacy log could not be read here", flush=True)
        return
    asked = asked_to_modify_apps(log)
    expect(
        not asked,
        f"macOS was not asked whether anything may modify apps while the app was installed, "
        f"updated and removed ({asked[:3]})",
    )


def check_update(app: Installed, later: str, pictures: Pictures) -> None:
    """A newer version is fetched while the first window is up, waits for
    it, and goes in by itself once it is answered: the app comes back as
    the newer version, in the same place."""
    before, was = app.pid(), app.version()
    offered = until(lambda: UPDATE_READY in app.menu_said(), PATIENCE)
    expect(
        offered and app.pid() == before and "dialog" in app.said(),
        f"the newer version is fetched while the first window is up, and waits: the menu "
        f"offers it ({app.menu_said()})",
    )
    found = app.find_icon()
    if offered and found is not None:
        opened = app.open_menu()
        read = app.read_menu("menu, with an update ready")
        pictures.take(
            "21-menu-update-ready",
            "the menu once a newer version is fetched",
            around(found, wide=420, high=400),
        )
        app.close_menu(opened)
        names = [line[0] for line in read if line and line[0]]
        expect(
            UPDATE_READY in names,
            f"VoiceOver reads the menu's entry for the update ({names})",
        )
    entry = app.home / LOGIN_AGENT
    at_login = entry.read_bytes() if entry.is_file() else b""
    not_now(app)
    back = until(lambda: app.pid() not in (0, before) and app.version() == later, PATIENCE)
    expect(
        back,
        f"once the window is answered the app updates itself, and comes back as version "
        f"{later} (it was {was}; now {app.version()!r}, process {app.pid()}, was {before})",
    )
    expect(not app.runs(before), "the app that ran before the update has ended")
    expect(
        version_noted(app.app) == later and app.program.is_file(),
        f"the newer app is where the old one was ({version_noted(app.app)!r} in {app.app})",
    )
    expect(
        app.logged(UPDATED) is not None,
        "the app that came back knows that the updater started it, and says which version it "
        "is in its log",
    )
    expect(
        app.settles("Not signed in.", PATIENCE)
        and "dialog" not in app.said()
        and app.window() == [],
        f"it shows no first window again ({app.said().get('dialog')}, {app.window()})",
    )
    expect(
        app.menu_said() == SIGNED_OUT_MENU,
        f"its menu offers no update any more ({app.menu_said()})",
    )
    expect(
        entry.is_file() and entry.read_bytes() == at_login,
        "the entry that starts it at login is as it was: the app is where it was",
    )
    # Once it is done starting: its switches can't be chosen before.
    app.rows_settle({"Computer use": (True, True), "Commands": (True, True)})
    found = app.find_icon()
    if found is not None:
        opened = app.open_menu()
        app.read_menu("menu, after the update")
        pictures.take(
            "22-menu-after-the-update",
            "the menu of the app that came back after it updated itself",
            around(found, wide=420, high=360),
        )
        app.close_menu(opened)


def check_a_second_install(app: Installed, setup: Path, later: str) -> None:
    """The installer opened again, over the app that runs: for a repair,
    or because a person downloaded it a second time. The app that runs is
    made to quit, the installer's version takes its place and is opened,
    and what the earlier install had fetched is gone. It is an earlier
    version than the one that ran, so it then updates itself a second
    time, by itself, with no window to wait for."""
    entry = app.home / LOGIN_AGENT
    before, at_login = app.pid(), entry.read_bytes() if entry.is_file() else b""
    expect(
        any((app.home / FETCHED).rglob("*.nupkg")),
        f"the version the app fetched is kept outside the app, in {app.home / FETCHED}",
    )
    since = now()
    installed = subprocess.run(
        ["/usr/sbin/installer", "-pkg", str(setup), "-target", "CurrentUserHomeDirectory"],
        capture_output=True,
        text=True,
        check=False,
    )
    expect(
        installed.returncode == 0 and until(lambda: not app.runs(before), 60),
        f"the installer, opened again, has the app that runs quit and installs over it "
        f"({installed.returncode}: {(installed.stdout + installed.stderr)[-300:]!r})",
    )
    # The app the installer opened, before it updates itself and is another.
    if until(lambda: app.pid() not in (0, before) and app.runs(app.pid()), PATIENCE):
        check_opened_once_done(app, since, "the app it then opened")
    back = until(lambda: app.pid() not in (0, before) and app.version() == later, PATIENCE)
    expect(
        back and app.logged(UPDATED) is not None,
        f"the app it opened was the installer's version again, and updated itself a second "
        f"time, to {later} (now {app.version()!r}, process {app.pid()}, was {before})",
    )
    expect(
        app.settles("Not signed in.", PATIENCE)
        and "dialog" not in app.said()
        and app.window() == [],
        f"no start after the first shows the first window ({app.said().get('dialog')}, "
        f"{app.window()}, {app.said().get('tooltip')!r}, {app.connections_said()})",
    )
    expect(
        entry.is_file() and entry.read_bytes() == at_login,
        "the entry that starts it at login is as it was",
    )


def check_removal(app: Installed, version: str) -> None:
    """What the app set up on the account goes when the app is asked to
    remove it, and only then."""
    entry = app.home / LOGIN_AGENT
    expect(app.quits(), "the app quits when asked")
    expect(
        (app.home / FETCHED).is_dir(),
        f"the version it fetched is kept outside the app, in {app.home / FETCHED}",
    )
    alone = subprocess.run(
        [str(app.program), REMOVAL], env=app.env, cwd=app.work, check=False, timeout=120
    )
    expect(
        alone.returncode != 0 and entry.is_file() and (app.own / "tray").is_dir(),
        f"the removal's name with no version removes nothing (it ended with {alone.returncode})",
    )
    removed = subprocess.run(
        [str(app.program), REMOVAL, version], env=app.env, cwd=app.work, check=False, timeout=180
    )
    expect(
        removed.returncode == 0 and not entry.exists(),
        f"removal takes the entry that started the app at login (it ended with "
        f"{removed.returncode}; entry there: {entry.exists()})",
    )
    expect(
        not (app.own / "tray").exists(),
        f"and what the app kept for itself ({sorted(p.name for p in app.own.glob('*'))})",
    )
    expect(
        not (app.home / FETCHED).exists(),
        f"and the versions it had fetched ({app.home / FETCHED})",
    )
    shutil.rmtree(app.app)
    expect(
        until(lambda: app.left_running() == [], 30),
        f"nothing of the app is left running ({app.left_running()})",
    )


def say_the_logs(home: Path) -> None:
    """The end of what the app and its connection wrote, for a run where a
    check failed: the logs themselves are taken away with the install."""
    logs = home / LOGS
    for log in (logs / "tray.log", logs / "shim.err.log", logs / "shim.out.log"):
        try:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        print(f"\nnote  the end of {log}:", flush=True)
        for line in lines[-60:]:
            print(f"note    {line[:400]}", flush=True)


@contextlib.contextmanager
def as_it_was(home: Path) -> Iterator[None]:
    """Leave the account as it was found: what the check installs is taken
    away whatever happens, and a folder it made is taken away if nothing
    else is in it."""
    applications, logs = home / "Applications", home / LOGS
    had_applications, had_logs = applications.exists(), logs.exists()
    # Where an app keeps its own folder when it is told no other: the
    # installer asks an app that runs to quit, with no word of the check's.
    own, had_own = home / ".autogpt-local-executor", (home / ".autogpt-local-executor").exists()
    updaters = [home / log for log in UPDATER_LOGS if not (home / log).exists()]
    try:
        yield
    finally:
        for process in ("Installer",):
            subprocess.run(["/usr/bin/pkill", "-x", process], check=False)
        end_what_runs_from(applications / MAC_APP)
        shutil.rmtree(applications / MAC_APP, ignore_errors=True)
        (home / LOGIN_AGENT).unlink(missing_ok=True)
        shutil.rmtree(home / FETCHED, ignore_errors=True)
        # What macOS's Installer noted of the install, for this account.
        subprocess.run(
            ["/usr/sbin/pkgutil", "--volume", str(home), "--forget", COMPONENT],
            capture_output=True,
            check=False,
        )
        for log in updaters:
            log.unlink(missing_ok=True)
        if not had_logs:
            shutil.rmtree(logs, ignore_errors=True)
        if not had_own:
            shutil.rmtree(own, ignore_errors=True)
        if not had_applications:
            with contextlib.suppress(OSError):
                applications.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help="the checked app, AutoGPT-macos-arm64.zip")
    parser.add_argument("--setup", type=Path, required=True, help="what pack_macos_app.py made")
    parser.add_argument("--release", metavar="TAG")
    parser.add_argument("--build-number", type=int, default=0, metavar="N")
    parser.add_argument(
        "--pictures", type=Path, metavar="FOLDER", help="where the pictures of the app go"
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("The Mac's installer is checked on a Mac.")
    if args.release is not None and not RELEASE_TAG.fullmatch(args.release):
        parser.error(f"{args.release!r} is not a release's tag as a build records one")
    version = (
        version_of_release(args.release)
        if args.release is not None
        else version_of_no_release(args.build_number)
    )
    setup_folder: Path = args.setup.resolve()
    setup, package, feed = (
        setup_folder / SETUP,
        setup_folder / package_name(version),
        setup_folder / FEED,
    )
    for made in (setup, package, feed):
        expect(made.is_file(), f"the packer made {made.name}")
    listed = [
        entry.get("FileName")
        for entry in read_json(feed).get("Assets", [])
        if isinstance(entry, dict)
    ]
    expect(
        listed == [package.name],
        f"the feed names the one package of this version, and nothing else ({listed})",
    )
    home = Path.home()
    installed_at = home / "Applications" / MAC_APP
    for there in (installed_at, home / LOGIN_AGENT, home / FETCHED):
        if there.exists():
            raise SystemExit(
                f"{there} is there already. This check installs the app for real, and is run "
                "only on an account that doesn't have it."
            )
    # From here on the check sets things up on the account.
    end_as_one_interrupted()
    pictures = Pictures(args.pictures.resolve() if args.pictures else None, TAKEN_BY)
    scratch = Path(tempfile.mkdtemp(prefix="autogpt-install-check-")).resolve()
    try:
        checked = scratch / "checked"
        checked.mkdir()
        subprocess.run(
            ["/usr/bin/ditto", "-x", "-k", str(args.archive.resolve()), str(checked)], check=True
        )
        later = later_version(version, 1)
        releases = make_later(
            args.archive.resolve(), later, scratch / "a-release", scratch / "pack"
        )
        work = scratch / "work"
        work.mkdir()
        told = {
            OWN: str(scratch / "own"),
            SOURCE: str(releases),
            PLATFORM: NO_PLATFORM,
            KEYRING: "keyring.backends.null.Keyring",
        }
        began = now()
        with as_it_was(home), Session(told) as session:
            app = Installed(installed_at, scratch, session, work)
            check_the_installer_opens(setup, pictures)
            with a_new_audit_log_for_each_connection(app):
                check_install(app, setup, checked / MAC_APP, version, pictures)
                if app.program.is_file() and app.pid():
                    check_update(app, later, pictures)
                    check_a_second_install(app, setup, later)
                    check_removal(app, later)
                check_nothing_asked_to_modify_apps(began)
            if failures:
                say_the_logs(home)
    finally:
        pictures.close()
        shutil.rmtree(scratch, ignore_errors=True)
    if failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))
    print(f"\n{setup.name}: every check passed")


if __name__ == "__main__":
    main()
