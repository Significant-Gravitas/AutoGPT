#!/usr/bin/env python3
"""Prove the Windows Setup that scripts/pack_windows_setup.py made, on the
Windows machine that made it.

    python scripts/check_windows_setup.py dist/autogpt-shim-windows-x86_64.zip --setup dist/setup

It opens Setup as a person's download would be opened, in the account it
runs as, and then does what a person's computer does over the weeks after:

- Setup, run with `--silent`, installs for the account with no
  administrator. Every file of the build is then in the install byte for
  byte, cua-driver's programs still carry their maker's signature, the app
  is in Windows' list of installed apps and in the Start menu, and nothing
  is on the desktop.
- The first start says that the app is here (one dialog, which is read and
  answered here without a mouse) and turns start at login on. A later
  start says nothing.
- A look for a newer version that can't succeed is one line in the app's
  log and nothing a person sees: no network, a release with no Windows
  files, a package that is not the one its feed describes, a package that
  can't be written, an update of Velopack's already under way.
- The app updates itself from a folder laid out as a release on GitHub is:
  from one version to the next while nothing is using the computer, with
  its pause and its start-at-login entry as they were; when it is two
  releases behind; held back while a chat is using the computer, and put
  in place once it isn't, with `autogpt-shim.exe` open from the install
  meanwhile; and at its next start, for a version that was fetched before
  the app ended.
- Windows' own way of removing the app leaves no folder, no entry in the
  list of installed apps or in the Start menu, no start-at-login entry and
  no process.

All the while no console window may appear, and no window of the app's or
of Velopack's but the first start's dialog.

The later versions are made here, from the same build with one file added
that says which it is, under versions that are above the one being checked
and are no release's (`<next patch>-check.<n>`). They go nowhere.

A chat using the computer is stood in for by what a daemon says of itself
(autogpt_local_executor/local_state.py): this script holds the daemon's
lock and writes the state a busy daemon writes, as one started from a
terminal would.

The install is a real one, in the account's own profile and registry,
where a person's is. So the check is run only on an account that doesn't
have the app, and removes what it installed whatever happens. The app's
own folders (its state, its logs, its config) are in a folder of the
check's.

Windows only.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import check_standalone as build_check
import pack_windows_setup as pack
from build_standalone import NAME, RELEASE_TAG, ROOT, TRAY
from check_standalone import (
    NO_PLATFORM,
    RUN_ENTRY,
    console_windows,
    ends,
    expect,
    failures,
    hostile_environment,
    read_json,
    run,
    sha256,
    starts_at_login,
    unpack,
    until,
)

# Where Windows keeps its list of installed apps for an account.
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall" + "\\" + pack.PACK_ID
# The file Velopack keeps in an install that says which version it is.
MANIFEST = "sq.version"
# A dialog, as Windows names the kind of window, and the message that
# presses a task dialog's button (TDM_CLICK_BUTTON).
DIALOG = "#32770"
CLICK_BUTTON = 0x0400 + 102
# The numbers the first start's dialog gives its two buttons
# (FIRST_BUTTON_ID in autogpt_local_executor/tray/windows.py).
SIGN_IN_BUTTON, NOT_NOW_BUTTON = 100, 101
# What the tray program's menu holds, as its own folder says it.
UPDATE_ENTRY = "An update is ready: install now"
# A release that this repository will never have: its files answer 404, as
# a release's do whose Windows build failed.
NO_SUCH_RELEASE = (
    "https://github.com/Significant-Gravitas/AutoGPT/releases/download/"
    "no-such-release-for-the-setup-check/"
)
# Nothing listens here: a computer with no network.
NO_NETWORK = "https://127.0.0.1:9/"
# How long anything is waited for before the check says it never came.
PATIENCE = 120.0


def local_app_data() -> Path:
    return Path(os.environ["LOCALAPPDATA"])


def install_root() -> Path:
    """Where Setup installs the app: Velopack takes no other place."""
    return local_app_data() / pack.PACK_ID


def velopack_log() -> Path:
    """Velopack's own log of what Setup and the updater did."""
    return local_app_data() / "velopack" / f"velopack_{pack.PACK_ID}.log"


def start_menu_entry() -> Path:
    return (
        Path(os.environ["APPDATA"])
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / f"{pack.TITLE}.lnk"
    )


def desktop_entries() -> list[Path]:
    desktops = [Path(os.environ["USERPROFILE"]) / "Desktop"]
    desktops.append(Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "Desktop")
    return [entry for desktop in desktops for entry in desktop.glob(f"{pack.TITLE}*.lnk")]


def listed() -> dict[str, str]:
    """The app's entry in Windows' list of installed apps, or nothing."""
    import winreg

    held: dict[str, str] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            for index in range(64):
                try:
                    name, value, _kind = winreg.EnumValue(key, index)
                except OSError:
                    break
                held[name] = str(value)
    except OSError:
        return {}
    return held


def set_starts_at_login(value: str | None) -> None:
    """Put the account's entry back as the check found it."""
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, build_check.RUN_KEY) as key:
        if value is None:
            with contextlib.suppress(OSError):
                winreg.DeleteValue(key, RUN_ENTRY)
        else:
            winreg.SetValueEx(key, RUN_ENTRY, 0, winreg.REG_SZ, value)


def installed_version(root: Path) -> str | None:
    """The version of the app in `root`, as Velopack keeps it."""
    try:
        text = (root / "current" / MANIFEST).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = re.search(r"<version>([^<]+)</version>", text)
    return found.group(1) if found else None


def later_version(version: str, number: int) -> str:
    """A version above `version` that is no release's: the next patch, as
    the check's own build number `number`."""
    major, minor, patch = (int(part) for part in version.split("-")[0].split(".")[:3])
    return f"{major}.{minor}.{patch + 1}-check.{number}"


def files_of(folder: Path) -> dict[str, str]:
    """Every file under `folder`, by its path, with its SHA-256."""
    return {
        path.relative_to(folder).as_posix(): sha256(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def differences(build: dict[str, str], installed: dict[str, str]) -> list[str]:
    """How the install differs from the build: files missing, files that
    are not the build's bytes, and files the build doesn't have, but for
    Velopack's own note of the version."""
    found = [f"{path} is missing" for path in sorted(build.keys() - installed.keys())]
    found += [
        f"{path} is not the build's"
        for path in sorted(build.keys() & installed.keys())
        if build[path] != installed[path]
    ]
    found += [f"{path} was added" for path in sorted(installed.keys() - build.keys() - {MANIFEST})]
    return found


# ── The windows on this desktop ──────────────────────────────────────────────

_user32 = ctypes.WinDLL("user32", use_last_error=True) if sys.platform == "win32" else None
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None


def program_of(pid: int) -> str:
    """The file process `pid` runs, or nothing where that can't be asked."""
    assert _kernel32 is not None
    _kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = _kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return ""
    try:
        size = ctypes.c_ulong(32768)
        name = ctypes.create_unicode_buffer(size.value)
        asked = _kernel32.QueryFullProcessImageNameW(
            ctypes.c_void_p(handle), 0, name, ctypes.byref(size)
        )
        return name.value if asked else ""
    finally:
        _kernel32.CloseHandle(ctypes.c_void_p(handle))


def visible_windows() -> dict[int, tuple[int, str, str]]:
    """Every window there is to see on this desktop, by its handle: the
    process it belongs to, the kind of window it is and its title."""
    assert _user32 is not None
    found: dict[int, tuple[int, str, str]] = {}

    def look(window: int, _unused: int) -> bool:
        if not _user32.IsWindowVisible(ctypes.c_void_p(window)):
            return True
        kind = ctypes.create_unicode_buffer(256)
        _user32.GetClassNameW(ctypes.c_void_p(window), kind, 256)
        title = ctypes.create_unicode_buffer(256)
        _user32.GetWindowTextW(ctypes.c_void_p(window), title, 256)
        pid = ctypes.c_ulong()
        _user32.GetWindowThreadProcessId(ctypes.c_void_p(window), ctypes.byref(pid))
        found[window] = (int(pid.value), kind.value, title.value)
        return True

    each = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    if not _user32.EnumWindows(each(look), None):
        # No answer, which must not read as "none".
        raise ctypes.WinError(ctypes.get_last_error())
    return found


def dialogs_of(pid: int) -> list[int]:
    """The dialogs process `pid` is showing."""
    return [
        window
        for window, (owner, kind, _title) in visible_windows().items()
        if owner == pid and kind == DIALOG
    ]


def press(window: int, button: int) -> None:
    """Press a task dialog's button, as a click on it does."""
    assert _user32 is not None
    _user32.PostMessageW(ctypes.c_void_p(window), CLICK_BUTTON, button, 0)


class Watch:
    """Looks at the desktop several times a second for as long as the check
    runs, and keeps what appeared: every console window, and every window
    of a program of the app's or of Setup's. `allowed` holds the processes
    whose windows are meant to be there."""

    def __init__(self, ours: Callable[[str], bool]) -> None:
        self._ours = ours
        self._known = set(visible_windows())
        self._consoles_before = set(console_windows())
        self.consoles: dict[int, str] = {}
        self.windows: dict[int, tuple[int, str, str, str]] = {}
        self.allowed: set[int] = set()
        # What kept it from looking, if anything did: it then proves nothing.
        self.failed: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="watches-the-desktop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.wait(0.2):
                self.look()
            # Once more, for what came between the last look and the end.
            self.look()
        except Exception as exc:
            self.failed = exc

    def look(self) -> None:
        for window, kind in console_windows().items():
            if window not in self._consoles_before:
                self.consoles[window] = kind
        for window, (pid, kind, title) in visible_windows().items():
            if window in self._known:
                continue
            self._known.add(window)
            program = program_of(pid)
            if self._ours(program):
                self.windows[window] = (pid, kind, title, Path(program).name)

    def unexpected(self) -> list[str]:
        """The windows of the app's that nothing in the check accounts for."""
        return sorted(
            f"{program}: {kind} {title!r}"
            for pid, kind, title, program in self.windows.values()
            if pid not in self.allowed
        )

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(15)


# ── The app, started and asked without a mouse ───────────────────────────────


class App:
    """The installed app, in the check's own folders."""

    def __init__(self, root: Path, env: dict[str, str], scratch: Path, watch: Watch) -> None:
        self.root = root
        self.current = root / "current"
        self.tray = self.current / f"{TRAY}.exe"
        self.shim = self.current / f"{NAME}.exe"
        self.env = env
        self.own = scratch / "own"
        self.says = self.own / "tray" / "status.json"
        self.logs = Path(env["LOCALAPPDATA"]) / "autogpt-local-executor" / "logs"
        self.work = scratch / "work"
        # A place to look that holds no release: where the app is started
        # with nothing to find. (Left to itself, a build made for a release
        # would look at the newest release on GitHub, whatever that is on
        # the day the check runs.)
        self.nowhere = scratch / "a-release-with-no-files"
        self.nowhere.mkdir()
        self.watch = watch
        self.platform = ["--platform-url", NO_PLATFORM]
        self._read_to = 0

    def environment(self, source: str | None) -> dict[str, str]:
        return dict(self.env, AUTOGPT_SHIM_UPDATE_SOURCE=source or str(self.nowhere))

    def new_audit_log(self) -> None:
        """Take the daemon's audit log away, so that the next daemon
        starts a new one. The check's keyring keeps nothing, the audit
        log's key among it: a daemon that found a log signed with a key
        it can't get back would stop, and the tray would say that a
        setting keeps AutoGPT from starting."""
        with contextlib.suppress(OSError):
            (self.logs / "audit.log").unlink()

    def start(self, source: str | None) -> subprocess.Popen[bytes]:
        """Start the tray program as a person's sign-in starts it, looking
        for updates at `source`."""
        self.new_audit_log()
        return subprocess.Popen(
            [str(self.tray), *self.platform],
            env=self.environment(source),
            cwd=self.work,
            stdin=subprocess.DEVNULL,
        )

    def said(self) -> dict[str, Any]:
        return read_json(self.says)

    def menu(self) -> list[str]:
        return [str(row.get("label")) for row in self.said().get("menu", [])]

    def pid(self) -> int | None:
        pid = self.said().get("pid")
        return pid if isinstance(pid, int) else None

    def settled(self, pid: int | None = None) -> bool:
        """Wait until a tray program (process `pid`, where that is known)
        has started, run the daemon and said what that found."""

        def there() -> bool:
            said = self.said()
            mine = pid is None or said.get("pid") == pid
            return mine and "Not signed in." in str(said.get("tooltip"))

        return until(there, PATIENCE)

    def quit(self) -> bool:
        """Ask the tray program that runs to quit, and wait until nothing
        of the app runs."""
        asked = ends([str(self.tray), "--quit"], env=self.env, cwd=self.work, seconds=90)
        return asked == 0 and self.nothing_runs()

    def running(self) -> list[str] | None:
        """The programs of the install that are running, or None when
        Windows couldn't be asked. (Asked from a folder that is still
        there once the install is gone, and with no console window, which
        the check would take for the app's.)"""
        quoted = str(self.root).replace("'", "''")
        asked = run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
                f"$_.ExecutablePath.StartsWith('{quoted}\\', 'OrdinalIgnoreCase') }} | "
                'ForEach-Object { "$($_.Name) $($_.ProcessId)" }',
            ],
            env=dict(os.environ),
            cwd=self.work,
            no_window=True,
        )
        if asked.returncode != 0:
            print(f"note  the running programs could not be listed: {asked.stderr[-300:]!r}")
            return None
        return sorted(line.strip() for line in asked.stdout.splitlines() if line.strip())

    def nothing_runs(self, seconds: float = 30) -> bool:
        return until(lambda: self.running() == [], seconds)

    def new_log_lines(self) -> list[str]:
        """What the tray program wrote to its log since this was last
        asked."""
        try:
            text = (self.logs / "tray.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        new, self._read_to = text[self._read_to :], len(text)
        return new.splitlines()

    def logged(self, wanted: str, seconds: float = PATIENCE) -> str | None:
        """Wait for a line in the log that holds `wanted`, and return it."""
        found: list[str] = []

        def there() -> bool:
            found.extend(line for line in self.new_log_lines() if wanted in line)
            return bool(found)

        return found[0] if until(there, seconds) else None

    def state_folder(self) -> Path | None:
        """The folder the daemon for the check's platform keeps its state
        in, which the first start made."""
        folders = sorted(path for path in (self.own / "state").glob("*") if path.is_dir())
        return folders[0] if len(folders) == 1 else None

    def shim_command(self, *command: str) -> subprocess.CompletedProcess[str]:
        return run(
            [str(self.shim), *self.platform, *command], env=self.env, cwd=self.work, no_window=True
        )


class InUse:
    """Stands in for a chat using this computer: holds the lock a daemon
    holds, and writes the state a daemon writes, twice a second, as one
    that is connected and has a request under way. `free()` says the
    request ended and none has come for a long while."""

    def __init__(self, folder: Path) -> None:
        import msvcrt

        self.folder = folder
        self._busy = True
        self._lock = open(folder / "lock", "r+b")  # noqa: SIM115  (held until stop)
        self._lock.seek(0)
        msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
        self._stop = threading.Event()
        self._write()
        self._thread = threading.Thread(target=self._run, name="says-in-use", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            self._write()

    def _write(self) -> None:
        now = time.time()
        held = {
            "v": 1,
            "pid": os.getpid(),
            "written_at": now,
            "busy": self._busy,
            "phase": "connected",
            "since": now - 600,
            "why": None,
            "signed_in": True,
            "computer_use": False,
            "last_work_at": None,
        }
        temp = self.folder / f"status.json.check-{os.getpid()}"
        temp.write_bytes(json.dumps(held).encode("utf-8"))
        for _try in range(10):
            try:
                os.replace(temp, self.folder / "status.json")
                return
            except PermissionError:
                # The tray program is reading it this instant.
                time.sleep(0.02)

    def free(self) -> None:
        self._busy = False
        self._write()

    def stop(self) -> None:
        import msvcrt

        self._stop.set()
        self._thread.join(5)
        with contextlib.suppress(OSError):
            (self.folder / "status.json").unlink()
        with contextlib.suppress(OSError):
            self._lock.seek(0)
            msvcrt.locking(self._lock.fileno(), msvcrt.LK_UNLCK, 1)
        self._lock.close()


@contextlib.contextmanager
def held_alone(file: Path) -> Iterator[None]:
    """Hold `file` open with nothing else allowed to open it, as Velopack
    holds its lock while an update of its own is under way."""
    assert _kernel32 is not None
    _kernel32.CreateFileW.restype = ctypes.c_void_p
    generic_read_write, open_always, invalid = 0xC0000000, 4, ctypes.c_void_p(-1).value
    file.parent.mkdir(parents=True, exist_ok=True)
    handle = _kernel32.CreateFileW(str(file), generic_read_write, 0, None, open_always, 0, None)
    if handle in (None, invalid):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        _kernel32.CloseHandle(ctypes.c_void_p(handle))


# ── The versions the app updates to ──────────────────────────────────────────


class Releases:
    """Later versions of the same build, each packed as a release's files
    are: a folder that holds that version's package and feed, and no other
    version's."""

    def __init__(self, build: Path, version: str, vpk: Path, scratch: Path) -> None:
        self._build, self._version, self._vpk = build, version, vpk
        self._scratch = scratch / "releases"
        self.folders: dict[int, Path] = {}
        self.feeds: dict[int, Path] = {}

    def version(self, number: int) -> str:
        return later_version(self._version, number)

    def make(self, number: int) -> Path:
        """The folder of release `number`'s files."""
        folder = self._scratch / f"build-{number}" / NAME
        shutil.copytree(self._build, folder)
        # What tells this version's files from another's.
        (folder / "_internal" / "check-version.txt").write_text(f"{number}\n", encoding="ascii")
        feed = self._scratch / f"release-{number}"
        pack.pack(self._vpk, folder, self.version(number), feed)
        self.folders[number], self.feeds[number] = folder, feed
        return feed

    def with_a_package_that_is_not_the_feeds(self, number: int) -> Path:
        """A copy of release `number`'s files in which the package has the
        size its feed gives and other bytes."""
        copy = self._scratch / f"release-{number}-changed"
        shutil.copytree(self.feeds[number], copy)
        package = copy / pack.package_name(self.version(number))
        with package.open("r+b") as file:
            file.seek(package.stat().st_size // 2)
            byte = file.read(1)
            file.seek(-1, os.SEEK_CUR)
            file.write(bytes([byte[0] ^ 0xFF]))
        return copy


# ── The check ────────────────────────────────────────────────────────────────


def check_install(
    setup: Path, app: App, build: Path, version: str, target: str, at_login: str | None
) -> bool:
    """Setup, run with no window of its own. Whether the app is there to
    go on with."""
    root = app.root
    started = time.monotonic()
    code = ends([str(setup), "--silent"], env=app.env, cwd=app.work, seconds=300)
    took = time.monotonic() - started
    expect(code == 0, f"Setup --silent installs, with exit 0 (exit {code}, after {took:.1f} s)")
    expect(
        app.tray.is_file() and app.shim.is_file(),
        f"the install holds {TRAY}.exe and {NAME}.exe beside it, in {root.name}\\current",
    )
    if not app.tray.is_file():
        return False
    expect(
        root == local_app_data() / pack.PACK_ID and (root / "Update.exe").is_file(),
        f"it is installed for this account alone, in %LOCALAPPDATA%\\{pack.PACK_ID}",
    )
    expect(
        installed_version(root) == version,
        f"the install is version {version} (it says {installed_version(root)})",
    )
    differ = differences(files_of(build), files_of(app.current))
    expect(
        not differ,
        f"every file of the build is in the install byte for byte, and no other but "
        f"{MANIFEST} ({differ[:8]})",
    )
    build_check.check_driver_files(app.current, target, "windows")
    entry = listed()
    expect(
        entry.get("DisplayName") == pack.TITLE and entry.get("Publisher") == pack.AUTHORS,
        f"Windows' list of installed apps has it as {pack.TITLE}, by {pack.AUTHORS} "
        f"({entry.get('DisplayName')!r}, {entry.get('Publisher')!r})",
    )
    expect(
        str(root) in entry.get("UninstallString", ""),
        f"and removes it with the install's own updater ({entry.get('UninstallString')!r})",
    )
    expect(start_menu_entry().is_file(), f"the Start menu has {start_menu_entry().name}")
    expect(not desktop_entries(), f"nothing was put on the desktop ({desktop_entries()})")
    expect(
        app.nothing_runs(10),
        f"a Setup that was told to be silent starts nothing ({app.running()})",
    )
    expect(
        (app.own / "tray" / "first-start").is_file(),
        "the install left its note that the next start is the first",
    )
    expect(
        app.logged("Started for --veloapp-install", 10) is not None,
        "the app was started for the install's own moment, and said so in its log",
    )
    expect(
        starts_at_login() == at_login,
        f"an install alone sets nothing to start at login ({starts_at_login()!r})",
    )
    return True


def check_first_start(app: App, version: str) -> None:
    """The first start, by a person, of an app a silent Setup installed."""
    where = "the first start"
    running = app.start(None)
    app.watch.allowed.add(running.pid)
    try:
        said: dict[str, Any] = {}

        def asked() -> bool:
            said.clear()
            said.update(app.said())
            return "dialog" in said and bool(dialogs_of(running.pid))

        expect(until(asked, PATIENCE), f"{where} shows one dialog ({said.get('dialog')})")
        dialog = said.get("dialog") or {}
        expect(
            dialog.get("heading") == f"{pack.TITLE} is on this computer"
            and "by the clock" in str(dialog.get("text"))
            and "Sign in to connect this computer" in str(dialog.get("text")),
            f"which says the app is here, where its icon is, and to sign in ({dialog})",
        )
        expect(
            dialog.get("buttons") == ["Sign in", "Not now"],
            f"with the buttons Sign in and Not now ({dialog.get('buttons')})",
        )
        wanted = subprocess.list2cmdline([str(app.tray), *app.platform])
        expect(
            starts_at_login() == wanted,
            f"{where} turns start at login on, for this program and its options "
            f"({starts_at_login()!r})",
        )
        expect(
            "now starts when you sign in to Windows" in str(dialog.get("text"))
            and "Start at login" in str(dialog.get("text")),
            "and the dialog says so, and where to turn it off",
        )
        expect(said.get("version") == version, f"the app says it is version {version}")
        expect(len(dialogs_of(running.pid)) == 1, "one dialog, and no second window")

        def closed() -> bool:
            # Pressed until it has closed: a press that arrives while the
            # dialog is still being put together is not taken.
            for window in dialogs_of(running.pid):
                press(window, NOT_NOW_BUTTON)
            return not dialogs_of(running.pid) and "dialog" not in app.said()

        expect(until(closed, 30), "Not now closes the dialog")
        expect(
            app.settled(running.pid) and running.poll() is None,
            f"and the app runs on, in the tray ({app.said().get('tooltip')!r})",
        )
        expect(
            app.said().get("shown") is True or not _taskbar(),
            "its icon is in the notification area",
        )
        ticked = [row for row in app.said().get("menu", []) if row.get("label") == "Start at login"]
        expect(
            bool(ticked) and ticked[0].get("checked") is True,
            f"the menu's Start at login is ticked ({ticked})",
        )
        expect(UPDATE_ENTRY not in app.menu(), "with no update fetched, the menu offers none")
        expect(not (app.own / "tray" / "first-start").exists(), "the note of a first start is gone")
    finally:
        expect(app.quit(), f"{where}'s app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def _taskbar() -> bool:
    assert _user32 is not None
    return bool(_user32.FindWindowW("Shell_TrayWnd", None))


def check_later_start(app: App) -> None:
    where = "a later start"
    running = app.start(None)
    try:
        expect(app.settled(running.pid), f"{where} comes up in the tray")
        time.sleep(3)
        expect(
            not dialogs_of(running.pid) and "dialog" not in app.said(),
            f"{where} shows no dialog",
        )
        expect(
            starts_at_login() is not None,
            f"{where} leaves start at login as it was",
        )
    finally:
        expect(app.quit(), f"{where}'s app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def check_a_look_that_fails(app: App, what: str, source: str, expected: str, version: str) -> None:
    """Start the app with a place to look that can't give an update, and
    hold it to one line in its log and nothing else."""
    app.new_log_lines()
    running = app.start(source)
    try:
        expect(app.settled(running.pid), f"{what}: the app comes up")
        line = app.logged("Could not look for an update")
        expect(
            line is not None and expected.lower() in line.lower(),
            f"{what}: the look fails with one line in the log ({line!r})",
        )
        time.sleep(2)
        expect(
            running.poll() is None and not dialogs_of(running.pid),
            f"{what}: the app runs on, and shows nothing",
        )
        expect(
            UPDATE_ENTRY not in app.menu() and installed_version(app.root) == version,
            f"{what}: no update is offered, and the app is still version {version}",
        )
    finally:
        expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def restarted_as(app: App, was: int | None, version: str) -> bool:
    """Wait until the updater has put `version` in place and started the
    app again: another process than `was`, which says that version."""

    def there() -> bool:
        said = app.said()
        return said.get("pid") not in (None, was) and said.get("version") == version

    return until(there, PATIENCE)


def goes_in(app: App, running: subprocess.Popen[bytes], version: str) -> bool:
    """Wait for the app that runs to end for an update, and for the
    updater to start it again as `version`. Between the two, the daemon
    that is about to start is given a new audit log (App.new_audit_log)."""
    try:
        ended: int | None = running.wait(PATIENCE)
    except subprocess.TimeoutExpired:
        ended = None
    app.new_audit_log()
    return ended == 0 and restarted_as(app, running.pid, version)


def check_in_place(app: App, releases: Releases, number: int, what: str) -> None:
    """The app is version `number` now, whole."""
    version = releases.version(number)
    expect(
        installed_version(app.root) == version,
        f"{what}: the install is version {version} ({installed_version(app.root)})",
    )
    differ = differences(files_of(releases.folders[number]), files_of(app.current))
    expect(not differ, f"{what}: every file of that version is in place ({differ[:8]})")
    entry = listed()
    expect(
        entry.get("DisplayVersion", "").startswith(version.split("-")[0]),
        f"{what}: Windows' list of installed apps says the new version "
        f"({entry.get('DisplayVersion')!r})",
    )


def check_update_while_idle(app: App, releases: Releases, wanted_at_login: str) -> None:
    """From one version to the next, with the computer paused and nothing
    using it."""
    what = "an update while nothing uses the computer"
    paused = app.shim_command("pause")
    expect(paused.returncode == 0, f"{what}: the computer is paused first ({paused.stderr!r})")
    running = app.start(str(releases.feeds[1]))
    expect(
        goes_in(app, running, releases.version(1)),
        f"{what}: the app fetches the next version, ends with 0 for the updater, and is "
        f"started again as that version (exit {running.poll()}, {app.said()})",
    )
    check_in_place(app, releases, 1, what)
    expect(
        starts_at_login() == wanted_at_login and app.tray.is_file(),
        f"{what}: start at login still starts the app ({starts_at_login()!r})",
    )
    expect(
        until(lambda: "Resume" in app.menu(), 30),
        f"{what}: the computer is still paused ({app.menu()})",
    )
    expect(
        app.logged("Updated: this is version " + releases.version(1), 30) is not None,
        f"{what}: the app's log says which version it is now",
    )
    expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
    resumed = app.shim_command("resume")
    expect(resumed.returncode == 0, f"{what}: and is resumed ({resumed.stderr!r})")


def check_two_releases_behind(app: App, releases: Releases) -> None:
    """The newest release holds its own files and no earlier release's.
    The app is at release 1, release 2 was never offered to it, and the
    place it looks holds release 3 alone."""
    what = "two releases behind"
    held = sorted(path.name for path in releases.feeds[3].iterdir())
    expect(
        held == sorted([pack.SETUP, pack.package_name(releases.version(3)), pack.FEED]),
        f"{what}: the newest release holds its own Setup, package and feed, and no more ({held})",
    )
    feed = json.loads((releases.feeds[3] / pack.FEED).read_text(encoding="utf-8-sig"))
    names = [asset.get("FileName") for asset in feed.get("Assets", [])]
    expect(
        names == [pack.package_name(releases.version(3))],
        f"{what}: its feed lists the one whole package ({names})",
    )
    running = app.start(str(releases.feeds[3]))
    expect(
        goes_in(app, running, releases.version(3)),
        f"{what}: the app goes from release 1 to release 3 ({app.said()})",
    )
    check_in_place(app, releases, 3, what)
    expect(
        app.settled(),
        f"{what}: and is in the tray as before the update ({app.said().get('tooltip')!r})",
    )
    expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")


def check_update_held_while_in_use(app: App, releases: Releases) -> None:
    """Held back while a chat is using the computer, with `autogpt-shim.exe`
    open from the install, and put in place once the chat is done."""
    what = "an update while a chat uses the computer"
    folder = app.state_folder()
    expect(folder is not None, f"{what}: the daemon's state folder is there")
    if folder is None:
        return
    in_use = InUse(folder)
    # A program of the install that stays open: its consent dialog, which
    # waits for an answer nobody gives.
    holder = subprocess.Popen(
        [str(app.shim), "--packaged-helper", "consent-dialog", "The setup check", "Stays open."],
        env=app.env,
        cwd=app.work,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # A console program: with no console of the check's to share, it
        # would be given a window of its own.
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    app.watch.allowed.add(holder.pid)
    running = app.start(str(releases.feeds[4]))
    try:
        fetched = until(lambda: UPDATE_ENTRY in app.menu(), PATIENCE)
        expect(fetched, f"{what}: the menu says an update is ready ({app.menu()})")
        expect(
            app.said().get("icon") == "in-use"
            and "A chat is using this computer." in str(app.said().get("tooltip")),
            f"{what}: the tray shows that a chat is using the computer ({app.said()})",
        )
        time.sleep(12)
        expect(
            running.poll() is None
            and installed_version(app.root) == releases.version(3)
            and UPDATE_ENTRY in app.menu(),
            f"{what}: twelve seconds on, the update still waits "
            f"({installed_version(app.root)}, {app.menu()})",
        )
        expect(
            holder.poll() is None,
            f"{what}: {NAME}.exe is open from the install meanwhile (exit {holder.poll()})",
        )
        in_use.free()
        expect(
            goes_in(app, running, releases.version(4)),
            f"{what}: once the chat is done, the update goes in and the app starts again "
            f"({app.said()})",
        )
        check_in_place(app, releases, 4, what)
        try:
            ended: int | None = holder.wait(30)
        except subprocess.TimeoutExpired:
            ended = None
        expect(
            ended is not None,
            f"{what}: the {NAME}.exe that was open was ended for the update (exit {ended})",
        )
    finally:
        in_use.stop()
        if holder.poll() is None:
            holder.kill()
        expect(app.quit(), f"{what}: the app quits when asked ({app.running()})")
        if running.poll() is None:
            running.kill()


def check_update_at_the_next_start(app: App, releases: Releases) -> None:
    """A version fetched while a chat held the computer, with the app
    ended before it went in: it goes in at the next start."""
    what = "an update fetched before the app ended"
    folder = app.state_folder()
    if folder is None:
        return
    in_use = InUse(folder)
    running = app.start(str(releases.feeds[5]))
    try:
        expect(
            until(lambda: UPDATE_ENTRY in app.menu(), PATIENCE),
            f"{what}: the update is fetched and waits ({app.menu()})",
        )
        expect(app.quit(), f"{what}: the app quits with the update waiting ({app.running()})")
    finally:
        in_use.stop()
        if running.poll() is None:
            running.kill()
    expect(
        installed_version(app.root) == releases.version(4),
        f"{what}: quitting put nothing in place ({installed_version(app.root)})",
    )
    app.new_log_lines()
    again = app.start(None)
    try:
        first: int | None = again.wait(60)
    except subprocess.TimeoutExpired:
        first = None
    expect(
        first == 0,
        f"{what}: the next start hands the update over and ends at once (exit {first})",
    )
    app.new_audit_log()
    expect(
        restarted_as(app, again.pid, releases.version(5)),
        f"{what}: and the app comes up as the new version ({app.said()})",
    )
    expect(
        app.settled(),
        f"{what}: in the tray, as a start with nothing to put in place "
        f"({app.said().get('tooltip')!r})",
    )
    lines = app.new_log_lines()
    handed = [index for index, line in enumerate(lines) if "which was fetched earlier" in line]
    updated = [index for index, line in enumerate(lines) if "Updated: this is version" in line]
    expect(
        bool(handed) and bool(updated) and handed[0] < updated[0],
        f"{what}: the log says it was put in place at the start, then which version runs",
    )
    check_in_place(app, releases, 5, what)


def check_removal(app: App) -> None:
    """Windows' own way: the command its list of installed apps keeps,
    while the app is running."""
    what = "removing the app"
    command = listed().get("QuietUninstallString", "")
    expect(
        str(app.root / "Update.exe") in command and "--uninstall" in command,
        f"{what}: Windows is given the install's own command for it ({command!r})",
    )
    expect(bool(app.running()), f"{what}: the app is running when it is removed ({app.running()})")
    expect(starts_at_login() is not None, f"{what}: and starts at login")
    if not command:
        return
    removed = subprocess.run(command, env=app.env, cwd=app.work, timeout=300, check=False)
    expect(removed.returncode == 0, f"{what}: the command ends with 0 ({removed.returncode})")
    expect(
        until(lambda: not app.root.exists(), 60),
        f"{what}: the install's folder is gone "
        f"({sorted(path.name for path in app.root.iterdir()) if app.root.exists() else []})",
    )
    expect(not listed(), f"{what}: it is out of Windows' list of installed apps ({listed()})")
    expect(not start_menu_entry().exists(), f"{what}: the Start menu's entry is gone")
    expect(
        starts_at_login() is None,
        f"{what}: nothing of it starts at login ({starts_at_login()!r})",
    )
    expect(app.nothing_runs(30), f"{what}: no program of it is left running ({app.running()})")
    expect(
        not (app.own / "tray").exists() and not (app.own / "state").exists(),
        f"{what}: the app's own state went with it",
    )
    expect(
        (app.logs / "tray.log").is_file()
        and app.logged("Started for --veloapp-uninstall", 5) is not None,
        f"{what}: the logs are left, and say that the app was started for its removal",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("archive", type=Path, help="the build Setup was made from")
    parser.add_argument("--setup", type=Path, required=True, help="the folder Setup is in")
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "build" / "windows-setup",
        help="the folder scripts/pack_windows_setup.py worked in, which holds vpk",
    )
    parser.add_argument("--release", metavar="TAG", help="the release the build was made for")
    parser.add_argument("--build-number", type=int, default=0, metavar="N")
    parser.add_argument(
        "--keep-next",
        type=Path,
        metavar="DIR",
        help="keep the first later version's package and feed here, for trying an update "
        "by hand: point an installed app's update_source setting at the folder",
    )
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Setup is for Windows, and is checked on Windows.")
    if args.release is not None and not RELEASE_TAG.fullmatch(args.release):
        parser.error(f"{args.release!r} is not a release's tag as a build records one")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    archive: Path = args.archive.resolve()
    target = build_check.target_of(archive)
    version = (
        pack.version_of_release(args.release)
        if args.release is not None
        else pack.version_of_no_release(args.build_number)
    )
    setup = args.setup.resolve() / pack.SETUP
    held = sorted(path.name for path in args.setup.resolve().iterdir())
    wanted = sorted(
        name
        for file in (pack.SETUP, pack.package_name(version), pack.FEED)
        for name in (file, f"{file}.sha256")
    )
    expect(held == wanted, f"Setup's folder holds Setup, the package and the feed for {version}")
    megabytes = setup.stat().st_size / 1_000_000 if setup.is_file() else 0.0
    feed = json.loads((args.setup.resolve() / pack.FEED).read_text(encoding="utf-8-sig"))
    assets = feed.get("Assets", [])
    package = args.setup.resolve() / pack.package_name(version)
    expect(
        len(assets) == 1
        and assets[0].get("Version") == version
        and assets[0].get("Type") == "Full"
        and assets[0].get("FileName") == package.name
        and str(assets[0].get("SHA256", "")).lower() == sha256(package),
        f"the feed lists the one whole package, {package.name}, by its SHA-256 ({assets})",
    )
    root = install_root()
    task = run(
        ["schtasks", "/Query", "/TN", build_check.AUTOSTART_TASK],
        env=dict(os.environ),
        cwd=archive.parent,
        no_window=True,
    )
    clear = not root.exists() and not listed() and task.returncode != 0
    expect(
        clear,
        f"this account doesn't have the app, nor the shim's autostart task: the check "
        f"installs the app and removes it, so it is run only where there is neither "
        f"({root}, {bool(listed())}, schtasks exit {task.returncode})",
    )
    if not clear or failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))

    at_login = starts_at_login()
    scratch = Path(tempfile.mkdtemp(prefix="autogpt-setup-check-")).resolve()
    watch: Watch | None = None
    # The app's own folders are the check's: the folders its logs and its
    # config are in (LOCALAPPDATA, APPDATA) and a folder of the shim's own,
    # all in the scratch folder, and keyring's backend that keeps nothing,
    # so that this account's Credential Manager is neither read nor
    # written. The profile itself is the account's real one: Windows finds
    # the folder Setup installs into by it (a profile that is not there
    # stops Setup with "The system cannot find the path specified"), and
    # the install is to be where a person's is.
    _env, at_home, _work, marker = hostile_environment(scratch)
    env = dict(
        at_home,
        USERPROFILE=os.environ["USERPROFILE"],
        AUTOGPT_SHIM_FALLBACK_DIR=str(scratch / "own"),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    )
    env.pop("HOME", None)
    try:
        build = unpack(archive, scratch / "unpacked")
        vpk = args.work.resolve() / "vpk-tool" / "vpk.exe"
        if not vpk.is_file():
            vpk = pack.fetch_vpk(scratch / "vpk")
        releases = Releases(build, version, vpk, scratch)
        for number in range(1, 6):
            releases.make(number)
        if args.keep_next is not None:
            kept = args.keep_next.resolve()
            kept.mkdir(parents=True, exist_ok=True)
            for name in (pack.package_name(releases.version(1)), pack.FEED):
                shutil.copy2(releases.feeds[1] / name, kept / name)

        # A console window is seen here when a program gets one: without
        # that, seeing none below would prove nothing.
        before = set(console_windows())
        with_a_console = subprocess.Popen(
            ["cmd.exe", "/c", "ping -n 8 127.0.0.1 >nul"],
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
        seen = until(lambda: bool(set(console_windows()) - before), 15)
        with_a_console.kill()
        with_a_console.wait()
        expect(seen, "this desktop shows a console window when a program is given one")
        until(lambda: set(console_windows()) <= before, 15)

        def ours(program: str) -> bool:
            inside = os.path.normcase(program).startswith(os.path.normcase(str(root)) + os.sep)
            return inside or os.path.normcase(program) == os.path.normcase(str(setup))

        watch = Watch(ours)
        app = App(root, env, scratch, watch)
        if check_install(setup, app, build, version, target, at_login):
            check_first_start(app, version)
            check_later_start(app)
            wanted_at_login = subprocess.list2cmdline([str(app.tray), *app.platform])
            changed = releases.with_a_package_that_is_not_the_feeds(1)
            check_a_look_that_fails(app, "no network", NO_NETWORK, "Network error", version)
            check_a_look_that_fails(
                app, "a release with no Windows files", NO_SUCH_RELEASE, "404", version
            )
            check_a_look_that_fails(
                app,
                "a package that is not the one its feed describes",
                str(changed),
                "Checksum did not match",
                version,
            )
            expect(
                not list((root / "packages").glob("*check*.nupkg")),
                "the package that didn't match was not kept as one to put in place",
            )
            # A folder where the package would be written to: the write
            # fails, as it does on a full disk.
            in_the_way = (
                root
                / "packages"
                / (pack.package_name(releases.version(1)).removesuffix(".nupkg") + ".partial")
            )
            with contextlib.suppress(OSError):
                # What the fetch before this one left there.
                in_the_way.unlink()
            in_the_way.mkdir()
            check_a_look_that_fails(
                app, "a package that can't be written", str(releases.feeds[1]), "IO error", version
            )
            in_the_way.rmdir()
            with held_alone(root / "packages" / ".velopack_lock"):
                check_a_look_that_fails(
                    app,
                    "an update of Velopack's already under way",
                    str(releases.feeds[1]),
                    "",
                    version,
                )
            check_update_while_idle(app, releases, wanted_at_login)
            check_two_releases_behind(app, releases)
            check_update_held_while_in_use(app, releases)
            check_update_at_the_next_start(app, releases)
            check_removal(app)
        watch.stop()
        expect(
            watch.failed is None,
            f"the desktop's windows could be listed all the while ({watch.failed!r})",
        )
        expect(
            not watch.consoles,
            f"no console window appeared from Setup to the removal "
            f"({sorted(watch.consoles.values())})",
        )
        expect(
            not watch.unexpected(),
            f"no window of the app's or of Velopack's appeared but the first start's dialog "
            f"({watch.unexpected()})",
        )
        expect(not marker.exists(), "nothing of this machine's Python settings was read")
        if failures:
            for log in [*sorted((scratch / "home").rglob("*.log")), velopack_log()]:
                if log.is_file():
                    text = log.read_text(encoding="utf-8", errors="replace")
                    print(f"--- {log.name}\n{text[-6000:]}", flush=True)
    finally:
        if watch is not None:
            watch.stop()
        # Whatever happened, the account is left as it was found.
        updater = root / "Update.exe"
        if updater.is_file():
            subprocess.run(
                [str(updater), "--uninstall", "--silent"], env=env, timeout=300, check=False
            )
            until(lambda: not root.exists(), 60)
        shutil.rmtree(root, ignore_errors=True)
        set_starts_at_login(at_login)
        with contextlib.suppress(OSError):
            velopack_log().unlink()
        shutil.rmtree(scratch, ignore_errors=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"### {pack.SETUP}\n\n{megabytes:.1f} MB, version {version}\n\n")
    if failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))
    print(f"\n{pack.SETUP}: every check passed ({megabytes:.1f} MB, version {version})")


if __name__ == "__main__":
    main()
