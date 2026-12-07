"""The shim as one download that brings its own Python.

The release workflow builds the package into a folder that a computer with
no Python can run (PyInstaller; scripts/build_standalone.py). In that build
`sys.executable` is the shim itself: `<it> -m autogpt_local_executor` and
`<it> -I -c <script>` would both reach the shim's own argument parser. So
the code that starts the shim again, or a short script in a process of its
own, asks here for the command, which is the old one in an install that
runs on a Python.

`main` is the build's entry point. Besides the command line, it undoes what
the build's loader did to this process's environment for the bundled
libraries' sake, which everything the shim starts would otherwise inherit:
a person's command, cua-driver and the apps it opens.

A build made for a release also says which one (`release`): the package's
version doesn't change from one weekly release to the next, so the tag is
what tells two installs apart.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

# How a packaged shim is asked for one of SCRIPTS, in place of a command
# line of its own: `autogpt-shim --packaged-helper <name> <argument>...`.
# Only the names below are run, each with the arguments it is listed with
# and no more. A packaged shim takes no code to run from its command line,
# as `python -c` does, and no folder to import from.
HELPER_OPTION = "--packaged-helper"

# The scripts that run in a process of their own, by the name a packaged
# shim is asked for one with: the module and constant that hold each,
# beside the code that reads its answer, and how many arguments it takes.
# A shim on a Python hands the text itself to `python -I -c`.
SCRIPTS: dict[str, tuple[str, str, int]] = {
    # A title and a message.
    "consent-dialog": ("autogpt_local_executor.recording.consent", "_DIALOG_SCRIPT", 2),
    # The keychain's service and the account's name in it. On a Python the
    # import path follows; a packaged shim imports from itself alone.
    "keychain-look": ("autogpt_local_executor.audit", "_FRESH_KEYCHAIN_LOOK", 2),
    # What to look at, what else, and the driver's path or "-"
    # (macos_grants.py: what macOS allows this app, asked afresh). On a
    # Python the import path follows.
    "macos-look": ("autogpt_local_executor.macos_grants", "_LOOK", 3),
}
# What a build is asked after it is made, on each OS it is made for
# (scripts/check_standalone.py): that the parts PyInstaller can't see the
# need for are in it, computer use's driver among them, and what the
# programs it starts would inherit.
SELF_CHECK = "self-check"
# What a build is asked next, in a home folder that holds a cua-driver of
# the person's own (scripts/check_standalone.py): to start the driver as
# the daemon starts it, and say what it gave it to keep its own state in.
DRIVER_START = "driver-start"

# The file a build made for a release keeps that release's tag in, beside
# the packages (RELEASE_FILE in scripts/build_standalone.py writes it). One
# line of text; a build made by CI or by a developer has no such file.
RELEASE_FILE = "autogpt-shim-release.txt"
# A tag as the build script records one. Anything else in the file is not
# a tag, and is not printed.
_RELEASE_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")

# The tray program's file in a build, beside `autogpt-shim` (tray/). It is a
# windowed program, with no command line of the shim's: for a command it
# starts the shim beside it.
TRAY_NAME = "autogpt-tray"
# The same program in the macOS build's app (AutoGPT.app), under the app's
# own name: where macOS shows a program and not its app, it shows the
# file's name. `autogpt-shim` is beside it there, in the app's
# Contents/MacOS (packaging/standalone/autogpt-shim.spec).
MAC_APP_PROGRAM = "AutoGPT"
# What macOS knows that app by: its bundle identifier. macOS keeps what a
# person allowed the app, and what it lists the app under, by it, so it
# never changes. The reversed name of a domain the project owns, as the
# mobile app's is. Said here once, for the app (tray/macos.py) and for the
# build, which reads this file by itself (scripts/build_standalone.py) and
# hands the identifier on to the build's description.
MAC_BUNDLE_ID = "co.agpt.autogpt.localpc"

# Kept for as long as the process runs (_keep_bundled_libraries_findable).
_dll_directories: list[Any] = []


def is_packaged() -> bool:
    """Whether this is the packaged build, which runs on the Python inside
    it and has no interpreter to start."""
    return bool(getattr(sys, "frozen", False))


def release() -> str | None:
    """The tag of the release this build was made for, or None: an install
    that runs on a Python, and a build made without a release, have none.

    It is for a person to read, in `--version` and `doctor`. Nothing is
    decided by it and it is not sent to the platform."""
    bundle = getattr(sys, "_MEIPASS", None)
    if not is_packaged() or not bundle:
        return None
    try:
        with open(os.path.join(bundle, RELEASE_FILE), encoding="ascii") as file:
            recorded = file.readline(256).strip()
    except (OSError, ValueError):
        return None
    return recorded if _RELEASE_TAG.fullmatch(recorded) else None


def version_line(version: str) -> str:
    """What `--version` prints after the program's name: the version and,
    in a build made for a release, that release's tag after it."""
    made_for = release()
    return f"{version} ({made_for})" if made_for else version


# What follows the Python in the command that starts a shim that is not
# packaged (shim_command). Whatever reads such a command back, to find
# where the shim's own arguments begin, goes by this
# (install.autostart_arguments).
AS_A_MODULE = ("-m", "autogpt_local_executor")


def shim_command() -> list[str]:
    """The command that starts this shim again, for its arguments to
    follow."""
    if is_packaged():
        return [_beside("autogpt-shim") if _is_the_tray() else sys.executable]
    return [sys.executable, *AS_A_MODULE]


def tray_command() -> list[str]:
    """The command that starts the tray program, for its arguments to
    follow: what an entry that starts it at login names."""
    if is_packaged():
        return [sys.executable if _is_the_tray() else _beside(_tray_name())]
    return [sys.executable, "-m", "autogpt_local_executor.tray"]


def _tray_name() -> str:
    """What the tray program's file is called in the build this process
    runs from: the app's own name inside a Mac's app, where the program is
    in `<the app>/Contents/MacOS`."""
    return MAC_APP_PROGRAM if in_a_mac_app() else TRAY_NAME


def in_a_mac_app() -> bool:
    """Whether this process's program is inside a macOS app: the build's
    `AutoGPT.app`, whose programs are in its `Contents/MacOS`."""
    return is_packaged() and mac_app_of(sys.executable) is not None


def mac_app_of(program: str) -> str | None:
    """The macOS app the file `program` is a program of, as that app's
    folder (`<somewhere>/AutoGPT.app`), or None for a file that is not in
    an app's `Contents/MacOS`."""
    macos = os.path.dirname(program)
    contents = os.path.dirname(macos)
    app = os.path.dirname(contents)
    inside = (os.path.basename(macos), os.path.basename(contents)) == ("MacOS", "Contents")
    return app if inside and app.endswith(".app") else None


def _is_the_tray() -> bool:
    """Whether this process is the build's tray program."""
    name = os.path.splitext(os.path.basename(sys.executable))[0]
    return is_packaged() and name.lower() == _tray_name().lower()


def _beside(name: str) -> str:
    """The build's program `name`, in the folder this one is in."""
    folder, this = os.path.split(sys.executable)
    return os.path.join(folder, name + os.path.splitext(this)[1])


def installed_in() -> str:
    """The folder an app's installer put this build into: the one above
    the folder its programs are in. On Windows, Setup installs the build
    as that folder's `current`, beside its updater. On a Mac it is the
    app itself, `<somewhere>/AutoGPT.app`, which holds its updater."""
    program = os.path.realpath(sys.executable)
    return mac_app_of(program) or os.path.dirname(os.path.dirname(program))


def script(name: str) -> str:
    """The text of SCRIPTS[name]."""
    module, constant, _arguments = SCRIPTS[name]
    text = getattr(importlib.import_module(module), constant)
    if not isinstance(text, str):
        raise TypeError(f"{module}.{constant} is not a script's text")
    return text


def script_command(name: str) -> list[str]:
    """The command that runs SCRIPTS[name] in a process of its own, for the
    script's arguments to follow.

    On a Python, `-I` keeps the PYTHON* settings, the user's site folder
    and the working folder off the script's path. A packaged shim reads
    none of those to begin with."""
    if is_packaged():
        return [*shim_command(), HELPER_OPTION, name]
    return [sys.executable, "-I", "-c", script(name)]


def run_helper(name: str, arguments: Sequence[str]) -> int:
    """Run what `--packaged-helper <name>` asks for and return the exit
    code. A script sees the arguments `python -c` would give it, and an
    error it raises ends the process as it would there."""
    if name == SELF_CHECK:
        return _self_check()
    if name == DRIVER_START:
        return _driver_start()
    if name not in SCRIPTS:
        print(f"autogpt-shim: no helper is named {name!r}", file=sys.stderr)
        return 2
    takes = SCRIPTS[name][2]
    if len(arguments) != takes:
        print(
            f"autogpt-shim: the helper {name!r} takes {takes} arguments, not {len(arguments)}",
            file=sys.stderr,
        )
        return 2
    sys.argv = ["-c", *arguments]
    exec(compile(script(name), f"<{name}>", "exec"), {"__name__": "__main__"})
    return 0


def main() -> None:
    """The packaged build's entry point (packaging/standalone/entry.py)."""
    arguments = sys.argv[1:]
    if arguments[:1] == [HELPER_OPTION]:
        if len(arguments) < 2:
            print(f"autogpt-shim: {HELPER_OPTION} needs a helper's name", file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(run_helper(arguments[1], arguments[2:]))
    restore_environment_for_children()
    from .cli import main as cli_main

    cli_main()


def restore_environment_for_children() -> None:
    """Take out of this process's environment what the build's loader put
    there, so that a program the shim starts finds the computer's own
    libraries, as it would started from a terminal.

    The loader points the library search at the build's folder: through
    LD_LIBRARY_PATH on Linux (the value it found is kept in
    LD_LIBRARY_PATH_ORIG), and with SetDllDirectory on Windows, which a
    child process inherits as well. A command a person runs through the
    shim would load the build's copy of a library before its own: an older
    libgcc, say, or another OpenSSL. TCL_LIBRARY and TK_LIBRARY name the
    build's Tcl files, for the consent dialog, and would send a person's
    own Tk program to them. The loader's `_PYI_` variables tell a process
    started from this same file that it is a worker of this one; the shim
    started again is a shim of its own.

    This process loses nothing by it. Linux reads LD_LIBRARY_PATH once,
    when a process starts. On Windows the build's folder is added back for
    this process alone. A helper script's process is started by this same
    file, whose loader sets all of it again."""
    if not is_packaged():
        return
    bundle = getattr(sys, "_MEIPASS", None)
    if sys.platform == "win32":
        _keep_bundled_libraries_findable(bundle)
    _restore(os.environ, bundle, sys.platform)


def _restore(environ: MutableMapping[str, str], bundle: str | None, platform: str) -> None:
    """restore_environment_for_children's part in the environment itself."""
    if platform not in ("win32", "darwin"):
        found = environ.pop("LD_LIBRARY_PATH_ORIG", None)
        if found is None:
            environ.pop("LD_LIBRARY_PATH", None)
        else:
            environ["LD_LIBRARY_PATH"] = found
    for name in ("TCL_LIBRARY", "TK_LIBRARY"):
        if bundle and _is_inside(environ.get(name), bundle):
            del environ[name]
    for name in [name for name in environ if name.upper().startswith("_PYI_")]:
        del environ[name]


def _keep_bundled_libraries_findable(bundle: str | None) -> None:
    """Windows: stop child processes inheriting the build's folder as a
    place to load DLLs from, and keep it one for this process, whose
    modules load theirs as they are first imported."""
    if sys.platform != "win32":
        return
    import ctypes

    if bundle:
        _dll_directories.append(os.add_dll_directory(bundle))
    ctypes.windll.kernel32.SetDllDirectoryW(None)


def _is_inside(path: str | None, folder: str) -> bool:
    if not path:
        return False
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(folder)]) == (
            os.path.abspath(folder)
        )
    except ValueError:
        # Another drive, on Windows.
        return False


def _self_check() -> int:
    """Print what scripts/check_standalone.py asks a build, as JSON."""
    report: dict[str, Any] = {"packaged": is_packaged()}
    # Before the environment is restored: Tcl finds its files by it, in the
    # consent dialog's process as here.
    import tkinter
    from tkinter import messagebox  # noqa: F401  (the dialog's other import)

    report["tcl"] = tkinter.Tcl().eval("info patchlevel")
    tk_library = os.environ.get("TK_LIBRARY")
    report["tk_library"] = bool(tk_library and os.path.isfile(os.path.join(tk_library, "tk.tcl")))

    restore_environment_for_children()
    report["environment"] = _inherited_by_children()

    import ssl

    import httpx
    import keyring.backend
    import pydantic_core
    import websockets

    from . import install
    from ._version import __version__

    report["version"] = __version__
    report["release"] = release()
    report["python"] = sys.version.split()[0]
    report["openssl"] = ssl.OPENSSL_VERSION
    # The client reads the certificate bundle as it is made.
    httpx.Client().close()
    report["pydantic_core"] = pydantic_core.__version__
    report["websockets"] = websockets.__version__
    report["templates"] = sorted(path.name for path in install._TEMPLATES_DIR.iterdir())
    report["keyrings"] = sorted(
        f"{type(found).__module__}.{type(found).__name__}"
        for found in keyring.backend.get_all_keyring()
    )
    report["keychain"] = _keychain_backend()
    report["keychain_look"] = _keychain_look()
    report["driver"] = _driver()
    if sys.platform == "darwin":
        report["macos"] = _macos_frameworks()
    # The shim started again from the restored environment, as the
    # supervisor starts the daemon.
    again = subprocess.run(
        [*shim_command(), "--version"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    report["started_again"] = again.stdout.strip() if again.returncode == 0 else again.stderr
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _inherited_by_children() -> dict[str, Any]:
    """What the build's loader set that a child process would still get:
    the variables restore_environment_for_children knows of, and any other
    whose value names the build's folder, which a hook added to the build
    later might set."""
    bundle = getattr(sys, "_MEIPASS", None)
    left: dict[str, Any] = {
        name: value
        for name, value in sorted(os.environ.items())
        if name in ("LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG", "TCL_LIBRARY", "TK_LIBRARY")
        or name.upper().startswith("_PYI_")
        or (bundle and bundle in value)
    }
    if sys.platform == "win32":
        import ctypes

        buffer = ctypes.create_unicode_buffer(32768)
        ctypes.windll.kernel32.GetDllDirectoryW(len(buffer), buffer)
        if buffer.value:
            left["DllDirectory"] = buffer.value
    return left


def _driver() -> dict[str, Any]:
    """The cua-driver the shim runs when no setting names one: where it
    is, whether that is inside the build, and what it says its version is
    (or why it didn't start: on Linux it needs the X11 libraries a desktop
    has)."""
    from .computer_use.driver import driver_environment, find_driver_binary

    binary = find_driver_binary(None)
    if binary is None:
        return {"found": None}
    bundle = getattr(sys, "_MEIPASS", None)
    found: dict[str, Any] = {
        "found": str(binary),
        "inside": bool(bundle and _is_inside(str(binary), bundle)),
        "runnable": os.access(binary, os.X_OK),
    }
    try:
        said = subprocess.run(
            [str(binary), "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=driver_environment(None),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        found["version"] = f"{type(exc).__name__}: {exc}"
    else:
        found["version"] = (
            said.stdout.strip()
            if said.returncode == 0
            else f"exit {said.returncode}: {said.stderr[-400:]}"
        )
    return found


def _driver_start() -> int:
    """Start cua-driver as the daemon starts it (the bridge: `mcp --direct`
    with the shim's policy, in the environment the shim gives it), list its
    tools and stop it. Print what came of that, as JSON: the folders the
    driver was given for what it keeps, and its version and how many tools
    it offers, or why it didn't start. The exit code says which: 0 for a
    driver that started, 1 for one that didn't.

    scripts/check_standalone.py runs this in a home folder that holds a
    cua-driver of the person's own, and holds that one's folder to what it
    was. The environment is restored first, as it is before the daemon's
    own start (main)."""
    restore_environment_for_children()
    import asyncio

    from .computer_use import CuaDriverBridge, DriverUnavailable, offered_tools
    from .computer_use.driver import driver_state_settings

    async def start() -> dict[str, Any]:
        bridge = CuaDriverBridge(tools=offered_tools(enable_clipboard=False))
        try:
            snapshot = await bridge.snapshot()
        except DriverUnavailable as exc:
            return {"failed": exc.message}
        finally:
            await bridge.close()
        return {
            "version": snapshot.info.version,
            "runtime": snapshot.info.runtime,
            "tools": len(snapshot.tools),
        }

    started = asyncio.run(start())
    report = {"folders": driver_state_settings(), "started": started}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if "failed" in started else 0


def _keychain_look() -> str:
    """What the look for a keychain from a new process answers (audit.py),
    run as the shim runs it: `up`, `none`, or what went wrong."""
    from . import audit

    try:
        looked = audit._fresh_keychain_look()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"
    lines = looked.stdout.decode("utf-8", "replace").splitlines()
    if looked.returncode == 0 and lines:
        return lines[-1].strip()
    return f"exit {looked.returncode}: {looked.stderr.decode('utf-8', 'replace')[-400:]}"


def _keychain_backend() -> str:
    """The module of this OS's keychain, imported: keyring leaves out of
    its list a backend that can't work here (no Secret Service on a build
    machine), whether or not the build holds it."""
    if sys.platform == "darwin":
        name = "keyring.backends.macOS"
    elif sys.platform == "win32":
        name = "keyring.backends.Windows"
        importlib.import_module("win32ctypes.core")
    else:
        name = "keyring.backends.SecretService"
        importlib.import_module("secretstorage")
    importlib.import_module(name)
    return name


def sealed_program() -> str:
    """A name for this program as macOS tells one program from another,
    while the app is not signed with an identity that stays: what its
    signature seals, which is the program itself, the app's `Info.plist`
    and the seal over the app's other files. Another build has another
    name, and what macOS was asked and answered for the build before is
    not this one's: macOS asks again."""
    main = Path(sys.executable)
    contents = main.parent.parent
    seen = hashlib.sha256()
    for part in (main, contents / "Info.plist", contents / "_CodeSignature" / "CodeResources"):
        try:
            seen.update(part.read_bytes())
        except OSError:
            seen.update(b"-")
    return seen.hexdigest()


def _macos_frameworks() -> list[str]:
    """The macOS frameworks computer use, recording and `doctor` call."""
    from AppKit import NSPasteboard  # type: ignore[import-not-found]
    from ApplicationServices import (  # type: ignore[import-not-found]
        AXIsProcessTrustedWithOptions,
    )
    from Quartz import CGRequestScreenCaptureAccess  # type: ignore[import-not-found]

    return sorted(
        found.__name__
        for found in (NSPasteboard, AXIsProcessTrustedWithOptions, CGRequestScreenCaptureAccess)
    )


__all__ = [
    "DRIVER_START",
    "HELPER_OPTION",
    "MAC_APP_PROGRAM",
    "MAC_BUNDLE_ID",
    "RELEASE_FILE",
    "SCRIPTS",
    "SELF_CHECK",
    "TRAY_NAME",
    "in_a_mac_app",
    "installed_in",
    "is_packaged",
    "mac_app_of",
    "main",
    "release",
    "restore_environment_for_children",
    "run_helper",
    "script",
    "script_command",
    "sealed_program",
    "shim_command",
    "tray_command",
    "version_line",
]
