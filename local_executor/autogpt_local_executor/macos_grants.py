"""What macOS allows this app, found out afresh each time, asked for, and
proved by doing it.

macOS keeps a "no" in the process that was told it. A process that asked
whether it may control the computer (Accessibility), or record the screen,
before a person switched that on in System Settings goes on hearing "no"
for as long as it runs: only an AppKit run loop hears of the change, and a
process without one never does. cua-driver's own source says so
(`permissions/gate.rs`: "macOS caches negative AXIsProcessTrusted() and
CGPreflightScreenCaptureAccess() results per process"), and the owner's
first real run showed it: the driver the daemon had started at 04:26 said
that Accessibility was missing at 04:28, with the switch on since 04:27,
until the app was quit and opened again (SECRT-3999).

So nothing here asks a process that was already running. Every look is a
process started for the one look (`packaged.script_command`), which macOS
counts as the app's own, since the app started it: what it is told is what
macOS says now.

A look nobody pressed a button for never has macOS put a question up.
macOS asks a person the first time a program lists Desktop, Documents or
Downloads, and the first time its script controls another app, and for
the folders it has no way to say what it would answer without asking. So
only a look that a row's button set off (`ask-…`) lists a folder or runs
a script. A look made in the background asks macOS only what it answers
with nobody asked: the two answers below, and of scripts what
`AEDeterminePermissionToAutomateTarget` says when it is told not to ask.

Three kinds of look, by what they cost:

- `grants`: the two answers macOS gives at once (may this app control the
  computer, may it record the screen), what it will say of scripts with
  nobody asked, and nothing started but the look. The folders too where
  the look is told to, which is once macOS has answered for them.
- `prove`: the same asked of computer use's driver, started as the daemon
  starts it and for this look alone, and then done: the front window read
  through accessibility, a picture of the screen taken. The calls are the
  ones a chat's computer use makes (`check_permissions`, `list_windows`,
  `get_window_state`, `get_desktop_state`), so a look that passes is the
  real thing working, and not a second way of asking. The picture comes
  back over the look's own output and is written to no file.
- `ask-…`: have macOS show its own question, where it has one.

A look never raises: what could not be found out is None, and never
"allowed".
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import packaged

logger = logging.getLogger(__name__)

# The name `packaged.SCRIPTS` has the look under, and its text: what to do,
# which of the two things that are only looked at once macOS was asked
# (FOLDERS, SCRIPTS: looking would ask) to look at as well, and the
# driver's path where the configuration names one ("-" for the usual
# search). On a Python the import path follows.
LOOK = "macos-look"
_LOOK = """\
import sys
if sys.argv[4:]:
    sys.path[:] = sys.argv[4:]
from autogpt_local_executor import macos_grants
raise SystemExit(macos_grants.answer(sys.argv[1], sys.argv[2], sys.argv[3]))
"""

GRANTS, PROVE = "grants", "prove"
ASK_CONTROL, ASK_SEE, ASK_FOLDERS, ASK_SCRIPTS = (
    "ask-control",
    "ask-see",
    "ask-folders",
    "ask-scripts",
)
FOLDERS, SCRIPTS = "folders", "scripts"
# The three folders macOS asks about one by one, as it names them.
THE_FOLDERS = ("Desktop", "Documents", "Downloads")

# How long each kind of look has. A look at the two answers takes well
# under a second, and one through the driver a few. A question of macOS's
# waits for a person, who may be reading it.
GRANTS_SECONDS = 20.0
PROVE_SECONDS = 60.0
ASK_SECONDS = 600.0
# Each call to the driver, within a look through it.
CALL_SECONDS = 20.0
# The longest edge of the picture a proof takes, in pixels: enough for the
# small picture the step shows, on a screen that counts two for one.
PICTURE_PIXELS = 480
# How many windows a proof tries to read, the front one first, and how
# long each try has: a window of macOS's own (the menu bar) may be one
# accessibility reads nothing of.
WINDOWS_TRIED = 4
READ_SECONDS = 8.0
# How long a look that asked macOS for its question stays, so that the
# question is up before its asker is gone.
ASKED_SECONDS = 2.0

# System Settings' pages, by what `open` is given.
_PRIVACY = "x-apple.systempreferences:com.apple.preference.security?Privacy_"
SETTINGS = {
    "control": f"{_PRIVACY}Accessibility",
    "see": f"{_PRIVACY}ScreenCapture",
    FOLDERS: f"{_PRIVACY}FilesAndFolders",
    SCRIPTS: f"{_PRIVACY}Automation",
}
# What a script asks System Events, which needs macOS's yes for scripts
# and nothing else: a count, not a look at any window.
_SCRIPT = 'tell application "System Events" to count processes'
# What `osascript` says where macOS was told no for the app it asked.
_NOT_ALLOWED = "-1743"
# How long the script itself has, within the look that runs it: the look
# then ends by reading the script's answer, and not by being ended.
SCRIPT_SECONDS = ASK_SECONDS - 30.0
# What macOS answers when it is asked, with no person asked, whether the
# app's scripts may control another app: that they may not, and that it
# would have to ask (errAEEventNotPermitted, errAEEventWouldRequireUserConsent).
_NOT_PERMITTED, _WOULD_ASK = -1743, -1744
_SYSTEM_EVENTS = b"com.apple.systemevents"
_CORE_SERVICES = "/System/Library/Frameworks/CoreServices.framework/CoreServices"


@dataclass(frozen=True)
class Looked:
    """What a look found. Each is None where it could not be told."""

    # macOS's own two answers.
    accessibility: bool | None = None
    screen_recording: bool | None = None
    # Whether each was then done: the front window read, a picture taken.
    # None for a look that only asked for the answers.
    read_a_window: bool | None = None
    took_a_picture: bool | None = None
    # The picture, as a PNG, where one was taken. Held here and nowhere else.
    picture: bytes | None = None
    # Whether macOS lets the app into all three folders, and lets its
    # scripts control System Events. None where that was not looked at.
    folders: bool | None = None
    scripts: bool | None = None
    # macOS says it would have to ask a person about scripts: it has not
    # been asked, or what it was told is no longer this program's.
    scripts_unasked: bool = False
    # Why the driver could not be asked, in a look through it.
    why: str | None = None


# ── From the app or the daemon: start a look ─────────────────────────────────


def command(what: str, also: Sequence[str] = (), driver: str | None = None) -> list[str]:
    """The command that makes one look in a process of its own."""
    argv = [*packaged.script_command(LOOK), what, ",".join(also) or "-", driver or "-"]
    if not packaged.is_packaged():
        argv += [entry for entry in sys.path if isinstance(entry, str) and entry]
    return argv


def seconds_for(what: str) -> float:
    if what == GRANTS:
        return GRANTS_SECONDS
    return PROVE_SECONDS if what == PROVE else ASK_SECONDS


def read_answer(output: bytes | str) -> Looked | None:
    """What a look printed, or None for one that printed no answer."""
    text = output.decode("utf-8", "replace") if isinstance(output, bytes) else output
    for line in reversed(text.splitlines()):
        try:
            said = json.loads(line)
        except ValueError:
            continue
        if isinstance(said, dict):
            break
    else:
        return None

    def yes_or_no(name: str) -> bool | None:
        value = said.get(name)
        return value if isinstance(value, bool) else None

    picture: bytes | None = None
    if isinstance(said.get("picture"), str):
        with contextlib.suppress(binascii.Error, ValueError):
            picture = base64.b64decode(said["picture"], validate=True)
    why = said.get("why")
    return Looked(
        accessibility=yes_or_no("accessibility"),
        screen_recording=yes_or_no("screen_recording"),
        read_a_window=yes_or_no("read_a_window"),
        took_a_picture=yes_or_no("took_a_picture"),
        picture=picture or None,
        folders=yes_or_no(FOLDERS),
        scripts=yes_or_no(SCRIPTS),
        scripts_unasked=said.get("scripts_unasked") is True,
        why=why if isinstance(why, str) else None,
    )


def look(
    what: str = GRANTS,
    also: Sequence[str] = (),
    driver: str | None = None,
    *,
    run: Any = subprocess.run,
) -> Looked | None:
    """Make one look and wait for it. None where the look could not be
    made, or said nothing."""
    try:
        done = run(
            command(what, also, driver),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=seconds_for(what),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("A look at what macOS allows could not be made: %s", exc)
        return None
    if done.returncode != 0:
        said = done.stderr.decode("utf-8", "replace").strip()[-300:]
        logger.warning("A look at what macOS allows ended with %d: %s", done.returncode, said)
        return None
    return read_answer(done.stdout)


async def look_within(seconds: float, driver: str | None = None) -> Looked | None:
    """The two answers, for a caller on an event loop (the daemon), within
    `seconds`. A process of its own and no worker thread: it is waited for
    on the way to a connection, behind nothing else."""
    try:
        started = await asyncio.create_subprocess_exec(
            *command(GRANTS, (), driver),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError as exc:
        logger.warning("A look at what macOS allows could not be made: %s", exc)
        return None
    try:
        async with asyncio.timeout(seconds):
            output, _errors = await started.communicate()
    except (TimeoutError, asyncio.CancelledError):
        with contextlib.suppress(ProcessLookupError):
            started.kill()
        with contextlib.suppress(Exception):
            await started.wait()
        raise
    if started.returncode != 0:
        return None
    return read_answer(output)


def macos_version(run: Any = subprocess.run) -> tuple[int, int]:
    """This Mac's version of macOS, as its own `sw_vers` tells it: what a
    program is told depends on what it was built for. (0, 0) where that
    could not be read."""
    try:
        said = run(
            ["/usr/bin/sw_vers", "-productVersion"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return (0, 0)
    return version_of(said)


def version_of(said: str) -> tuple[int, int]:
    parts = said.strip().split(".")
    try:
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except (ValueError, IndexError):
        return (0, 0)


def open_settings(page: str, run: Any = subprocess.run) -> bool:
    """Open System Settings on the page for one of SETTINGS. Whether macOS
    took the address."""
    try:
        opened = run(
            ["/usr/bin/open", SETTINGS[page]],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired, KeyError):
        return False
    return bool(opened.returncode == 0)


# ── In the look's own process ────────────────────────────────────────────────


def answer(what: str, also: str, driver: str) -> int:
    """Make the look `what` here, in the process that was started for it,
    and print what it found as one line of JSON."""
    path = None if driver == "-" else driver
    found: dict[str, Any]
    if what == GRANTS:
        # What macOS answers with nobody asked. The folders only where
        # the look is told to: listing one is what has macOS ask, until
        # it has its answer. Never a script, which asks the same way.
        found = {**_the_two_answers(), **_scripts_quietly()}
        if FOLDERS in also.split(","):
            found[FOLDERS] = _into_the_folders()
    elif what == PROVE:
        packaged.restore_environment_for_children()
        found = asyncio.run(_through_the_driver(path))
    elif what == ASK_CONTROL:
        # One question a look, and nothing else looked at beside it.
        found = _ask_to_control()
    elif what == ASK_SEE:
        found = _ask_to_see()
    elif what == ASK_FOLDERS:
        found = {FOLDERS: _into_the_folders()}
    elif what == ASK_SCRIPTS:
        found = {SCRIPTS: _scripts_may()}
    else:
        print(f"no look is named {what!r}", file=sys.stderr)
        return 2
    print(json.dumps(found, sort_keys=True), flush=True)
    return 0


def _the_two_answers() -> dict[str, Any]:
    """What macOS says now, to a process that was told nothing before."""
    from ApplicationServices import (  # type: ignore[import-not-found]
        AXIsProcessTrusted,
    )
    from Quartz import CGPreflightScreenCaptureAccess  # type: ignore[import-not-found]

    return {
        "accessibility": bool(AXIsProcessTrusted()),
        "screen_recording": bool(CGPreflightScreenCaptureAccess()),
    }


def _ask_to_control() -> dict[str, Any]:
    """Have macOS show its question for controlling the computer, which
    also puts the app in that list of System Settings."""
    import time

    from ApplicationServices import (  # type: ignore[import-not-found]
        AXIsProcessTrustedWithOptions,
        kAXTrustedCheckOptionPrompt,
    )

    allowed = bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))
    if not allowed:
        time.sleep(ASKED_SECONDS)
    return {"accessibility": allowed}


def _ask_to_see() -> dict[str, Any]:
    import time

    from Quartz import CGRequestScreenCaptureAccess  # type: ignore[import-not-found]

    allowed = bool(CGRequestScreenCaptureAccess())
    if not allowed:
        time.sleep(ASKED_SECONDS)
    return {"screen_recording": allowed}


def _into_the_folders(home: Path | None = None) -> bool:
    """Whether macOS lets the app list each of the three folders. Where it
    was not asked yet, this is what asks: macOS shows its question for
    each, and the look waits for the answers. A folder that is not there
    is none macOS refused."""
    allowed = True
    for name in THE_FOLDERS:
        try:
            os.listdir((home or Path.home()) / name)
        except PermissionError:
            allowed = False
        except OSError:
            continue
    return allowed


def _scripts_quietly(library: Any = None) -> dict[str, Any]:
    """What macOS says of the app's scripts controlling System Events
    when it is told not to ask a person: `scripts` true or false where it
    has an answer, `scripts_unasked` where it would have to ask, and
    nothing where it can't say. It can't while System Events is not
    running, which it mostly is not: it runs for a few minutes after a
    script used it. So this confirms or takes back an answer; it is no
    way to have one from the start."""
    import ctypes

    try:
        services = library or ctypes.CDLL(_CORE_SERVICES)
        create, ask, dispose = (
            services.AECreateDesc,
            services.AEDeterminePermissionToAutomateTarget,
            services.AEDisposeDesc,
        )
    except (OSError, AttributeError):
        return {}

    def four(letters: bytes) -> int:
        return int.from_bytes(letters, "big")

    create.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_long, ctypes.c_void_p]
    create.restype = ctypes.c_int16
    ask.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_ubyte]
    ask.restype = ctypes.c_int32
    dispose.argtypes = [ctypes.c_void_p]
    dispose.restype = ctypes.c_int16
    # Room for macOS's description of the app that is asked about, which
    # is twelve bytes as its header packs it, and sixteen unpacked.
    target = ctypes.create_string_buffer(16)
    named = create(four(b"bund"), _SYSTEM_EVENTS, len(_SYSTEM_EVENTS), target)
    if named != 0:
        return {}
    try:
        # Any event, to that app, and the last word is "do not ask".
        status = int(ask(target, four(b"****"), four(b"****"), 0))
    finally:
        dispose(target)
    if status == 0:
        return {SCRIPTS: True}
    if status == _NOT_PERMITTED:
        return {SCRIPTS: False}
    return {"scripts_unasked": True} if status == _WOULD_ASK else {}


def _scripts_may(run: Any = subprocess.run) -> bool | None:
    """Whether macOS lets the app's scripts control System Events, by
    having one ask it something, as Otto's do. Where macOS was not asked
    yet, this is what asks. None where the script failed for another
    reason than a no."""
    try:
        done = run(
            ["/usr/bin/osascript", "-e", _SCRIPT],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=SCRIPT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode == 0:
        return True
    return False if _NOT_ALLOWED in done.stderr else None


def windows_to_read(listed: dict[str, Any]) -> list[dict[str, Any]]:
    """The windows `list_windows` gave, in the order a proof tries them:
    ordinary windows (layer 0) from the front, by the driver's own count,
    and then the others (the app's own window, which floats above them,
    the menu bar), also from the front. A desktop can have no ordinary
    window open."""
    structured = listed.get("structuredContent")
    windows = structured.get("windows") if isinstance(structured, dict) else None
    placed = [
        window
        for window in (windows if isinstance(windows, list) else [])
        if isinstance(window, dict)
        and isinstance(window.get("pid"), int)
        and isinstance(window.get("window_id"), int)
        and isinstance(window.get("z_index"), int)
    ]
    placed.sort(key=lambda window: window["z_index"], reverse=True)
    ordinary = [window for window in placed if window.get("layer", 0) == 0]
    others = [window for window in placed if window.get("layer", 0) != 0]
    return [*ordinary, *others]


def front_window(listed: dict[str, Any]) -> dict[str, Any] | None:
    """The window in front, of those `list_windows` gave: None where it
    listed none it could place."""
    return next(iter(windows_to_read(listed)), None)


def picture_in(result: dict[str, Any]) -> str | None:
    """The picture a tool's answer holds, as it came (base64 of a PNG)."""
    content = result.get("content")
    for item in content if isinstance(content, list) else []:
        if isinstance(item, dict) and item.get("type") == "image":
            data = item.get("data")
            if isinstance(data, str) and data:
                return data
    return None


def _answered(result: dict[str, Any]) -> bool:
    return not result.get("isError")


async def _through_the_driver(driver: str | None, bridge: Any = None) -> dict[str, Any]:
    """Start computer use's driver as the daemon starts it, ask it what
    macOS allows, and do what a chat's computer use does first: read the
    window in front, take a picture of the screen."""
    from .computer_use import CuaDriverBridge, DriverUnavailable, offered_tools
    from .computer_use.mcp_client import McpError

    found: dict[str, Any] = {
        "accessibility": None,
        "screen_recording": None,
        "read_a_window": None,
        "took_a_picture": None,
    }
    if bridge is None:
        bridge = CuaDriverBridge(tools=offered_tools(enable_clipboard=False), binary=driver)
    try:
        await bridge.snapshot()
        said = await bridge.call_tool("check_permissions", {"prompt": False}, timeout=CALL_SECONDS)
        structured = said.get("structuredContent")
        if not _answered(said) or not isinstance(structured, dict):
            found["why"] = "cua-driver did not say what macOS allows"
            return found
        found["accessibility"] = structured.get("accessibility") is True
        found["screen_recording"] = structured.get("screen_recording") is True
        if found["accessibility"]:
            found["read_a_window"] = False
            listed = await bridge.call_tool(
                "list_windows", {"on_screen_only": True}, timeout=CALL_SECONDS
            )
            windows = windows_to_read(listed) if _answered(listed) else []
            if not windows:
                # Nothing on the screen (every window is minimized, or
                # none is open on this desktop): one that is not on the
                # screen is read through accessibility just the same.
                listed = await bridge.call_tool(
                    "list_windows", {"on_screen_only": False}, timeout=CALL_SECONDS
                )
                windows = windows_to_read(listed) if _answered(listed) else []
            for window in windows[:WINDOWS_TRIED]:
                try:
                    read = await bridge.call_tool(
                        "get_window_state",
                        {
                            "pid": window["pid"],
                            "window_id": window["window_id"],
                            "include_screenshot": False,
                            "max_elements": 5,
                        },
                        timeout=READ_SECONDS,
                    )
                except TimeoutError:
                    # This window gave nothing in time, and the driver is
                    # being stopped for it: no other is tried.
                    break
                if _answered(read):
                    found["read_a_window"] = True
                    break
        if found["screen_recording"]:
            taken = await bridge.call_tool(
                "get_desktop_state", {"max_image_dimension": PICTURE_PIXELS}, timeout=CALL_SECONDS
            )
            picture = picture_in(taken) if _answered(taken) else None
            found["took_a_picture"] = picture is not None
            if picture is not None:
                found["picture"] = picture
    except (DriverUnavailable, McpError, TimeoutError) as exc:
        found["why"] = str(exc) or type(exc).__name__
    finally:
        await bridge.close()
    return found


__all__ = [
    "ASK_CONTROL",
    "ASK_FOLDERS",
    "ASK_SCRIPTS",
    "ASK_SEE",
    "FOLDERS",
    "GRANTS",
    "LOOK",
    "PROVE",
    "SCRIPTS",
    "SETTINGS",
    "Looked",
    "answer",
    "command",
    "front_window",
    "look",
    "look_within",
    "macos_version",
    "open_settings",
    "picture_in",
    "read_answer",
    "version_of",
    "windows_to_read",
]
