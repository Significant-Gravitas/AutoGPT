#!/usr/bin/env python3
"""Prove a standalone `autogpt-shim` that scripts/build_standalone.py made.

    python scripts/check_standalone.py dist/autogpt-shim-<target>.tar.gz

It unpacks the archive and runs the program inside it, on this machine,
with nothing of this machine's Python reachable: the build reports what it
holds (`--packaged-helper self-check`) and runs the commands a person runs
first. It fails when the archive has grown past --max-megabytes, so a new
dependency that would make the download much larger is seen in review.

--release <tag> is for a build that was made with it: the build must then
name that release after its version. Without it, the build must name none.

A Windows build holds the tray program as well, which is run for real: it
must be a windowed program, start, say what it shows, keep to one copy,
and quit when asked with nothing left running, and no console window may
appear in all that time. The other builds must hold no tray program.

On Linux, --container runs the same program in a container image as well:
one with no Python at all and the oldest C library the build supports. The
image needs no network, and gets none.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import zipfile
from collections.abc import Callable
from pathlib import Path

from build_standalone import (
    DRIVER,
    DRIVER_FOLDER,
    NAME,
    PYTHON,
    RELEASE_FILE,
    RELEASE_TAG,
    ROOT,
    TARGETS,
    TRAY,
    archive_name,
    has_tray,
)

# The download's size, which the setup card's command fetches. The
# builds are 33 to 43 MB: the shim and its Python are 18 to 23 MB of that,
# and computer use's driver the rest.
MAX_MEGABYTES = 48.0

# The longest path inside the archive, from `autogpt-shim/` down. Windows
# without its long-path setting stops at 260 characters for a whole path,
# and an install's folder under a person's profile takes 80 or so of them.
MAX_PATH_CHARACTERS = 120

# Who made the driver's programs, as their signatures say: the certificate's
# name on Windows, and the Apple team on macOS.
DRIVER_MAKER = "Cua AI, Inc."
DRIVER_MAKER_APPLE_TEAM = "YCK386LBJ7"
# What else the driver's wheel holds, which a build leaves out: the library
# for Python programs, and the package that loads it.
NOT_OF_THE_DRIVER = ("libcua_driver_sdk", "cua_driver_sdk", "_native")

TEMPLATES = ["launchd.plist.template", "systemd.service.template", "taskscheduler.xml.template"]
KEYCHAINS = {
    "linux": "keyring.backends.SecretService",
    "macos": "keyring.backends.macOS",
    "windows": "keyring.backends.Windows",
}
# The keychain a build machine of each OS has, which keyring must list.
VIABLE_KEYRINGS = {
    "macos": "keyring.backends.macOS.Keyring",
    "windows": "keyring.backends.Windows.WinVaultKeyring",
}
MACOS_NAMES = ["AXIsProcessTrustedWithOptions", "CGRequestScreenCaptureAccess", "NSPasteboard"]
# The library path the build is started with on this machine (Linux).
THEIR_LIBRARY_PATH = "/opt/their-own-libraries"
# What a Windows program's file says it is (IMAGE_SUBSYSTEM_*): a windowed
# one, which Windows gives no console, or a console program.
WINDOWED, CONSOLE = 2, 3
# The windows a program's console shows as: the console host's own, Windows
# Terminal's, and the stand-in a console has under a terminal.
CONSOLE_WINDOWS = ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow")
# A platform nothing answers at, for the tray program to be started for:
# it has no sign-in there, and says so.
NO_PLATFORM = "http://127.0.0.1:9"
# What the tray's menu holds for a computer that isn't signed in.
SIGNED_OUT_MENU = [
    "Not signed in.",
    "Sign in…",
    "Pause",
    "Computer use",
    "Open logs",
    "Start at login",
    "Quit",
]

failures: list[str] = []


def expect(condition: bool, message: str) -> None:
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        failures.append(message)


def pyproject_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def target_of(archive: Path) -> str:
    """The target in the archive's name, which must be one the build makes."""
    for target in TARGETS:
        if archive.name == archive_name(target):
            return target
    raise SystemExit(
        f"{archive.name} is not named {NAME}-<target>, for a target of {sorted(TARGETS)}"
    )


def says(version: str, release: str | None) -> str:
    """What `--version` prints: the version, and the release the build was
    made for after it."""
    return f"{NAME} {version} ({release})" if release else f"{NAME} {version}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack(archive: Path, into: Path) -> Path:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(into)
    else:
        with tarfile.open(archive) as bundle:
            # Refuses a member that would land outside `into`.
            bundle.extractall(into, filter="data")
    return into / NAME


def program(folder: Path) -> Path:
    return folder / (f"{NAME}.exe" if sys.platform == "win32" else NAME)


def hostile_environment(scratch: Path) -> tuple[dict[str, str], dict[str, str], Path, Path]:
    """An environment that would mislead a program running on this
    machine's Python, the same with a home folder of its own (for the
    commands that write under it), and the folder to run in: one that
    holds modules a Python started there would import first.

    The first keeps the account's own home, where macOS looks for the
    keychain the build is asked to reach."""
    home = scratch / "home"
    work = scratch / "work"
    traps = scratch / "traps"
    for folder in (home, work, traps):
        folder.mkdir()
    marker = scratch / "a-trap-ran"
    trap = f"open({str(marker)!r}, 'w').close()\n"
    for name in ("sitecustomize.py", "usercustomize.py"):
        (traps / name).write_text(trap, encoding="utf-8")
    for name in ("json.py", "keyring.py", "tkinter.py", "encodings.py"):
        (work / name).write_text(trap, encoding="utf-8")
    # None of the shim's own settings from the shell this is run in: one
    # that names a driver, say, would have the build report that driver and
    # not the one it holds.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith("AUTOGPT_SHIM_")
    }
    env.update(
        PYTHONHOME=str(scratch / "no-such-python"),
        PYTHONPATH=str(traps),
        PYTHONSTARTUP=str(traps / "sitecustomize.py"),
        PYTHONINSPECT="1",
    )
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        env.pop(name, None)
    # No display and no session bus: on Linux the consent dialog then has
    # nowhere to show, and there is no Secret Service, whose locked keyring
    # on a desktop would hold the look for a keychain until it is unlocked.
    for name in (
        "VIRTUAL_ENV",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_RUNTIME_DIR",
        "LD_LIBRARY_PATH",
        "LD_LIBRARY_PATH_ORIG",
    ):
        env.pop(name, None)
    if sys.platform.startswith("linux"):
        # A library path of the person's own, which what the build starts
        # must get back as it was. (GitHub's runners set one for their
        # Python, too.)
        env["LD_LIBRARY_PATH"] = THEIR_LIBRARY_PATH
    at_home = dict(env)
    at_home.update(
        HOME=str(home),
        USERPROFILE=str(home),
        APPDATA=str(home / "AppData" / "Roaming"),
        LOCALAPPDATA=str(home / "AppData" / "Local"),
    )
    if sys.platform != "win32":
        at_home["PATH"] = str(_no_service_manager(scratch)) + os.pathsep + env.get("PATH", "")
    return env, at_home, work, marker


def _no_service_manager(scratch: Path) -> Path:
    """A folder to put first on PATH, with a `launchctl` and a `systemctl`
    that say no service is there and write down what they were asked.

    A home folder of its own doesn't keep `install` from this account's
    services: on macOS it asks launchd, by the account's own ID, about a
    service under the shim's earlier label, and unloads one it finds. On a
    developer's Mac that would stop a shim they run."""
    folder = scratch / "no-service-manager"
    folder.mkdir()
    asked = scratch / "service-manager-asked"
    for name in ("launchctl", "systemctl"):
        stand_in = folder / name
        stand_in.write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' \"{name} $*\" >> {shlex.quote(str(asked))}\n"
            "echo 'Could not find service' >&2\n"
            "exit 113\n",
            encoding="utf-8",
        )
        stand_in.chmod(0o755)
    return folder


def run(command: list[str], *, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


def driver_version() -> str:
    """The cua-driver the package pins for computer use."""
    with (ROOT / "pyproject.toml").open("rb") as file:
        extra = tomllib.load(file)["project"]["optional-dependencies"]["computer-use"]
    (pin,) = (line for line in extra if line.startswith(f"{DRIVER}=="))
    return pin.split("==")[1].split(";")[0].strip()


def driver_programs(system: str) -> list[str]:
    """The files of the driver a build holds."""
    if system == "windows":
        return [f"{DRIVER}-uia.exe", f"{DRIVER}.exe"]
    return [DRIVER]


def check_report(
    report: dict,
    version: str,
    release: str | None,
    system: str,
    where: str,
    inherited: dict[str, str],
    *,
    driver_starts: bool,
) -> None:
    """What `--packaged-helper self-check` printed. `inherited` is what a
    program the build starts should still find of the library settings:
    the ones the build itself was started with. `driver_starts` says
    whether cua-driver can start where this ran: on Linux it needs the X11
    libraries of a desktop, which an image with nothing in it lacks."""
    expect(report.get("packaged") is True, f"{where}: it runs as the packaged build")
    expect(report.get("version") == version, f"{where}: its version is {version}")
    expect(
        report.get("release") == release,
        f"{where}: the release it was made for is {release or 'none'} "
        f"(it says {report.get('release')!r})",
    )
    expect(report.get("python") == PYTHON, f"{where}: it runs on its own Python {PYTHON}")
    expect(report.get("templates") == TEMPLATES, f"{where}: it holds the autostart templates")
    expect(bool(report.get("tcl")), f"{where}: Tcl starts, for the consent dialog")
    expect(report.get("tk_library") is True, f"{where}: it holds Tk's files")
    expect(report.get("keychain") == KEYCHAINS[system], f"{where}: it holds {KEYCHAINS[system]}")
    expect(bool(report.get("openssl")), f"{where}: it holds OpenSSL")
    expect(
        report.get("environment") == inherited,
        f"{where}: what it starts inherits the library settings the build was started with "
        f"({inherited}) and none of the build's own (found {report.get('environment')})",
    )
    expect(
        report.get("started_again") == says(version, release),
        f"{where}: it starts itself again (got {report.get('started_again')!r})",
    )
    look = report.get("keychain_look")
    if system == "linux":
        # Run with no session bus (hostile_environment, the container).
        expect(look == "none", f"{where}: the look for a keychain finds none ({look!r})")
    else:
        expect(look == "up", f"{where}: the look for a keychain finds one ({look!r})")
        expect(
            VIABLE_KEYRINGS[system] in report.get("keyrings", []),
            f"{where}: keyring lists {VIABLE_KEYRINGS[system]}",
        )
    if system == "macos":
        expect(report.get("macos") == MACOS_NAMES, f"{where}: it holds the macOS frameworks")
    driver = report.get("driver") or {}
    expect(
        driver.get("inside") is True and driver.get("runnable") is True,
        f"{where}: the {DRIVER} the shim finds is the build's own, and a program ({driver})",
    )
    if driver_starts:
        expect(
            driver.get("version") == f"{DRIVER} {driver_version()}",
            f"{where}: that driver starts and is {driver_version()} ({driver.get('version')!r})",
        )


def check_driver_files(folder: Path, target: str, system: str) -> None:
    """The driver as the archive holds it: its programs and nothing else of
    its wheel, for this build's architecture, with its maker's signature
    whole where the OS has one to check."""
    held = folder / DRIVER_FOLDER
    names = sorted(path.name for path in held.iterdir()) if held.is_dir() else []
    expect(
        names == driver_programs(system),
        f"{NAME}/{DRIVER_FOLDER.as_posix()} holds the driver's programs and no more ({names})",
    )
    strays = sorted(
        str(path.relative_to(folder))
        for path in folder.rglob("*")
        if path.is_file()
        and path.parent != held
        and "licenses" not in path.relative_to(folder).parts[:1]
        and (
            path.name.startswith(NOT_OF_THE_DRIVER)
            or path.relative_to(folder).parts[:2] == ("_internal", "cua_driver")
        )
    )
    expect(not strays, f"the build holds none of the driver's library for Python ({strays})")
    expect(
        any((folder / "licenses").glob(f"{DRIVER}-{driver_version()}/LICENSE*")),
        f"{NAME}/licenses holds the licence of {DRIVER} {driver_version()}",
    )
    if not held.is_dir():
        return
    env = dict(os.environ)
    if system == "macos":
        arch = TARGETS[target]["macos_arch"]
        for name in names:
            path = str(held / name)
            archs = run(["lipo", "-archs", path], env=env, cwd=folder)
            expect(
                archs.stdout.split() == [arch],
                f"{name} is for {arch} alone (lipo says {archs.stdout.strip()!r})",
            )
            verified = run(["codesign", "--verify", "--strict", path], env=env, cwd=folder)
            shown = run(["codesign", "--display", "--verbose=2", path], env=env, cwd=folder)
            expect(
                verified.returncode == 0
                and f"TeamIdentifier={DRIVER_MAKER_APPLE_TEAM}" in shown.stderr,
                f"{name} carries its maker's signature, unbroken "
                f"({verified.stderr.strip()!r} {shown.stderr[-300:]!r})",
            )
    elif system == "windows":
        for name in names:
            # Single quotes: the path is PowerShell text, with any quote doubled.
            quoted = str(held / name).replace("'", "''")
            signed = run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    f"$s = Get-AuthenticodeSignature -LiteralPath '{quoted}'; "
                    '"$($s.Status)|$($s.SignerCertificate.Subject)"',
                ],
                env=env,
                cwd=folder,
            )
            status, _, subject = signed.stdout.strip().partition("|")
            expect(
                status == "Valid" and DRIVER_MAKER in subject,
                f"{name} carries its maker's signature, unbroken ({signed.stdout.strip()!r} "
                f"{signed.stderr[-300:]!r})",
            )


def check_on_this_machine(
    folder: Path, version: str, release: str | None, system: str, scratch: Path, *, tray: bool
) -> None:
    env, at_home, work, marker = hostile_environment(scratch)
    shim = str(program(folder))
    where = "this machine"

    shown = run([shim, "--version"], env=env, cwd=work)
    expect(
        shown.returncode == 0 and shown.stdout.strip() == says(version, release),
        f"{where}: --version says {says(version, release)} "
        f"(got {shown.stdout.strip()!r} {shown.stderr[-300:]!r})",
    )

    checked = run([shim, "--packaged-helper", "self-check"], env=env, cwd=work)
    expect(checked.returncode == 0, f"{where}: the self-check runs ({checked.stderr[-800:]!r})")
    if checked.returncode == 0:
        print(checked.stdout, flush=True)
        inherited = {"LD_LIBRARY_PATH": THEIR_LIBRARY_PATH} if system == "linux" else {}
        check_report(
            json.loads(checked.stdout),
            version,
            release,
            system,
            where,
            inherited,
            driver_starts=True,
        )

    doctor = run([shim, "--allowed-root", str(work), "doctor"], env=at_home, cwd=work)
    expect(
        "folder_browser" in doctor.stdout and "Traceback" not in doctor.stdout + doctor.stderr,
        f"{where}: doctor runs ({doctor.stdout[-300:]!r} {doctor.stderr[-300:]!r})",
    )
    named = says(version, release).removeprefix(f"{NAME} ")
    expect(
        any(
            line.startswith("[INFO] autogpt-shim") and line.rstrip().endswith(f"  {named}")
            for line in doctor.stdout.splitlines()
        ),
        f"{where}: doctor says which shim it is: {named} ({doctor.stdout[:200]!r})",
    )

    # With computer use asked for, doctor has the driver report on itself:
    # the driver it finds with no setting naming one, which is the build's.
    # (What doctor makes of the rest is the machine's business: a build
    # machine has no desktop to use.)
    wanting = dict(at_home, AUTOGPT_SHIM_ENABLE_COMPUTER_USE="true")
    with_driver = run([shim, "--allowed-root", str(work), "doctor"], env=wanting, cwd=work)
    held = str(folder / DRIVER_FOLDER / driver_programs(system)[-1])
    said = f"{driver_version()} at "
    expect(
        any(
            "cua-driver" in line
            and said in line
            and os.path.normcase(held) in os.path.normcase(line)
            for line in with_driver.stdout.splitlines()
        )
        and "Traceback" not in with_driver.stdout + with_driver.stderr,
        f"{where}: doctor finds the build's own {DRIVER} {driver_version()} "
        f"({with_driver.stdout[-600:]!r} {with_driver.stderr[-300:]!r})",
    )

    installed = run([shim, "--allowed-root", str(work), "install"], env=at_home, cwd=work)
    entry = _autostart_entry(Path(at_home["HOME"]), system)
    expect(
        installed.returncode == 0 and entry is not None,
        f"{where}: install writes the autostart entry ({installed.stdout[-300:]!r} "
        f"{installed.stderr[-300:]!r})",
    )
    if entry is not None:
        # Windows keeps a path's case as it was typed, and compares without it.
        expect(
            os.path.normcase(shim) in os.path.normcase(entry),
            f"{where}: the autostart entry starts this program, with no Python in its command",
        )
        # The three files spell a command's arguments differently: one
        # line in the systemd unit, one <string> each in the launchd plist,
        # and in the Task Scheduler's XML an <Arguments> element that would
        # begin with it.
        expect(
            not any(
                spelled in entry
                for spelled in (
                    " -m autogpt_local_executor",
                    "<string>-m</string>",
                    ">-m autogpt_local_executor",
                )
            ),
            f"{where}: the autostart entry has no `-m autogpt_local_executor`",
        )
    asked = scratch / "service-manager-asked"
    asked_for = asked.read_text(encoding="utf-8").splitlines() if asked.exists() else []
    if system == "macos":
        # It asks launchd about its earlier label, and is told there is none.
        expect(
            bool(asked_for) and all(line.startswith("launchctl print ") for line in asked_for),
            f"{where}: install asked only the stand-in for launchd, and unloaded nothing "
            f"({asked_for})",
        )
    else:
        expect(not asked_for, f"{where}: install ran no service manager ({asked_for})")

    unnamed = run([shim, "--packaged-helper", "no-such-helper"], env=env, cwd=work)
    expect(unnamed.returncode == 2, f"{where}: a helper it doesn't have is refused")
    if system == "linux":
        # No display in this environment, so the dialog can't show, and
        # must say so and not approve.
        dialog = run([shim, "--packaged-helper", "consent-dialog", "T", "M"], env=env, cwd=work)
        expect(
            dialog.returncode != 0 and "approved" not in dialog.stdout,
            f"{where}: with no display the consent dialog approves nothing",
        )
        expect("no display" in dialog.stderr, f"{where}: and Tk says there is no display")

    if tray:
        check_tray(folder, at_home, work, scratch)
    else:
        held = sorted(path.name for path in folder.glob(f"{TRAY}*"))
        expect(not held, f"{NAME}/ holds no tray program, which this OS has none of yet ({held})")

    expect(not marker.exists(), f"{where}: nothing of this machine's Python settings was read")


def subsystem(file: Path) -> int:
    """What kind of program a Windows `.exe` says it is, in its header."""
    data = file.read_bytes()[:4096]
    (header,) = struct.unpack_from("<I", data, 0x3C)
    # After the signature (4 bytes) and the file header (20), at 68 in the
    # optional header, whichever of its two forms that has.
    (kind,) = struct.unpack_from("<H", data, header + 24 + 68)
    return kind


def console_windows() -> dict[int, str]:
    """Every console window there is to see on this desktop, by its handle,
    with the kind of window it is."""
    import ctypes

    user32 = ctypes.WinDLL("user32")
    found: dict[int, str] = {}

    def look(window: int, _unused: int) -> bool:
        name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(ctypes.c_void_p(window), name, 256)
        if name.value in CONSOLE_WINDOWS and user32.IsWindowVisible(ctypes.c_void_p(window)):
            found[window] = name.value
        return True

    each = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    user32.EnumWindows(each(look), None)
    return found


def until(holds: Callable[[], bool], seconds: float) -> bool:
    """Wait for `holds`, for `seconds` at most, and say whether it came."""
    give_up = time.monotonic() + seconds
    while not holds():
        if time.monotonic() >= give_up:
            return False
        time.sleep(0.1)
    return True


def ends(command: list[str], *, env: dict[str, str], cwd: Path, seconds: float) -> int | None:
    """Run a windowed program to its end and return its exit code, or None
    for one still running after `seconds`, which is then ended."""
    started = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL)
    try:
        return started.wait(seconds)
    except subprocess.TimeoutExpired:
        started.kill()
        started.wait()
        return None


def read_json(file: Path) -> dict:
    try:
        held = json.loads(file.read_bytes())
    except (OSError, ValueError):
        return {}
    return held if isinstance(held, dict) else {}


def running_from(folder: Path, *, env: dict[str, str]) -> list[str]:
    """The programs of the build in `folder` that are running."""
    quoted = str(folder).replace("'", "''")
    asked = run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
            f"$_.ExecutablePath.StartsWith('{quoted}', 'OrdinalIgnoreCase') }} | "
            'ForEach-Object { "$($_.Name) $($_.ProcessId)" }',
        ],
        env=env,
        cwd=folder,
    )
    return sorted(line.strip() for line in asked.stdout.splitlines() if line.strip())


def check_tray(folder: Path, at_home: dict[str, str], work: Path, scratch: Path) -> None:
    """The tray program, run as a person's sign-in runs it, on a desktop
    with nobody at it: for a platform it has no sign-in for, with a home
    folder and a folder of the shim's own in the scratch folder, and with
    keyring's backend that keeps nothing, so that this account's own
    Credential Manager is neither read nor written."""
    where = "the tray program"
    failed_before = len(failures)
    tray, shim = folder / f"{TRAY}.exe", program(folder)
    expect(tray.is_file(), f"{NAME}/ holds {TRAY}.exe beside {NAME}.exe")
    if not tray.is_file():
        return
    expect(
        subsystem(tray) == WINDOWED and subsystem(shim) == CONSOLE,
        f"{TRAY}.exe is a windowed program, which Windows gives no console, and {NAME}.exe "
        f"a console one ({subsystem(tray)}, {subsystem(shim)})",
    )
    env = dict(
        at_home,
        AUTOGPT_SHIM_FALLBACK_DIR=str(scratch / "own"),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    )
    platform = ["--platform-url", NO_PLATFORM]
    says = scratch / "own" / "tray" / "status.json"

    # First, that a console window is seen here when a program gets one:
    # without that, seeing none below would prove nothing.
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

    before = set(console_windows())
    appeared: dict[int, str] = {}
    said: dict = {}

    def settled() -> bool:
        appeared.update({w: kind for w, kind in console_windows().items() if w not in before})
        said.clear()
        said.update(read_json(says))
        return "Not signed in." in str(said.get("tooltip"))

    running = subprocess.Popen([str(tray), *platform], env=env, cwd=work, stdin=subprocess.DEVNULL)
    try:
        expect(
            until(settled, 120) and said.get("pid") == running.pid,
            f"{where} starts, runs the shim beside it and says what that found ({said})",
        )
        expect(
            (said.get("icon"), said.get("tooltip")) == ("disconnected", "AutoGPT\nNot signed in."),
            f"{where} shows the not-connected icon and says the computer isn't signed in",
        )
        menu = [row.get("label") for row in said.get("menu", [])]
        expect(menu == SIGNED_OUT_MENU, f"{where}'s menu is {SIGNED_OUT_MENU} ({menu})")
        import ctypes

        if ctypes.WinDLL("user32").FindWindowW("Shell_TrayWnd", None):
            expect(said.get("shown") is True, f"{where}'s icon is in the notification area")
        else:
            print("note  this desktop has no taskbar, so the icon itself was not drawn", flush=True)
        status = run([str(shim), *platform, "status"], env=env, cwd=work)
        expect(
            "This computer: Not signed in." in status.stdout,
            f"`{NAME} status` prints the same state ({status.stdout[:200]!r})",
        )
        again = ends([str(tray), *platform], env=env, cwd=work, seconds=60)
        expect(
            again == 0 and running.poll() is None and read_json(says).get("pid") == running.pid,
            f"a second start of {where} brings nothing up and exits 0 (exit {again})",
        )
        asked = ends([str(tray), "--quit"], env=env, cwd=work, seconds=90)
        try:
            ended: int | None = running.wait(60)
        except subprocess.TimeoutExpired:
            ended = None
        settled()
        expect(
            (asked, ended) == (0, 0) and not says.exists(),
            f"{where} quits when asked, with exit 0 (asked: {asked}, it: {ended})",
        )
    finally:
        if running.poll() is None:
            running.kill()
            running.wait()
    left: list[str] = []

    def nothing_left() -> bool:
        left[:] = running_from(folder, env=env)
        return not left

    until(nothing_left, 20)
    expect(not left, f"nothing {where} started is left running ({left})")
    expect(
        not appeared,
        f"no console window appeared while {where} ran, started the shim and quit "
        f"({sorted(appeared.values())})",
    )
    if len(failures) > failed_before:
        for log in sorted(Path(at_home["LOCALAPPDATA"]).rglob("*.log")):
            print(f"--- {log.name}\n{log.read_text(encoding='utf-8', errors='replace')[-3000:]}")


def _autostart_entry(home: Path, system: str) -> str | None:
    """The text of the file `install` wrote under `home`."""
    if system == "linux":
        found = sorted(home.glob(".config/systemd/user/*.service"))
        encoding = "utf-8"
    elif system == "macos":
        found = sorted(home.glob("Library/LaunchAgents/*.plist"))
        encoding = "utf-8"
    else:
        found = sorted(home.glob("AppData/Local/autogpt-local-executor/*.xml"))
        encoding = "utf-16"
    if len(found) != 1:
        return None
    return found[0].read_text(encoding=encoding)


def check_in_container(folder: Path, version: str, release: str | None, image: str) -> None:
    """Run the program in `image`, which holds no Python and gets no
    network: the oldest C library the build supports, or a current one."""
    where = image.split("@")[0]
    docker = ["docker", "run", "--rm", "--network", "none", "-v", f"{folder}:/opt/{NAME}:ro"]
    env = dict(os.environ)
    python = run(
        [*docker, image, "sh", "-c", "command -v python3 || command -v python || echo none"],
        env=env,
        cwd=folder,
    )
    expect(python.stdout.strip() == "none", f"{where}: the image holds no Python")
    shim = f"/opt/{NAME}/{NAME}"
    shown = run([*docker, image, shim, "--version"], env=env, cwd=folder)
    expect(
        shown.returncode == 0 and shown.stdout.strip() == says(version, release),
        f"{where}: --version says {says(version, release)} "
        f"(got {shown.stdout.strip()!r} {shown.stderr[-600:]!r})",
    )
    checked = run([*docker, image, shim, "--packaged-helper", "self-check"], env=env, cwd=folder)
    expect(checked.returncode == 0, f"{where}: the self-check runs ({checked.stderr[-800:]!r})")
    if checked.returncode == 0:
        # No X11 libraries in the image, so the driver is there and can't start.
        check_report(
            json.loads(checked.stdout), version, release, "linux", where, {}, driver_starts=False
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--max-megabytes", type=float, default=MAX_MEGABYTES)
    parser.add_argument(
        "--container",
        action="append",
        default=[],
        metavar="IMAGE",
        help="also run the build in this image with docker (Linux; may be given more than once)",
    )
    parser.add_argument(
        "--release",
        metavar="TAG",
        help="the release the build was made for (build_standalone.py --release), which it "
        "must name; without this, the build must name none",
    )
    args = parser.parse_args()
    release: str | None = args.release
    if release is not None and not RELEASE_TAG.fullmatch(release):
        parser.error(f"{release!r} is not a release's tag as a build records one")
    # A check's line quotes what the program printed. On Windows that can
    # hold a character this console's code page has none for, and the line
    # must still be printed.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    archive: Path = args.archive.resolve()
    version = pyproject_version()
    target = target_of(archive)
    system = target.split("-")[0]

    megabytes = archive.stat().st_size / 1_000_000
    expect(
        megabytes <= args.max_megabytes,
        f"the download is {megabytes:.1f} MB, within {args.max_megabytes:g} MB",
    )
    digest = sha256(archive)
    recorded = Path(f"{archive}.sha256")
    matches = recorded.is_file() and recorded.read_bytes() == f"{digest}  {archive.name}\n".encode()
    expect(matches, f"{recorded.name} gives the archive's SHA-256")
    if not matches:
        # Before anything of it is unpacked or run on this machine.
        raise SystemExit(
            f"\n{recorded.name} does not give the SHA-256 of {archive.name} ({digest}), "
            "so the archive was not unpacked or run."
        )

    # Resolved: the program reports its own path with links followed (macOS
    # keeps its temporary folders behind one) and Windows' short names spelled out.
    scratch = Path(tempfile.mkdtemp(prefix="autogpt-shim-check-")).resolve()
    try:
        folder = unpack(archive, scratch / "unpacked")
        expect(
            sorted(path.name for path in (scratch / "unpacked").iterdir()) == [NAME],
            f"the archive holds one folder, {NAME}/",
        )
        expect(program(folder).is_file(), f"{NAME}/ holds the program")
        expect((folder / "LICENSE").is_file(), f"{NAME}/ holds the licence")
        expect(
            any((folder / "licenses").glob("python-*/LICENSE.txt"))
            and any((folder / "licenses").glob("pydantic-core-*/*")),
            f"{NAME}/licenses holds Python's licence and the packages'",
        )
        empty = [path.name for path in (folder / "licenses").iterdir() if not any(path.iterdir())]
        expect(not empty, f"{NAME}/licenses has a licence for every package (none for {empty})")
        longest = max(
            (path.relative_to(scratch / "unpacked").as_posix() for path in folder.rglob("*")),
            key=len,
        )
        expect(
            len(longest) <= MAX_PATH_CHARACTERS,
            f"no path in the archive is over {MAX_PATH_CHARACTERS} characters "
            f"(the longest is {len(longest)}: {longest})",
        )
        recorded = folder / RELEASE_FILE
        expect(
            recorded.is_file() == (release is not None)
            and (release is None or recorded.read_bytes() == f"{release}\n".encode("ascii")),
            f"{NAME}/{RELEASE_FILE.as_posix()} "
            + (f"records the release {release}" if release else "is not there: no release"),
        )
        check_driver_files(folder, target, system)
        check_on_this_machine(folder, version, release, system, scratch, tray=has_tray(target))
        for image in args.container:
            check_in_container(folder, version, release, image)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"### {archive.name}\n\n{megabytes:.1f} MB, sha256 `{digest}`\n\n")
    if failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))
    print(f"\n{archive.name}: every check passed ({megabytes:.1f} MB)")


if __name__ == "__main__":
    main()
