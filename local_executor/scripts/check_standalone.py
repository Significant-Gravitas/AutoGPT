#!/usr/bin/env python3
"""Prove a standalone `autogpt-shim` that scripts/build_standalone.py made.

    python scripts/check_standalone.py dist/autogpt-shim-<version>-<target>.tar.gz

It unpacks the archive and runs the program inside it, on this machine,
with nothing of this machine's Python reachable: the build reports what it
holds (`--packaged-helper self-check`) and runs the commands a person runs
first. It fails when the archive has grown past --max-megabytes, so a new
dependency that would make the download much larger is seen in review.

On Linux, --container runs the same program in a container image as well:
one with no Python at all and the oldest C library the build supports. The
image needs no network, and gets none.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

from build_standalone import NAME, PYTHON, ROOT, TARGETS

# The download's size, which the setup card's command is to fetch. The
# builds are 18 to 23 MB; computer use's driver, which is larger than that
# on its own, is not part of them.
MAX_MEGABYTES = 32.0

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

failures: list[str] = []


def expect(condition: bool, message: str) -> None:
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        failures.append(message)


def pyproject_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def target_of(archive: Path, version: str) -> str:
    """The target in the archive's name, which must be one the build makes."""
    for target in TARGETS:
        suffix = ".zip" if target.startswith("windows-") else ".tar.gz"
        if archive.name == f"{NAME}-{version}-{target}{suffix}":
            return target
    raise SystemExit(
        f"{archive.name} is not named {NAME}-{version}-<target>, for a target of {sorted(TARGETS)}"
    )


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
    env = dict(os.environ)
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
            f"printf '%s\\n' \"{name} $*\" >> '{asked}'\n"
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


def check_report(
    report: dict, version: str, system: str, where: str, inherited: dict[str, str]
) -> None:
    """What `--packaged-helper self-check` printed. `inherited` is what a
    program the build starts should still find of the library settings:
    the ones the build itself was started with."""
    expect(report.get("packaged") is True, f"{where}: it runs as the packaged build")
    expect(report.get("version") == version, f"{where}: its version is {version}")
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
        report.get("started_again") == f"{NAME} {version}",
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


def check_on_this_machine(folder: Path, version: str, system: str, scratch: Path) -> None:
    env, at_home, work, marker = hostile_environment(scratch)
    shim = str(program(folder))
    where = "this machine"

    shown = run([shim, "--version"], env=env, cwd=work)
    expect(
        shown.returncode == 0 and shown.stdout.strip() == f"{NAME} {version}",
        f"{where}: --version says {NAME} {version} (got {shown.stdout.strip()!r} {shown.stderr[-300:]!r})",
    )

    checked = run([shim, "--packaged-helper", "self-check"], env=env, cwd=work)
    expect(checked.returncode == 0, f"{where}: the self-check runs ({checked.stderr[-800:]!r})")
    if checked.returncode == 0:
        print(checked.stdout, flush=True)
        inherited = {"LD_LIBRARY_PATH": THEIR_LIBRARY_PATH} if system == "linux" else {}
        check_report(json.loads(checked.stdout), version, system, where, inherited)

    doctor = run([shim, "--allowed-root", str(work), "doctor"], env=at_home, cwd=work)
    expect(
        "folder_browser" in doctor.stdout and "Traceback" not in doctor.stdout + doctor.stderr,
        f"{where}: doctor runs ({doctor.stdout[-300:]!r} {doctor.stderr[-300:]!r})",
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
        expect(
            " -m autogpt_local_executor" not in entry,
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

    expect(not marker.exists(), f"{where}: nothing of this machine's Python settings was read")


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


def check_in_container(folder: Path, version: str, image: str) -> None:
    """Run the program in `image`, which holds no Python and gets no
    network: the oldest C library the build supports, or a current one."""
    where = image.split("@")[0]
    docker = ["docker", "run", "--rm", "--network", "none", "-v", f"{folder}:/opt/{NAME}:ro"]
    env = dict(os.environ)
    python = run(
        [*docker, image, "sh", "-c", "command -v python3 python || echo none"], env=env, cwd=folder
    )
    expect(python.stdout.strip() == "none", f"{where}: the image holds no Python")
    shim = f"/opt/{NAME}/{NAME}"
    shown = run([*docker, image, shim, "--version"], env=env, cwd=folder)
    expect(
        shown.returncode == 0 and shown.stdout.strip() == f"{NAME} {version}",
        f"{where}: --version says {NAME} {version} (got {shown.stdout.strip()!r} {shown.stderr[-600:]!r})",
    )
    checked = run([*docker, image, shim, "--packaged-helper", "self-check"], env=env, cwd=folder)
    expect(checked.returncode == 0, f"{where}: the self-check runs ({checked.stderr[-800:]!r})")
    if checked.returncode == 0:
        check_report(json.loads(checked.stdout), version, "linux", where, {})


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
    args = parser.parse_args()
    archive: Path = args.archive.resolve()
    version = pyproject_version()
    target = target_of(archive, version)
    system = target.split("-")[0]

    megabytes = archive.stat().st_size / 1_000_000
    expect(
        megabytes <= args.max_megabytes,
        f"the download is {megabytes:.1f} MB, within {args.max_megabytes:g} MB",
    )
    digest = sha256(archive)
    recorded = Path(f"{archive}.sha256")
    expect(
        recorded.is_file() and recorded.read_bytes() == f"{digest}  {archive.name}\n".encode(),
        f"{recorded.name} gives the archive's SHA-256",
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
        check_on_this_machine(folder, version, system, scratch)
        for image in args.container:
            check_in_container(folder, version, image)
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
