#!/usr/bin/env python3
"""TRIAL (SECRT-3823), not for release: package two standalone builds with
Velopack's `vpk`, then install the first and update it to the second on the
machine this runs on, and write down what happened.

    python scripts/velopack_trial.py build --out dist-trial
    python scripts/velopack_trial.py pack --v1 dist-trial/v1/<archive> --v2 dist-trial/v2/<archive> --out trial
    python scripts/velopack_trial.py prove --out trial

`build` makes the standalone build twice, the second time with one line of
the program changed, and runs the build's own check on the first. `pack`
installs `vpk` (a .NET tool, so it needs the .NET SDK) into a folder
of its own unless --vpk names one, and leaves in `trial/`:

    v1/      the first version's installer and portable form
    feed/    what a release would hold after the second version: both full
             packages, the delta between them, the feed files, and the
             second version's installer and portable form
    work/    the two builds, unpacked, which `prove` compares installs with
    report-pack.md, report-prove.md, logs/

It is a trial's record and not a test: `prove` writes what it saw and
exits 0 unless it could not run at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parent.parent
NAME = "autogpt-shim"
PACK_ID = "AutoGPTShimTrial"
TITLE = "AutoGPT Shim Trial"
AUTHORS = "AutoGPT"
VPK_VERSION = "1.2.161"
VERSIONS = ("1.0.0", "1.0.1")
RELEASES = ("velopack-trial-v1.0.0", "velopack-trial-v1.0.1")
# Each target: the OS as vpk names it, and the runtime, which is also the
# channel: five targets on one release need five channels, since a
# channel's files have the same names whatever the processor.
VPK = {
    "windows-x86_64": ("win", "win-x64"),
    "linux-x86_64": ("linux", "linux-x64"),
    "linux-aarch64": ("linux", "linux-arm64"),
    "macos-arm64": ("osx", "osx-arm64"),
    "macos-x86_64": ("osx", "osx-x64"),
}
TRIAL_MODULE = ROOT / "autogpt_local_executor" / "velopack_trial.py"
TASK = r"\AutoGPTTrial\Hold"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OLDEST_LINUX = (
    "almalinux:8-minimal@sha256:771e3223b49005328247f22e21f41164dab2f5c3f80ba06f6f970cfd0fb3691a"
)
CURRENT_LINUX = (
    "debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0"
)


class Report:
    """What was seen, as Markdown: printed as it goes, kept in a file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lines: list[str] = []

    def _add(self, text: str) -> None:
        self.lines.append(text)
        print(text, flush=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8", newline="\n")

    def head(self, text: str) -> None:
        self._add(f"\n## {text}\n")

    def say(self, text: str) -> None:
        self._add(f"- {text}")

    def table(self, rows: Sequence[str]) -> None:
        self._add("\n".join(rows))

    def block(self, title: str, text: str, limit: int = 6000) -> None:
        text = text.rstrip()
        if len(text) > limit:
            text = text[: limit // 2] + "\n[...]\n" + text[-limit // 2 :]
        self._add(f"\n**{title}**\n\n```text\n{text}\n```\n")

    def summary(self) -> None:
        named = os.environ.get("GITHUB_STEP_SUMMARY")
        if named:
            with open(named, "a", encoding="utf-8") as file:
                file.write("\n".join(self.lines)[:900_000] + "\n")


class Ran:
    def __init__(self, code: int, out: str, err: str, seconds: float) -> None:
        self.code, self.out, self.err, self.seconds = code, out, err, seconds

    def text(self) -> str:
        both = self.out.rstrip()
        if self.err.strip():
            both += ("\n" if both else "") + "[stderr] " + self.err.rstrip()
        return f"{both}\n[exit {self.code}, {self.seconds:.1f} s]"


def run(
    command: Sequence[str | os.PathLike[str]] | str,
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float = 300,
    quiet: bool = False,
) -> Ran:
    shown = command if isinstance(command, str) else " ".join(str(part) for part in command)
    if not quiet:
        print(f"+ {shown}", flush=True)
    started = time.monotonic()
    try:
        done = subprocess.run(
            command if isinstance(command, str) else [str(part) for part in command],
            # A line of shell on Linux and macOS; on Windows a command
            # line as it is.
            shell=isinstance(command, str) and sys.platform != "win32",
            env=env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        ran = Ran(done.returncode, done.stdout, done.stderr, time.monotonic() - started)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else ""
        ran = Ran(-999, out, f"timed out after {timeout:.0f} s", time.monotonic() - started)
    except OSError as exc:
        ran = Ran(-998, "", f"{type(exc).__name__}: {exc}", time.monotonic() - started)
    if not quiet:
        print(ran.text(), flush=True)
    return ran


def megabytes(path: Path) -> str:
    return f"{path.stat().st_size / 1_000_000:.2f} MB"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree(folder: Path) -> dict[str, str]:
    """Each file under `folder` by its path, with its SHA-256 (or its
    link's target)."""
    found: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink():
            found[name] = f"link to {os.readlink(path)}"
        elif path.is_file():
            found[name] = sha256(path)
    return found


def compare(kept: dict[str, str], build: dict[str, str]) -> str:
    """`kept` (an install, or a package's files) against the build."""
    same = sorted(name for name in build if kept.get(name) == build[name])
    changed = sorted(name for name in build if name in kept and kept[name] != build[name])
    missing = sorted(name for name in build if name not in kept)
    added = sorted(name for name in kept if name not in build)
    return (
        f"{len(same)} of {len(build)} files are byte for byte the build's; "
        f"changed: {changed or 'none'}; missing: {missing or 'none'}; added: {added or 'none'}"
    )


def unpack(archive: Path, into: Path) -> Path:
    if into.exists():
        shutil.rmtree(into)
    into.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(into)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(into, filter="data")
    return into / NAME


def target_of(archive: Path) -> str:
    for target in VPK:
        if archive.name in (f"{NAME}-{target}.zip", f"{NAME}-{target}.tar.gz"):
            return target
    raise SystemExit(f"{archive.name} is not a standalone build's archive")


def this_os() -> str:
    return {"win32": "win", "darwin": "osx"}.get(sys.platform, "linux")


def read_from(path: Path, offset: int) -> str:
    """What was added to a log since `offset`."""
    try:
        with path.open("rb") as file:
            file.seek(offset)
            return file.read().decode("utf-8", "replace")
    except OSError:
        return ""


def size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def wait_for(found: Callable[[], bool], seconds: float, every: float = 1.0) -> float | None:
    """Wait until `found()`, and return how long it took, or None."""
    started = time.monotonic()
    while time.monotonic() - started < seconds:
        if found():
            return time.monotonic() - started
        time.sleep(every)
    return None


def second_holder_started(log: str) -> bool:
    """Whether the second version's holder has started, by the trial's log."""
    _before, found, after = log.partition("build=two/")
    return bool(found) and "hold holder started" in "build=two/" + after


def attempt(report: Report, title: str, step: Callable[[], None]) -> None:
    report.head(title)
    try:
        step()
    except Exception:  # noqa: BLE001  (a record, not a test: say what broke and go on)
        report.block("this step broke", traceback.format_exc())


# ── mark ─────────────────────────────────────────────────────────────────────


def mark(value: str) -> None:
    """Change the one line of the program that tells the trial's two
    builds apart, as a week's change to the code would."""
    text = TRIAL_MODULE.read_text(encoding="utf-8")
    changed, count = re.subn(r'(?m)^MARK = "[a-z]+"$', f'MARK = "{value}"', text)
    if count != 1:
        raise SystemExit(f"{TRIAL_MODULE} has no MARK line to change")
    TRIAL_MODULE.write_text(changed, encoding="utf-8", newline="\n")
    print(f"{TRIAL_MODULE.name}: MARK is now {value!r}")


def build(args: argparse.Namespace) -> None:
    """The standalone build, twice: the trial's two versions, each naming
    a release of its own, with the first held to the build's own check."""
    out: Path = args.out.resolve()
    scripts = ROOT / "scripts"
    try:
        for index, release in enumerate(RELEASES):
            mark("one" if index == 0 else "two")
            folder = out / f"v{index + 1}"
            started = time.monotonic()
            subprocess.run(
                [sys.executable, scripts / "build_standalone.py", "--out", folder]
                + ["--release", release],
                check=True,
            )
            print(f"\nBuilt {release} in {time.monotonic() - started:.0f} s\n", flush=True)
            if index == 0:
                (archive,) = (path for path in folder.glob(f"{NAME}-*") if path.suffix != ".sha256")
                subprocess.run(
                    [sys.executable, scripts / "check_standalone.py", archive]
                    + ["--release", release],
                    check=True,
                )
    finally:
        mark("one")


# ── pack ─────────────────────────────────────────────────────────────────────


def dotnet_environment(report: Report | None = None) -> dict[str, str]:
    """The environment vpk runs in. vpk is started by a small launcher that
    looks for .NET in its default place alone, unless DOTNET_ROOT names
    another: on a machine whose SDK is elsewhere (GitHub's macOS runner
    keeps it in the home folder) it says ".NET location: Not found"."""
    env = dict(os.environ)
    if "DOTNET_ROOT" not in env:
        found = shutil.which("dotnet")
        if found:
            env["DOTNET_ROOT"] = str(Path(found).resolve().parent)
            if report is not None:
                report.say(
                    f"DOTNET_ROOT was not set; vpk is run with DOTNET_ROOT={env['DOTNET_ROOT']} "
                    "(without it vpk's launcher finds .NET only in its default place)."
                )
    return env


def install_vpk(report: Report, into: Path) -> Path:
    report.head("What vpk needs on the build machine")
    sdks = run(["dotnet", "--list-sdks"])
    report.block("dotnet --list-sdks (what the machine had already)", sdks.text())
    installed = run(
        ["dotnet", "tool", "install", "vpk", "--version", VPK_VERSION, "--tool-path", into],
        timeout=900,
    )
    report.say(
        f"`dotnet tool install vpk --version {VPK_VERSION}` took {installed.seconds:.1f} s "
        f"(exit {installed.code})."
    )
    if installed.code != 0:
        report.block("dotnet tool install", installed.text())
        raise SystemExit("vpk could not be installed")
    size = sum(path.stat().st_size for path in into.rglob("*") if path.is_file())
    report.say(f"The tool is {size / 1_000_000:.0f} MB on disk.")
    return into / ("vpk.exe" if sys.platform == "win32" else "vpk")


def pack_command(vpk: Path, target: str, version: str, folder: Path, feed: Path) -> list[str]:
    system, runtime = VPK[target]
    command = [str(vpk)]
    if system != this_os():
        # Packaging for another OS: the directive comes before everything.
        command.append(f"[{system}]")
    command += [
        "--legacyConsole",
        "--skip-updates",
        "pack",
        "--packId",
        PACK_ID,
        "--packVersion",
        version,
        "--packDir",
        str(folder),
        "--mainExe",
        f"{NAME}.exe" if system == "win" else NAME,
        "--packTitle",
        TITLE,
        "--packAuthors",
        AUTHORS,
        "--runtime",
        runtime,
        "--channel",
        runtime,
        "--outputDir",
        str(feed),
    ]
    if system == "win":
        # A command-line program has no use for a desktop or Start menu entry.
        command += ["--shortcuts", "None"]
    return command


INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>{title}</string>
    <key>CFBundleIdentifier</key><string>co.agpt.shim.trial</string>
    <key>CFBundleExecutable</key><string>{name}</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>{version}</string>
    <key>CFBundleVersion</key><string>{version}</string>
    <key>LSUIElement</key><true/>
</dict>
</plist>
"""
# Where a build's files go in a bundle: PyInstaller's program, once it is
# at Contents/MacOS of a bundle, looks for everything else in
# Contents/Frameworks, and no longer in `_internal` beside itself.
IN_A_BUNDLE = (("_internal/", "Contents/Frameworks/"), ("", "Contents/Resources/"))


def bundle_name(name: str) -> str:
    """A build's file, by its path in the bundle."""
    if name == NAME:
        return f"Contents/MacOS/{NAME}"
    for prefix, place in IN_A_BUNDLE:
        if name.startswith(prefix):
            return place + name.removeprefix(prefix)
    raise AssertionError(name)


def build_name(name: str) -> str | None:
    """A bundle's file, by its path in the build, or None for a file the
    build has none of."""
    if name == f"Contents/MacOS/{NAME}":
        return NAME
    if name.startswith("Contents/Frameworks/"):
        return "_internal/" + name.removeprefix("Contents/Frameworks/")
    if name.startswith("Contents/Resources/"):
        return name.removeprefix("Contents/Resources/")
    return None


def as_the_build(kept: dict[str, str]) -> dict[str, str]:
    """A bundle's files under the names the build has them by, the ones
    vpk added under their own."""
    return {(build_name(name) or name): value for name, value in kept.items()}


def make_bundle(folder: Path, into: Path, version: str) -> Path:
    """An `.app` of the build's files, for vpk to package as it is. The
    bundle vpk makes from the build's folder itself (everything under
    Contents/MacOS) does not start: see IN_A_BUNDLE."""
    app = into / f"{TITLE}.app"
    if into.exists():
        shutil.rmtree(into)
    for path in sorted(folder.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        target = app / bundle_name(path.relative_to(folder).as_posix())
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            target.symlink_to(os.readlink(path))
        else:
            shutil.copy2(path, target)
    (app / "Contents" / "Info.plist").write_text(
        INFO_PLIST.format(title=TITLE, name=NAME, version=version), encoding="utf-8", newline="\n"
    )
    return app


def packaged_files(package: Path) -> dict[str, str]:
    """The application's files inside a full package, by their path."""
    found: dict[str, str] = {}
    with zipfile.ZipFile(package) as bundle:
        for entry in bundle.infolist():
            name = entry.filename.replace("\\", "/")
            if name.startswith("lib/app/") and not name.endswith("/"):
                found[name.removeprefix("lib/app/")] = hashlib.sha256(
                    bundle.read(entry)
                ).hexdigest()
    return found


def pack(args: argparse.Namespace) -> None:
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = Report(out / "report-pack.md")
    target = target_of(args.v1)
    if target_of(args.v2) != target:
        raise SystemExit("The two archives are for different targets")
    system, runtime = VPK[target]
    report.head(f"Packaging {target} with vpk {VPK_VERSION} on {platform.platform()}")
    (out / "target.txt").write_text(target + "\n", encoding="utf-8", newline="\n")

    builds = [unpack(args.v1, out / "work" / "v1"), unpack(args.v2, out / "work" / "v2")]
    first, second = tree(builds[0]), tree(builds[1])
    differing = sorted(name for name in first if first[name] != second.get(name))
    report.say(
        f"The two builds: {len(first)} and {len(second)} files, {args.v1.name} "
        f"{megabytes(args.v1)} and {megabytes(args.v2)}. Files that differ between them "
        f"({len(differing)}): {differing}"
    )

    vpk = args.vpk or install_vpk(report, out.parent / "vpk-tool")
    dotnet = dotnet_environment(report)
    packed_from = builds
    if system == "osx":
        report.head("macOS: the folder vpk is given")
        first_try = run(
            pack_command(vpk, target, VERSIONS[0], builds[0], out / "work" / "as-a-folder"),
            env=dotnet,
            timeout=1800,
            quiet=True,
        )
        made = sorted((out / "work" / "as-a-folder").glob("*-Portable.zip"))
        if first_try.code == 0 and made:
            run(["ditto", "-x", "-k", made[0], out / "work" / "as-a-folder" / "app"], quiet=True)
            program = (
                out / "work" / "as-a-folder" / "app" / f"{TITLE}.app" / "Contents/MacOS" / NAME
            )
            report.block(
                "given the build's folder, vpk makes a bundle itself (all of it under "
                "Contents/MacOS); `--version` from that bundle",
                run([program, "--version"], quiet=True).text(),
                1500,
            )
        report.say(
            "So the trial hands vpk a bundle of its own making: the program in Contents/MacOS, "
            "`_internal` as Contents/Frameworks, the licences in Contents/Resources."
        )
        packed_from = [
            make_bundle(folder, out / "work" / f"bundle-{index + 1}", version)
            for index, (folder, version) in enumerate(zip(builds, VERSIONS, strict=True))
        ]
    feed = out / "feed"
    if feed.exists():
        shutil.rmtree(feed)
    report.head("vpk pack")
    for index, (version, folder) in enumerate(zip(VERSIONS, packed_from, strict=True)):
        command = pack_command(vpk, target, version, folder, feed)
        packed = run(command, env=dotnet, timeout=1800)
        report.say(f"`vpk pack` of {version} took {packed.seconds:.1f} s (exit {packed.code}).")
        report.block(f"vpk pack {version}", " ".join(command) + "\n\n" + packed.text(), 9000)
        if packed.code != 0:
            report.summary()
            raise SystemExit(f"vpk pack failed for {version}")
        if index == 0:
            # The second version's installer and portable form take the
            # first's names: keep the first's apart.
            kept = out / "v1"
            kept.mkdir(exist_ok=True)
            for path in feed.iterdir():
                if not path.name.endswith((".nupkg", ".json")) and "RELEASES" not in path.name:
                    shutil.copy2(path, kept / path.name)

    report.head("What vpk made")
    rows = ["| File | Size |", "|---|---|"]
    for folder in (out / "v1", feed):
        for path in sorted(folder.iterdir()):
            rows.append(f"| `{folder.name}/{path.name}` | {megabytes(path)} |")
    report.table(rows)
    report.say(f"The build's own archive, for comparison: {megabytes(args.v2)}.")
    for path in sorted(feed.glob("*.json")) + sorted(feed.glob("RELEASES*")):
        report.block(path.name, path.read_text(encoding="utf-8-sig"))

    report.head("The application's files inside the full packages")
    for version, built in zip(VERSIONS, (first, second), strict=True):
        (package,) = feed.glob(f"{PACK_ID}-{version}-*full.nupkg")
        inside = packaged_files(package)
        if system == "linux":
            report.say(f"{package.name} holds {sorted(inside)}: the AppImage as one file.")
        elif system == "osx":
            report.say(f"{package.name}: {compare(as_the_build(inside), built)}")
        else:
            report.say(f"{package.name}: {compare(inside, built)}")
    report.summary()


# ── prove: Windows ───────────────────────────────────────────────────────────


def powershell(script: str, *, env: dict[str, str] | None = None, timeout: float = 300) -> Ran:
    return run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        env=env,
        timeout=timeout,
        quiet=True,
    )


def signatures(paths: Sequence[Path]) -> str:
    lines = []
    for path in paths:
        quoted = str(path).replace("'", "''")
        said = powershell(
            f"$s = Get-AuthenticodeSignature -LiteralPath '{quoted}'; "
            '"$($s.Status) | $($s.SignerCertificate.Subject)"'
        )
        lines.append(f"{path.name}: {said.out.strip() or said.err.strip()}")
    return "\n".join(lines)


def processes_under(folder: Path) -> str:
    """The processes whose program is under `folder`."""
    quoted = str(folder).replace("'", "''")
    said = powershell(
        "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        f"$_.ExecutablePath.StartsWith('{quoted}', [StringComparison]::OrdinalIgnoreCase) }} | "
        "ForEach-Object { $p = Get-CimInstance Win32_Process -Filter "
        '"ProcessId=$($_.ParentProcessId)"; '
        '"pid=$($_.ProcessId) session=$($_.SessionId) parent=$($_.ParentProcessId)'
        '($($p.Name)) $($_.CommandLine)" }'
    )
    return said.out.strip() or "(none)"


def stop_processes_under(folder: Path) -> None:
    quoted = str(folder).replace("'", "''")
    powershell(
        "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        f"$_.ExecutablePath.StartsWith('{quoted}', [StringComparison]::OrdinalIgnoreCase) }} | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    time.sleep(1)


SCREENSHOTS = r"""
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$area = [System.Windows.Forms.SystemInformation]::VirtualScreen
for ($i = 0; $i -lt $env:SHOTS; $i++) {
    $picture = New-Object System.Drawing.Bitmap $area.Width, $area.Height
    $drawing = [System.Drawing.Graphics]::FromImage($picture)
    $drawing.CopyFromScreen($area.Left, $area.Top, 0, 0, $picture.Size)
    $picture.Save(("{0}-{1:d2}.png" -f $env:SHOT_PREFIX, $i), [System.Drawing.Imaging.ImageFormat]::Png)
    $drawing.Dispose(); $picture.Dispose()
    Start-Sleep -Milliseconds 350
}
"""


def screenshots(prefix: Path, count: int) -> subprocess.Popen[bytes]:
    """Take `count` pictures of the screen, one every third of a second,
    while the caller goes on: what a person at the desktop would see."""
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", SCREENSHOTS],
        env={**os.environ, "SHOTS": str(count), "SHOT_PREFIX": str(prefix)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=NO_WINDOW,
    )


def listing(folder: Path) -> str:
    if not folder.exists():
        return f"{folder} is not there"
    lines = []
    for path in sorted(folder.iterdir()):
        if path.is_dir():
            files = [inner for inner in path.rglob("*") if inner.is_file()]
            size = sum(inner.stat().st_size for inner in files) / 1_000_000
            lines.append(f"{path.name}\\  ({len(files)} files, {size:.1f} MB)")
        else:
            lines.append(f"{path.name}  ({megabytes(path)})")
    return f"{folder}\n" + "\n".join(f"  {line}" for line in lines)


def uninstall_entry() -> dict[str, str]:
    import winreg

    key = rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{PACK_ID}"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as opened:
            values = {}
            for index in range(winreg.QueryInfoKey(opened)[1]):
                name, value, _kind = winreg.EnumValue(opened, index)
                values[name] = str(value)
            return values
    except OSError:
        return {}


def prove_windows(out: Path, report: Report) -> None:
    import ctypes

    local = Path(os.environ["LOCALAPPDATA"])
    root = local / PACK_ID
    current = root / "current"
    shim = current / f"{NAME}.exe"
    feed = out / "feed"
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    (setup,) = (out / "v1").glob("*-Setup.exe")
    trial_log = local / "autogpt-shim-velopack-trial.log"
    driver = [
        current / "_internal" / "cua_driver" / "bin" / name
        for name in ("cua-driver.exe", "cua-driver-uia.exe")
    ]
    v2 = f"{NAME} 0.0.1.dev0 ({RELEASES[1]})"
    env = {
        name: value for name, value in os.environ.items() if not name.startswith("AUTOGPT_SHIM_")
    }

    def version() -> str:
        said = run([shim, "--version"], env=env, timeout=60, quiet=True)
        return said.out.strip() or f"(nothing: exit {said.code} {said.err.strip()[:200]})"

    def install(step: str) -> None:
        installed = run(
            [setup, "--silent", "--log", logs / f"setup-{step}.log"], env=env, timeout=600
        )
        report.say(
            f"`{setup.name} --silent` exited {installed.code} after {installed.seconds:.1f} s; "
            f"`{NAME} --version` from the install says: {version()}"
        )

    def hold(*arguments: str) -> None:
        subprocess.Popen(
            [str(shim), "trial-update", "hold", *arguments],
            env=env,
            cwd=out,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )

    def machine() -> None:
        session = ctypes.c_ulong()
        ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session))
        report.say(
            f"{platform.platform()}; an administrator's process: "
            f"{bool(ctypes.windll.shell32.IsUserAnAdmin())}; session {session.value}."
        )
        report.block(
            "whoami /groups (integrity level)",
            run(["whoami", "/groups", "/fo", "csv", "/nh"], quiet=True).out,
            1500,
        )
        defender = powershell(
            "(Get-MpComputerStatus | Select-Object RealTimeProtectionEnabled, "
            "AntivirusEnabled | Format-List | Out-String).Trim()"
        )
        report.block("Defender", defender.out or defender.err, 800)
        report.block(
            "signatures of what vpk made",
            signatures([setup, *sorted((out / "feed").glob("*-Setup.exe"))]),
        )

    def first_install() -> None:
        before = size_of(trial_log)
        install("first")
        report.block("the install's folder", listing(root) + "\n" + listing(root / "packages"))
        report.block(
            "the uninstall entry (HKCU)",
            "\n".join(f"{name} = {value}" for name, value in sorted(uninstall_entry().items())),
        )
        links = powershell(
            "$places = [Environment]::GetFolderPath('Desktop'), "
            "[Environment]::GetFolderPath('StartMenu'), [Environment]::GetFolderPath('Startup'); "
            "Get-ChildItem -Path $places -Recurse -Filter *.lnk -ErrorAction SilentlyContinue | "
            f"Where-Object {{ $_.Name -like '*{TITLE}*' }} | ForEach-Object {{ $_.FullName }}"
        )
        report.say(f"Shortcuts it made: {links.out.strip() or 'none'}")
        path = powershell("[Environment]::GetEnvironmentVariable('Path', 'User')")
        report.say(f"In the account's Path: {PACK_ID in path.out} (Velopack sets no PATH).")
        report.block("the trial's log (the install hook)", read_from(trial_log, before))
        report.block(
            "trial-update status", run([shim, "trial-update", "status"], env=env, quiet=True).text()
        )
        stubs = [path for path in root.glob("*.exe") if path.name != "Update.exe"]
        for stub in stubs:
            through = run([stub, "--version"], env=env, timeout=60, quiet=True)
            report.block(
                f"the program the install keeps at its top, `{stub.name} --version`",
                through.text(),
            )
        report.block(
            "signatures in the install",
            signatures([*driver, shim, root / "Update.exe", *stubs]),
        )
        report.say(f"The install against the first build: {installed_against('v1')}")

    def installed_against(build: str) -> str:
        return compare(tree(current), tree(out / "work" / build / NAME))

    def from_an_address() -> None:
        served = logs / "http-server.log"
        with served.open("w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [sys.executable, "-m", "http.server", "8765", "--bind", "127.0.0.1"],
                cwd=feed,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                creationflags=NO_WINDOW,
            )
            try:
                time.sleep(2)
                looked = run(
                    [shim, "trial-update", "check", "--source", "http://127.0.0.1:8765/"],
                    env=env,
                    quiet=True,
                )
            finally:
                server.kill()
                server.wait()
        report.block("trial-update check, from an address", looked.text())
        report.block("what it asked the server for", served.read_text(encoding="utf-8"))
        folder = run([shim, "trial-update", "check", "--source", feed], env=env, quiet=True)
        report.block("trial-update check, from the folder", folder.text())

    def update_while_running() -> None:
        before = size_of(trial_log)
        hold()
        waited = wait_for(lambda: "hold leaf alive" in read_from(trial_log, before), 90)
        report.say(f"A holder and its child are running from the install (after {waited} s).")
        report.block("processes running from the install, before", processes_under(root))
        applied = run([shim, "trial-update", "apply", "--source", feed], env=env, timeout=300)
        report.block("trial-update apply", applied.text())
        took = wait_for(lambda: version() == v2, 240)
        report.say(
            f"`--version` said the second version {took} s after the command returned "
            f"(None: it never did). Now: {version()}"
        )
        report.block("processes running from the install, after", processes_under(root))
        report.block("the trial's log", read_from(trial_log, before), 9000)
        report.say(f"The install against the second build: {installed_against('v2')}")
        report.block("signatures after the update", signatures([*driver, shim]))
        report.block("the install's folder", listing(root) + "\n" + listing(root / "packages"))
        stop_processes_under(root)

    def remove() -> None:
        before = size_of(trial_log)
        quiet = uninstall_entry().get("QuietUninstallString", "")
        report.say(f"The uninstall command Windows is given: `{quiet}`")
        removed = run(quiet, env=env, timeout=300)
        gone = wait_for(lambda: not root.exists(), 60)
        report.say(
            f"It exited {removed.code} after {removed.seconds:.1f} s; the install's folder was "
            f"gone {gone} s later (None: it is still there)."
        )
        report.block("what is left", listing(root) + "\n" + listing(local / "velopack"))
        report.say(f"The uninstall entry is gone: {not uninstall_entry()}")
        report.block("the trial's log (the uninstall hook)", read_from(trial_log, before))

    def update_itself_in_the_background() -> None:
        install("background")
        before = size_of(trial_log)
        hold("--update-after", "6", "--source", str(feed), "--then", "trial-update", "hold")
        took = wait_for(lambda: second_holder_started(read_from(trial_log, before)), 300)
        report.say(
            f"A holder with no console updated itself and was started again by Velopack: the "
            f"second version's holder was running {took} s after the first started."
        )
        report.block("processes running from the install, after", processes_under(root))
        report.block("the trial's log", read_from(trial_log, before), 12000)
        stop_processes_under(root)

    def as_a_person_sees_it() -> None:
        screens = out / "screens"
        screens.mkdir(exist_ok=True)
        before = size_of(trial_log)
        camera = screenshots(screens / "install", 24)
        time.sleep(1.5)
        shown = run([setup, "--log", logs / "setup-shown.log"], env=env, timeout=600)
        camera.wait(timeout=120)
        report.say(
            f"`{setup.name}` with no option exited {shown.code} after {shown.seconds:.1f} s; "
            f"now: {version()}. Pictures of the screen meanwhile: screens/install-*.png"
        )
        time.sleep(3)
        report.block(
            "the trial's log (the install hook, then the first start)", read_from(trial_log, before)
        )
        report.block("processes running from the install", processes_under(root))
        stop_processes_under(root)
        before = size_of(trial_log)
        camera = screenshots(screens / "update", 40)
        time.sleep(1.5)
        applied = run(
            [shim, "trial-update", "apply", "--source", feed, "--show"]
            + ["--then", "trial-update", "hold"],
            env=env,
            timeout=300,
        )
        took = wait_for(lambda: second_holder_started(read_from(trial_log, before)), 240)
        camera.wait(timeout=120)
        report.block("trial-update apply --show --then trial-update hold", applied.text())
        report.say(
            f"The second version's holder, started by Velopack, was running {took} s after "
            "the command returned. Pictures of the screen meanwhile: screens/update-*.png"
        )
        report.block("the trial's log", read_from(trial_log, before), 9000)
        stop_processes_under(root)

    def while_the_folder_is_held() -> None:
        install("held")
        before = size_of(trial_log)
        hold()
        wait_for(lambda: "hold leaf alive" in read_from(trial_log, before), 90)
        # Another program, not from the install, that stands in its folder:
        # a terminal a person left there, say.
        other = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", "Start-Sleep 45"],
            cwd=current,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        try:
            applied = run(
                [shim, "trial-update", "apply", "--source", feed]
                + ["--then", "trial-update", "hold"],
                env=env,
                timeout=300,
            )
            report.block("trial-update apply --then trial-update hold", applied.text())
            took = wait_for(lambda: version() == v2, 40)
            report.say(
                f"With another program's working folder inside `current`: the second version "
                f"was in place after {took} s (None: not within 40 s). Now: {version()}"
            )
            report.block("processes running from the install", processes_under(root))
        finally:
            other.kill()
            other.wait()
        time.sleep(3)
        report.block("the trial's log", read_from(trial_log, before), 12000)
        (updater_log,) = (local / "velopack").glob(f"velopack_{PACK_ID}.log")
        report.block(
            "the end of Velopack's own log",
            "\n".join(updater_log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]),
        )
        report.say(f"After the other program ended: {version()}")
        report.block("processes running from the install, then", processes_under(root))
        stop_processes_under(root)

    def task_xml(logon: str) -> Path:
        template = ROOT / "autogpt_local_executor" / "templates" / "taskscheduler.xml.template"
        sid = run(["whoami", "/user", "/fo", "csv", "/nh"], quiet=True).out.strip()
        sid = sid.rsplit(",", 1)[-1].strip('"')
        arguments = ["trial-update", "hold", "--update-after", "6", "--source", str(feed)]
        arguments += ["--then", "trial-update", "run-task", TASK]
        text = template.read_text(encoding="utf-8").format(
            command=xml_escape(subprocess.list2cmdline([str(shim)])),
            arguments=xml_escape(subprocess.list2cmdline(arguments)),
            user_id=xml_escape(sid),
        )
        text = text.replace(r"<URI>\AutoGPT\Shim</URI>", f"<URI>{TASK}</URI>")
        text = text.replace(
            "<LogonType>InteractiveToken</LogonType>", f"<LogonType>{logon}</LogonType>"
        )
        written = logs / f"task-{logon}.xml"
        written.write_text(text, encoding="utf-16")
        return written

    def under_a_scheduled_task() -> None:
        for logon in ("InteractiveToken", "S4U"):
            install(f"task-{logon}")
            before = size_of(trial_log)
            created = run(["schtasks", "/Create", "/TN", TASK, "/XML", task_xml(logon), "/F"])
            started = run(["schtasks", "/Run", "/TN", TASK])
            report.say(
                f"The executor's own task, with logon type {logon}: created (exit "
                f"{created.code}), run (exit {started.code}: {started.out.strip()} "
                f"{started.err.strip()})"
            )
            began = wait_for(lambda: "hold holder started" in read_from(trial_log, before), 45)
            if began is None:
                queried = run(["schtasks", "/Query", "/TN", TASK, "/V", "/FO", "LIST"], quiet=True)
                report.block(f"the task did not start the program ({logon})", queried.text(), 3000)
                run(["schtasks", "/Delete", "/TN", TASK, "/F"], quiet=True)
                continue
            took = wait_for(lambda: second_holder_started(read_from(trial_log, before)), 300)
            report.say(
                f"Under the task the first version updated itself, Velopack started the "
                f"second with `run-task`, and the task ran again: the second version's holder "
                f"was running {took} s after the first started."
            )
            time.sleep(6)
            report.block("processes running from the install", processes_under(root))
            queried = run(["schtasks", "/Query", "/TN", TASK, "/V", "/FO", "LIST"], quiet=True)
            report.block("schtasks /Query", queried.text(), 3000)
            report.block("the trial's log", read_from(trial_log, before), 14000)
            ended = run(["schtasks", "/End", "/TN", TASK])
            time.sleep(4)
            report.say(f"`schtasks /End` exited {ended.code}; still running from the install:")
            report.block("processes after /End", processes_under(root))
            run(["schtasks", "/Delete", "/TN", TASK, "/F"], quiet=True)
            stop_processes_under(root)
            return

    def velopacks_own_default() -> None:
        install("auto-apply")
        before = size_of(trial_log)
        fetched = run([shim, "trial-update", "download", "--source", feed], env=env)
        report.block("trial-update download", fetched.text())
        report.block("the install's packages", listing(root / "packages"))
        asked = run(
            [shim, "--version"],
            env={**env, "AUTOGPT_SHIM_TRIAL_AUTO_APPLY": "1"},
            timeout=120,
            quiet=True,
        )
        report.block(
            "`autogpt-shim --version` with Velopack's default (apply at the next start)",
            asked.text(),
        )
        took = wait_for(lambda: version() == v2, 240)
        report.say(f"The second version was in place {took} s later. Now: {version()}")
        report.block("the trial's log", read_from(trial_log, before), 9000)
        stop_processes_under(root)

    def as_a_standard_user() -> None:
        shared = Path(os.environ.get("SystemDrive", "C:") + "\\") / "vptrial"
        if shared.exists():
            shutil.rmtree(shared)
        shutil.copytree(feed, shared / "feed")
        shutil.copy2(setup, shared / "Setup.exe")
        script = shared / "as-user.ps1"
        script.write_text(AS_A_STANDARD_USER, encoding="ascii", newline="\r\n")
        run(["icacls", shared, "/grant", "*S-1-5-32-545:(OI)(CI)M", "/T", "/Q"], quiet=True)
        # Fourteen characters: for a longer one `net user` asks a question.
        password = secrets.token_urlsafe(12)[:10] + "aA1!"
        made = run(["net", "user", "vptrial", password, "/add"], quiet=True)
        report.say(f"A new account with no administrator rights: `net user /add` exit {made.code}")
        try:
            ran = powershell(
                "$pw = ConvertTo-SecureString $env:VPTRIAL_PW -AsPlainText -Force; "
                "$who = New-Object System.Management.Automation.PSCredential("
                '"$env:COMPUTERNAME\\vptrial", $pw); '
                "$p = Start-Process -FilePath powershell.exe -ArgumentList '-NoProfile',"
                "'-NonInteractive','-ExecutionPolicy','Bypass','-File',"
                f"'{script}' -Credential $who -LoadUserProfile -WorkingDirectory '{shared}' "
                f"-RedirectStandardOutput '{shared}\\out.txt' "
                f"-RedirectStandardError '{shared}\\err.txt' -Wait -PassThru; "
                '"exit=$($p.ExitCode)"',
                env={**os.environ, "VPTRIAL_PW": password},
                timeout=600,
            )
            report.block("starting a process as that account", ran.text())
            for name in ("out.txt", "err.txt", "setup.log"):
                kept = shared / name
                if kept.exists():
                    report.block(name, kept.read_text(encoding="utf-8", errors="replace"), 9000)
        finally:
            run(["net", "user", "vptrial", "/delete"], quiet=True)

    attempt(report, "Windows: the machine", machine)
    attempt(report, "Windows: install the first version, silently", first_install)
    attempt(
        report, "Windows: look for an update, from an address and from a folder", from_an_address
    )
    attempt(
        report, "Windows: update while two processes run from the install", update_while_running
    )
    attempt(report, "Windows: remove it", remove)
    attempt(
        report,
        "Windows: a background process with no console updates itself",
        update_itself_in_the_background,
    )
    attempt(report, "Windows: the same under the executor's scheduled task", under_a_scheduled_task)
    attempt(
        report, "Windows: Velopack's own default, apply at the next start", velopacks_own_default
    )
    attempt(
        report, "Windows: update while another program holds the folder", while_the_folder_is_held
    )
    attempt(report, "Windows: remove it again", remove)
    attempt(report, "Windows: install and update with nothing hidden", as_a_person_sees_it)
    attempt(report, "Windows: remove it a third time", remove)
    attempt(report, "Windows: an account with no administrator rights", as_a_standard_user)

    for path in [trial_log, *sorted((local / "velopack").glob("*.log"))]:
        if path.exists():
            shutil.copy2(path, logs / path.name)


AS_A_STANDARD_USER = r"""$ErrorActionPreference = 'Continue'
"whoami: $(whoami)"
$me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
"administrator: $($me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator))"
whoami /groups /fo csv /nh | Select-String 'Mandatory'
"LOCALAPPDATA: $env:LOCALAPPDATA"
$setup = Start-Process -FilePath 'C:\vptrial\Setup.exe' -ArgumentList '--silent', '--log', 'C:\vptrial\setup.log' -Wait -PassThru
"setup exit: $($setup.ExitCode)"
$root = "$env:LOCALAPPDATA\AutoGPTShimTrial"
$shim = "$root\current\autogpt-shim.exe"
"installed: $(Test-Path $shim)"
"version: $(& $shim --version 2>&1 | Out-String)"
& $shim trial-update apply --source 'C:\vptrial\feed' 2>&1 | ForEach-Object { "$_" }
$deadline = (Get-Date).AddSeconds(180)
do {
    Start-Sleep -Seconds 2
    $now = "$(& $shim --version 2>&1 | Out-String)".Trim()
} until ($now -match 'v1\.0\.1' -or (Get-Date) -gt $deadline)
"after the update: $now"
Get-ChildItem $root -ErrorAction SilentlyContinue | ForEach-Object { "  $($_.Name)" }
$removed = Start-Process -FilePath "$root\Update.exe" -ArgumentList '--uninstall', '--silent' -Wait -PassThru
"uninstall exit: $($removed.ExitCode)"
Start-Sleep -Seconds 10
"the folder is still there: $(Test-Path $root)"
"--- the trial's log"
Get-Content "$env:LOCALAPPDATA\autogpt-shim-velopack-trial.log" -ErrorAction SilentlyContinue | Where-Object { $_ -notmatch 'velopack info' }
"""


# ── prove: Linux ─────────────────────────────────────────────────────────────


def prove_linux(out: Path, report: Report) -> None:
    feed = out / "feed"
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    (first,) = (out / "v1").glob("*.AppImage")
    home = out / "try" / "home"
    home.mkdir(parents=True, exist_ok=True)
    image = out / "try" / f"{NAME}.AppImage"
    shutil.copy2(first, image)
    trial_log = logs / "autogpt-shim-velopack-trial.log"
    env = {
        name: value for name, value in os.environ.items() if not name.startswith("AUTOGPT_SHIM_")
    }
    env.update(HOME=str(home), AUTOGPT_SHIM_TRIAL_LOG=str(trial_log))
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        env.pop(name, None)

    def machine() -> None:
        report.say(f"{platform.platform()}, {platform.machine()}")
        fuse = run(
            "which fusermount fusermount3; ls -l /dev/fuse; "
            "dpkg -l 2>/dev/null | grep -E 'libfuse|  fuse' | awk '{print $2, $3}'; "
            "ldd --version | head -1",
            quiet=True,
        )
        report.block("FUSE on this machine", fuse.text())

    def plain() -> None:
        report.block("the AppImage, run as it is", run([image, "--version"], env=env).text())
        report.block("trial-update status", run([image, "trial-update", "status"], env=env).text())
        extracted = run([image, "--version"], env={**env, "APPIMAGE_EXTRACT_AND_RUN": "1"})
        report.block("with APPIMAGE_EXTRACT_AND_RUN=1", extracted.text())
        checked = run([image, "--packaged-helper", "self-check"], env=env, quiet=True)
        try:
            said = json.loads(checked.out)
            report.block(
                "the build's own report, from inside the AppImage",
                json.dumps({name: said.get(name) for name in ("driver", "velopack")}, indent=2),
            )
        except ValueError:
            report.block("self-check", checked.text())

    def containers() -> None:
        mount = ["-v", f"{image.parent}:/t:ro"]
        for name in (CURRENT_LINUX, OLDEST_LINUX):
            base = ["docker", "run", "--rm", "--network", "none"]
            bare = run([*base, *mount, name, f"/t/{image.name}", "--version"], timeout=600)
            report.block(
                f"{name.split('@')[0]}: run as it is (no FUSE in a container)", bare.text()
            )
            extracted = run(
                [*base, "-e", "APPIMAGE_EXTRACT_AND_RUN=1", *mount, name, "sh", "-c"]
                + [
                    f"ldd --version | head -1; /t/{image.name} --version; "
                    f"/t/{image.name} trial-update status | grep -E 'program|installed|version'; "
                    "du -sh /tmp/appimage_extracted_*"
                ],
                timeout=600,
            )
            report.block(f"{name.split('@')[0]}: with APPIMAGE_EXTRACT_AND_RUN=1", extracted.text())

    def update() -> None:
        looked = run([image, "trial-update", "check", "--source", feed], env=env)
        report.block("trial-update check", looked.text())
        before = sha256(image)
        holder = subprocess.Popen(
            [str(image), "trial-update", "hold"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            wait_for(lambda: "hold leaf alive" in read_from(trial_log, 0), 60)
            applied = run([image, "trial-update", "apply", "--source", feed], env=env)
            report.block("trial-update apply", applied.text(), 9000)
            took = wait_for(
                lambda: RELEASES[1] in run([image, "--version"], env=env, quiet=True).out, 120
            )
            (second,) = feed.glob("*.AppImage")
            report.say(
                f"`--version` said the second version {took} s after the command returned. The "
                f"file was replaced ({before[:12]} -> {sha256(image)[:12]}), and is the second "
                f"version's AppImage byte for byte: {sha256(image) == sha256(second)}."
            )
            time.sleep(5)
            still = [
                line
                for line in read_from(trial_log, 0).splitlines()[-6:]
                if "alive" in line and "build=one/" in line
            ]
            report.say(
                f"The holder started from the first version is still running it: {bool(still)} "
                "(Velopack stops nothing on Linux; the old file stays open until they end)."
            )
        finally:
            holder.terminate()
            holder.wait(timeout=30)
        kept = run("ls -la /var/tmp/velopack/*/packages /tmp/velopack_*.log", quiet=True)
        report.block("what Velopack keeps outside the AppImage", kept.text())
        report.block("the trial's log", read_from(trial_log, 0), 9000)

    attempt(report, "Linux: the machine", machine)
    attempt(report, "Linux: the AppImage on this machine", plain)
    attempt(report, "Linux: the AppImage in images with no FUSE", containers)
    attempt(report, "Linux: update from a folder while it runs", update)


# ── prove: macOS ─────────────────────────────────────────────────────────────


def prove_macos(out: Path, report: Report) -> None:
    feed = out / "feed"
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    trial_log = logs / "autogpt-shim-velopack-trial.log"
    env = {
        name: value for name, value in os.environ.items() if not name.startswith("AUTOGPT_SHIM_")
    }
    env["AUTOGPT_SHIM_TRIAL_LOG"] = str(trial_log)
    place = out / "try"
    place.mkdir(exist_ok=True)
    (portable,) = (out / "v1").glob("*-Portable.zip")
    (package,) = (out / "v1").glob("*.pkg")
    app = place / f"{TITLE}.app"
    inside = "Contents/MacOS"
    driver_in = "Contents/Frameworks/cua_driver/bin/cua-driver"

    def against(build: str, bundle: Path) -> str:
        return compare(as_the_build(tree(bundle)), tree(out / "work" / build / NAME))

    def signed(path: Path) -> str:
        shown = run(["codesign", "--display", "--verbose=2", path], quiet=True)
        verified = run(["codesign", "--verify", "--strict", "--verbose=2", path], quiet=True)
        keep = [
            line
            for line in shown.err.splitlines()
            if line.startswith(("Identifier", "Authority", "TeamIdentifier", "Signature", "flags"))
            or "not signed" in line
        ]
        return f"{path.name}: {'; '.join(keep)} | verify: exit {verified.code} {verified.err.strip()[:200]}"

    def bundle() -> None:
        run(["ditto", "-x", "-k", portable, place])
        report.block("what the portable form holds", run(["ls", "-la", place], quiet=True).out)
        report.block("the bundle's top", run(["find", app, "-maxdepth", "3"], quiet=True).out, 3000)
        report.block(
            "Info.plist", (app / "Contents" / "Info.plist").read_text(encoding="utf-8"), 3000
        )
        report.say(f"The bundle against the first build: {against('v1', app)}")
        report.block(
            "signatures",
            "\n".join(
                signed(path)
                for path in (app, app / inside / NAME, app / inside / "UpdateMac", app / driver_in)
            ),
        )
        deep = run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", app], quiet=True)
        report.block("codesign --verify --deep --strict, the bundle", deep.text())
        report.block("spctl --assess", run(["spctl", "--assess", "-vv", app], quiet=True).text())

    def runs() -> None:
        shim = app / inside / NAME
        report.block("--version from the bundle", run([shim, "--version"], env=env).text())
        report.block("trial-update status", run([shim, "trial-update", "status"], env=env).text())
        link = place / "bin" / NAME
        link.parent.mkdir(exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(shim)
        report.block(
            f"through a link to it, as ~/.local/bin/{NAME} would be: --version, then status",
            run([link, "--version"], env=env, quiet=True).text()
            + "\n"
            + run([link, "trial-update", "status"], env=env, quiet=True).text(),
        )
        checked = run([shim, "--packaged-helper", "self-check"], env=env, quiet=True)
        try:
            said = json.loads(checked.out)
            report.block(
                "the build's own report, from inside the bundle",
                json.dumps({name: said.get(name) for name in ("driver", "velopack")}, indent=2),
            )
        except ValueError:
            report.block("self-check", checked.text())

    def update() -> None:
        shim = app / inside / NAME
        looked = run([shim, "trial-update", "check", "--source", feed], env=env)
        report.block("trial-update check", looked.text())
        applied = run([shim, "trial-update", "apply", "--source", feed], env=env)
        report.block("trial-update apply", applied.text(), 9000)
        took = wait_for(
            lambda: RELEASES[1] in run([shim, "--version"], env=env, quiet=True).out, 180
        )
        report.say(f"`--version` said the second version {took} s after the command returned.")
        report.say(f"The bundle against the second build: {against('v2', app)}")
        report.block("signatures after the update", signed(app / driver_in) + "\n" + signed(shim))
        kept = run(
            "ls -la ~/Library/Caches/velopack/*/packages ~/Library/Logs/velopack*", quiet=True
        )
        report.block("what Velopack keeps outside the bundle", kept.text())
        report.block("the trial's log", read_from(trial_log, 0), 9000)

    def installer() -> None:
        home = Path.home() / "Applications" / app.name
        mine = run(["installer", "-pkg", package, "-target", "CurrentUserHomeDirectory"], env=env)
        report.block("installer -pkg, for this account alone (no sudo)", mine.text())
        report.say(f"It is at {home}: {home.exists()}")
        if home.exists():
            report.block(
                "--version from there", run([home / inside / NAME, "--version"], env=env).text()
            )
        everyone = run(["sudo", "installer", "-pkg", package, "-target", "/"], env=env)
        system = Path("/Applications") / app.name
        report.block("sudo installer -pkg, for the computer", everyone.text())
        report.say(f"It is at {system}: {system.exists()}")
        if system.exists():
            report.block("its owner", run(["ls", "-ld", system, "/Applications"], quiet=True).out)
            applied = run(
                [system / inside / NAME, "trial-update", "apply", "--source", feed], env=env
            )
            report.block(
                "trial-update apply from /Applications, with no sudo", applied.text(), 6000
            )
            took = wait_for(
                lambda: RELEASES[1]
                in run([system / inside / NAME, "--version"], env=env, quiet=True).out,
                120,
            )
            report.say(f"The second version was in place there after {took} s (None: never).")
        report.block("the trial's log", read_from(trial_log, 0), 9000)

    attempt(report, f"macOS: {platform.platform()}", lambda: None)
    attempt(report, "macOS: the bundle vpk made", bundle)
    attempt(report, "macOS: the program inside the bundle", runs)
    attempt(report, "macOS: update the bundle from a folder", update)
    attempt(report, "macOS: the installer package", installer)


def prove(args: argparse.Namespace) -> None:
    out: Path = args.out.resolve()
    target = (out / "target.txt").read_text(encoding="utf-8").strip()
    report = Report(out / "report-prove.md")
    report.head(f"Installing and updating {target}")
    system = VPK[target][0]
    if system != this_os():
        raise SystemExit(f"{target} can't be run on this machine")
    {"win": prove_windows, "linux": prove_linux, "osx": prove_macos}[system](out, report)
    report.summary()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        # A Windows runner's console can't encode everything a program says.
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    marking = commands.add_parser("mark", help="change the line that tells the two builds apart")
    marking.add_argument("value", choices=["one", "two"])
    building = commands.add_parser("build", help="make the standalone build twice")
    building.add_argument("--out", type=Path, required=True)
    packing = commands.add_parser("pack", help="package two builds with vpk")
    packing.add_argument("--v1", type=Path, required=True)
    packing.add_argument("--v2", type=Path, required=True)
    packing.add_argument("--out", type=Path, required=True)
    packing.add_argument("--vpk", type=Path, help="a vpk that is installed already")
    proving = commands.add_parser("prove", help="install the first version and update it")
    proving.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "mark":
        mark(args.value)
    elif args.command == "build":
        build(args)
    elif args.command == "pack":
        pack(args)
    else:
        prove(args)


if __name__ == "__main__":
    main()
