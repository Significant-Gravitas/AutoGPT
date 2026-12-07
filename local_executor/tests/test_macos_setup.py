"""The Mac's installer: what the app is installed as, what `vpk` and
macOS's own tools are asked to make (scripts/pack_macos_app.py), and what
the proof of it goes by (scripts/check_macos_install.py).

The installer itself is made and run on a Mac
(.github/workflows/local-executor-standalone.yml). What decides anything
before that is held here, where it runs on every OS.
"""

from __future__ import annotations

import datetime
import importlib
import json
import os
import plistlib
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from xml.etree import ElementTree

import pytest

from autogpt_local_executor import config, install, packaged
from autogpt_local_executor.tray import hooks, macos, model, updates

ROOT = Path(__file__).resolve().parent.parent
STANDALONE = ROOT.parent / ".github" / "workflows" / "local-executor-standalone.yml"
RELEASE = ROOT.parent / ".github" / "workflows" / "local-executor-release.yml"


@pytest.fixture
def pack(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script, imported as it imports the build script: from its own
    folder."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("pack_macos_app")


@pytest.fixture
def check(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("check_macos_install")


# ── What the app is installed as ─────────────────────────────────────────────


def test_a_macs_files_are_named_for_its_processor_beside_windows(pack: ModuleType) -> None:
    """A release holds every OS's files side by side, so none may take
    another's name, and an installed app looks for the feed its own packer
    made."""
    windows = importlib.import_module("pack_windows_setup")

    assert pack.CHANNEL == pack.RUNTIME == "osx-arm64"
    assert updates.CHANNELS == {"win32": windows.CHANNEL, "darwin": pack.CHANNEL}
    assert pack.SETUP == "AutoGPTLocalPC-osx-arm64-Setup.pkg"
    assert pack.FEED == "releases.osx-arm64.json"
    assert pack.package_name("1.2.3") == "AutoGPTLocalPC-1.2.3-osx-arm64-full.nupkg"
    ours = {pack.SETUP, pack.FEED, pack.package_name("1.2.3")}
    theirs = {windows.SETUP, windows.FEED, windows.package_name("1.2.3")}
    assert not ours & theirs


def test_the_app_reads_the_feed_of_the_os_it_runs_on(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows' on Windows and a Mac's on a Mac, and none on a system no
    installer puts the app on (the test after this one).
    On a Mac the app takes only packages named as the Mac's packer names
    them (tray.updates.unlike_ours)."""
    assert updates.CHANNEL == updates.CHANNELS.get(sys.platform)
    monkeypatch.setattr(updates, "CHANNEL", updates.CHANNELS["darwin"])
    for version in ("0.12.1", "0.0.1-dev.7", "0.0.2-check.3"):
        assert updates.package_name(version) == pack.package_name(version)
    entry = {
        "PackageId": "AutoGPTLocalPC",
        "Version": "0.12.3",
        "Type": "Full",
        "FileName": pack.package_name("0.12.3"),
        "SHA1": "ab" * 20,
        "SHA256": "3cc2" * 16,
        "Size": 44_000_000,
    }
    assert updates.unlike_ours(SimpleNamespace(**entry)) is None
    windows = {**entry, "FileName": "AutoGPTLocalPC-0.12.3-win-x64-full.nupkg"}
    assert "its file is named" in (updates.unlike_ours(SimpleNamespace(**windows)) or "")


def test_a_system_with_no_installed_app_has_no_feed_and_names_no_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linux has no installer, so it has no channel: not Windows' for
    want of another. Nothing there reads a feed (`installed` gives None
    first), and a package's name asked for all the same is refused and
    not made up."""
    assert set(updates.CHANNELS) == {"win32", "darwin"}
    assert updates.CHANNELS.get("linux") is None
    if sys.platform not in updates.CHANNELS:
        assert updates.CHANNEL is None
    monkeypatch.setattr(updates, "CHANNEL", None)

    with pytest.raises(RuntimeError, match="no package to name"):
        updates.package_name("1.2.3")


def test_one_id_on_every_os_and_the_app_is_installed_as_autogpt_app(pack: ModuleType) -> None:
    """Velopack knows the app by one ID wherever it runs. vpk names the
    app's folder after the title, and the entry that starts the app at
    login names the app by its path, so the installed app is `AutoGPT.app`
    and nothing else."""
    build = importlib.import_module("build_standalone")

    assert pack.PACK_ID == updates.APP_ID == "AutoGPTLocalPC"
    assert f"{pack.TITLE}.app" == build.MAC_APP == "AutoGPT.app"
    assert pack.TITLE == model.NAME
    assert pack.UPDATER == Path("Contents", "MacOS", updates.MAC_UPDATER)
    assert pack.COMPONENT == f"{packaged.MAC_BUNDLE_ID}.pkg"


# ── What vpk is asked to make ────────────────────────────────────────────────


def _command(pack: ModuleType, signing: list[str] | None = None) -> list[str]:
    return pack.pack_command(
        Path("vpk"), Path("unpacked", "AutoGPT.app"), "1.2.3", Path("out"), signing or []
    )


def _given(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


def test_vpk_packs_the_app_with_the_menu_bars_program_as_its_main_one(pack: ModuleType) -> None:
    command = _command(pack)

    assert command[:4] == ["vpk", "--legacyConsole", "--skip-updates", "pack"]
    assert _given(command, "--packId") == "AutoGPTLocalPC"
    assert _given(command, "--packVersion") == "1.2.3"
    assert _given(command, "--packDir") == str(Path("unpacked", "AutoGPT.app"))
    assert _given(command, "--mainExe") == "AutoGPT"
    assert _given(command, "--packTitle") == "AutoGPT"
    assert _given(command, "--runtime") == _given(command, "--channel") == "osx-arm64"
    assert _given(command, "--outputDir") == "out"


def test_vpk_makes_whole_packages_and_no_installer_of_its_own(pack: ModuleType) -> None:
    """A release holds its own files and no earlier release's. And vpk's
    installer installs for every account as the administrator, where the
    updater could never replace the app: the installer is made here. vpk
    leaves out one of its two downloads or the other, never both, and the
    zip is what the installer is made from."""
    command = _command(pack)

    assert _given(command, "--delta") == "None"
    assert "--noInst" in command and "--noPortable" not in command


def test_the_app_is_signed_only_when_the_job_says_how(pack: ModuleType) -> None:
    """An identity is a setting of the job's. With none, vpk is told
    nothing of signing. With one, vpk signs what it added and the app as a
    whole, and leaves each program inside as the build signed it."""
    assert pack.signing_options({}) == []
    assert pack.signing_options({pack.SIGN_APP: "  "}) == []
    assert not [word for word in _command(pack) if word.startswith("--sign")]

    signing = pack.signing_options({pack.SIGN_APP: " Developer ID Application: A (TEAM) "})
    assert signing == [
        "--signAppIdentity",
        "Developer ID Application: A (TEAM)",
        "--signDisableDeep",
    ]
    assert _command(pack, signing)[-3:] == signing
    assert pack.installer_identity({}) is None
    assert pack.installer_identity({pack.SIGN_INSTALLER: " "}) is None
    assert pack.installer_identity({pack.SIGN_INSTALLER: " Installer ID "}) == "Installer ID"


def test_the_workflow_gives_no_build_a_signing_identity(pack: ModuleType) -> None:
    """Nothing is signed: the two settings are the packer's own, and no
    workflow names either."""
    for workflow in (STANDALONE, RELEASE):
        text = workflow.read_text(encoding="utf-8")
        assert pack.SIGN_APP not in text and pack.SIGN_INSTALLER not in text


def _fake_vpk(pack: ModuleType, monkeypatch: pytest.MonkeyPatch, leaves_out: str = "") -> list:
    """`run` as vpk would answer it: the three files, but for one."""
    ran: list[tuple[list[str], dict[str, str]]] = []

    def run(command: list[str], *, env: dict[str, str]) -> None:
        ran.append((command, env))
        out = Path(_given(command, "--outputDir"))
        for name in (pack.package_name(_given(command, "--packVersion")), pack.FEED, pack.PORTABLE):
            if name != leaves_out:
                (out / name).write_bytes(b"made")

    monkeypatch.setattr(pack, "run", run)
    monkeypatch.setattr(
        pack, "dotnet_environment", lambda: ("dotnet", {"VPK_TOKEN": "x", "A": "b"})
    )
    return ran


def test_pack_gives_the_package_the_feed_and_the_zip(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ran = _fake_vpk(pack, monkeypatch)

    made = pack.pack(Path("vpk"), tmp_path / "AutoGPT.app", "1.2.3", tmp_path / "out", [])

    assert {what: file.name for what, file in made.items()} == {
        "package": "AutoGPTLocalPC-1.2.3-osx-arm64-full.nupkg",
        "feed": "releases.osx-arm64.json",
        "portable": "AutoGPTLocalPC-osx-arm64-Portable.zip",
    }
    ((command, env),) = ran
    assert command == pack.pack_command(
        Path("vpk"), tmp_path / "AutoGPT.app", "1.2.3", tmp_path / "out", []
    )
    # Told what is on its command line and nothing else: vpk reads its
    # options from the environment too.
    assert env == {"A": "b"}


@pytest.mark.parametrize("left_out", ["package", "feed", "portable"])
def test_pack_stops_when_vpk_leaves_a_file_out(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, left_out: str
) -> None:
    names = {"package": pack.package_name("1.2.3"), "feed": pack.FEED, "portable": pack.PORTABLE}
    _fake_vpk(pack, monkeypatch, leaves_out=names[left_out])

    with pytest.raises(SystemExit, match=re.escape(names[left_out])):
        pack.pack(Path("vpk"), tmp_path / "AutoGPT.app", "1.2.3", tmp_path / "out", [])


def test_pack_takes_an_empty_folder_only(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """vpk reads the releases a folder already holds, and asks at a
    terminal what to do about one of the same version."""
    ran = _fake_vpk(pack, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "releases.osx-arm64.json").write_bytes(b"an earlier run's")

    with pytest.raises(SystemExit, match="is not empty"):
        pack.pack(Path("vpk"), tmp_path / "AutoGPT.app", "1.2.3", out, [])
    assert ran == []


def _unzips(monkeypatch: pytest.MonkeyPatch, pack: ModuleType) -> None:
    """`ditto -x -k`, done here as any OS unpacks a zip."""

    def ditto(command: list[str], **_how: Any) -> subprocess.CompletedProcess[bytes]:
        assert command[:3] == ["/usr/bin/ditto", "-x", "-k"]
        with zipfile.ZipFile(command[3]) as held:
            held.extractall(command[4])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pack.subprocess, "run", ditto)


@pytest.mark.parametrize(
    "missing",
    ["Contents/MacOS/AutoGPT", "Contents/MacOS/UpdateMac", "Contents/Resources/sq.version"],
)
def test_what_vpk_packed_must_hold_the_program_the_updater_and_the_note(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: str
) -> None:
    """The installer is made from the app as vpk packed it. One without
    the updater would install an app that never updates itself."""
    _unzips(monkeypatch, pack)
    wanted = ["Contents/MacOS/AutoGPT", "Contents/MacOS/UpdateMac", "Contents/Resources/sq.version"]
    whole, lacking = tmp_path / "whole.zip", tmp_path / "lacking.zip"
    for archive, files in (
        (whole, wanted),
        (lacking, [file for file in wanted if file != missing]),
    ):
        with zipfile.ZipFile(archive, "w") as held:
            for file in files:
                held.writestr(f"AutoGPT.app/{file}", b"x")

    assert pack.packed_app(whole, tmp_path / "a") == tmp_path / "a" / "AutoGPT.app"
    with pytest.raises(SystemExit, match=re.escape(missing.replace("/", os.sep))):
        pack.packed_app(lacking, tmp_path / "b")


# ── The installer ────────────────────────────────────────────────────────────

_SYNTHESIZED = """<?xml version="1.0" encoding="utf-8" standalone="no"?>
<installer-gui-script minSpecVersion="1">
    <pkg-ref id="co.agpt.autogpt.localpc.pkg"/>
    <options customize="never" require-scripts="false"/>
</installer-gui-script>
"""


def test_the_installer_installs_for_the_account_that_opens_it_and_no_other(
    pack: ModuleType,
) -> None:
    """Not for the whole Mac, which takes an administrator and leaves an
    app its own account can't replace (the updater asks nothing), and not
    into a folder of a person's choosing, which the entry that starts the
    app at login would then name."""
    described = ElementTree.fromstring(pack.distribution(_SYNTHESIZED))

    (domains,) = described.findall("domains")
    assert domains.attrib == {
        "enable_anywhere": "false",
        "enable_currentUserHome": "true",
        "enable_localSystem": "false",
    }
    # Under the account's home, so `~/Applications`.
    assert pack.INSTALL_LOCATION == "/Applications"
    # macOS's Installer says "Install AutoGPT" for it.
    assert [title.text for title in described.findall("title")] == ["AutoGPT"]
    # And what productbuild wrote is all still there.
    assert [ref.attrib["id"] for ref in described.findall("pkg-ref")] == [pack.COMPONENT]
    assert described.find("options") is not None


def test_a_distribution_with_nothing_to_add_to_stops_the_build(pack: ModuleType) -> None:
    with pytest.raises(SystemExit, match="installer-gui-script"):
        pack.distribution("<something-else/>")


def test_the_app_stays_where_the_installer_puts_it(pack: ModuleType) -> None:
    """macOS's Installer otherwise looks for a copy of the same app
    anywhere on the Mac and installs over that one, wherever it is: the
    login entry and the updater would then be for an app in some folder."""
    analysed = plistlib.dumps(
        [{"RootRelativeBundlePath": "AutoGPT.app", "BundleIsRelocatable": True}]
    )

    (part,) = plistlib.loads(pack.not_relocatable(analysed))

    assert part == {"RootRelativeBundlePath": "AutoGPT.app", "BundleIsRelocatable": False}
    for other in ([], [{}, {}], {"BundleIsRelocatable": True}):
        with pytest.raises(SystemExit, match="the one app"):
            pack.not_relocatable(plistlib.dumps(other))


def _fake_tools(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, leaves_no_installer: bool = False
) -> list[list[str]]:
    """macOS's tools as they would answer: `ditto` copies, `pkgbuild
    --analyze` finds the one app, `productbuild --synthesize` describes
    it, and the last `productbuild` writes the installer."""
    ran: list[list[str]] = []

    def ditto(command: list[str], **_how: Any) -> subprocess.CompletedProcess[bytes]:
        ran.append(command)
        Path(command[-1]).mkdir(parents=True)
        return subprocess.CompletedProcess(command, 0)

    def run(command: list[str], *, env: dict[str, str]) -> None:
        ran.append(command)
        if "--analyze" in command:
            Path(command[-1]).write_bytes(plistlib.dumps([{"BundleIsRelocatable": True}]))
        elif "--synthesize" in command:
            Path(command[-1]).write_text(_SYNTHESIZED, encoding="utf-8")
        elif not leaves_no_installer:
            Path(command[-1]).write_bytes(b"made")

    monkeypatch.setattr(pack.subprocess, "run", ditto)
    monkeypatch.setattr(pack, "run", run)
    return ran


def test_the_installer_puts_the_packed_app_in_applications_and_opens_it(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ran = _fake_tools(pack, monkeypatch)
    work, out = tmp_path / "work", tmp_path / "Setup.pkg"

    made = pack.make_installer(tmp_path / "packed" / "AutoGPT.app", "1.2.3-dev.7", out, work, None)

    assert made == out and out.is_file()
    copied, analysed, part, described, product = ran
    # The app as vpk packed it, with its links and modes.
    assert copied == [
        "/usr/bin/ditto",
        str(tmp_path / "packed" / "AutoGPT.app"),
        str(work / "payload" / "AutoGPT.app"),
    ]
    assert analysed[:2] == ["/usr/bin/pkgbuild", "--analyze"]
    assert part[0] == "/usr/bin/pkgbuild"
    assert _given(part, "--root") == str(work / "payload")
    assert _given(part, "--identifier") == "co.agpt.autogpt.localpc.pkg"
    assert _given(part, "--install-location") == "/Applications"
    # A package's version is numbers and dots.
    assert _given(part, "--version") == "1.2.3"
    assert plistlib.loads(Path(_given(part, "--component-plist")).read_bytes()) == [
        {"BundleIsRelocatable": False}
    ]
    assert described[:2] == ["/usr/bin/productbuild", "--synthesize"]
    assert product[0] == "/usr/bin/productbuild" and product[-1] == str(out)
    assert "--sign" not in product
    assert 'enable_localSystem="false"' in Path(_given(product, "--distribution")).read_text(
        encoding="utf-8"
    )
    # Once the app is in place the Installer opens it, as the account it
    # installed for, from where it installed it.
    scripts = Path(_given(part, "--scripts"))
    assert sorted(script.name for script in scripts.iterdir()) == ["postinstall", "preinstall"]
    for script in scripts.iterdir():
        assert os.access(script, os.X_OK) or sys.platform == "win32"
        # As a Mac's shell reads it, whatever OS wrote it.
        assert b"\r" not in script.read_bytes()
        text = script.read_text(encoding="utf-8")
        assert text.startswith("#!/bin/sh\n") and text.rstrip().endswith("exit 0")
    assert (scripts / "postinstall").read_text(encoding="utf-8") == pack.POSTINSTALL
    assert (scripts / "preinstall").read_text(encoding="utf-8") == pack.PREINSTALL
    assert '    /usr/bin/open "$2/AutoGPT.app"\n' in pack.POSTINSTALL


# ── The Installer's two scripts, by what they do ─────────────────────────────

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="a Mac's shell and its processes")

_WAITS = "import time; print('ready', flush=True); time.sleep(120)"
_IGNORES_STOP = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print('ready', flush=True); time.sleep(120)"
)
# No process has this number, on a Mac or on Linux: it is above the highest
# either gives one. A signal to it reaches nothing.
_NO_PROCESS = 4_194_306


class _Processes:
    """Stand-ins for what runs on a Mac, and for the `ps` the Installer's
    script asks. Each is a real process of the test's own, said to be the
    program at whatever path the test names, and `ps` lists those that
    still run."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.table, self.asked = folder / "processes", folder / "ps-was-asked"
        self.fails = folder / "ps-fails"
        self.table.write_text("", encoding="utf-8")
        self.ps = folder / "ps"
        self.ps.write_text(
            "#!/bin/sh\n"
            f'echo asked >> "{self.asked}"\n'
            f'[ -e "{self.fails}" ] && exit 1\n'
            "while read -r always pid program; do\n"
            '    if [ "$always" = always ] || kill -0 "$pid" 2>/dev/null; then\n'
            '        echo "  $pid $program"\n'
            "    fi\n"
            f'done < "{self.table}"\n',
            encoding="utf-8",
        )
        self.ps.chmod(0o755)
        self.started: list[subprocess.Popen[bytes]] = []

    def start(self, program: Path | str, does: str = _WAITS) -> subprocess.Popen[bytes]:
        process = subprocess.Popen([sys.executable, "-c", does], stdout=subprocess.PIPE)
        assert process.stdout is not None and process.stdout.readline().strip() == b"ready"
        self.started.append(process)
        # Waited for as it ends: one that has ended is then gone to
        # `kill -0`, as it is gone to a Mac's `ps`.
        threading.Thread(target=process.wait, daemon=True).start()
        self.say(process.pid, program)
        return process

    def say(self, pid: int, program: Path | str, *, always: bool = False) -> None:
        with self.table.open("a", encoding="utf-8") as table:
            table.write(f"{'always' if always else 'while-it-runs'} {pid} {program}\n")

    def times_asked(self) -> int:
        return (
            len(self.asked.read_text(encoding="utf-8").splitlines()) if self.asked.exists() else 0
        )

    def ended_with(self, process: subprocess.Popen[bytes]) -> int | None:
        """What `process` ended with, once it has, or None for one that
        still runs a moment later."""
        deadline = time.monotonic() + 30
        while process.returncode is None and time.monotonic() < deadline:
            time.sleep(0.02)
        return process.returncode

    def runs(self, process: subprocess.Popen[bytes]) -> bool:
        time.sleep(0.2)
        return process.returncode is None

    def end(self) -> None:
        for process in self.started:
            if process.returncode is None:
                process.kill()
            process.wait(30)
            if process.stdout is not None:
                process.stdout.close()


@pytest.fixture
def processes(tmp_path: Path) -> Iterator[_Processes]:
    stand_ins = _Processes(tmp_path)
    try:
        yield stand_ins
    finally:
        stand_ins.end()


def _an_app_at(target: Path, record: Path, tray: int = 0) -> Path:
    """An app where the Installer installs to, whose own program writes
    down what it was started with, and whether process `tray` ran then."""
    app = target / "AutoGPT.app"
    program = app / "Contents" / "MacOS" / "AutoGPT"
    program.parent.mkdir(parents=True)
    program.write_text(
        "#!/bin/sh\n"
        f"ran=no; kill -0 {tray or _NO_PROCESS} 2>/dev/null && ran=yes\n"
        f'echo "$* (the app ran: $ran)" >> "{record}"\n',
        encoding="utf-8",
    )
    program.chmod(0o755)
    return app


def _before_an_install(
    pack: ModuleType, processes: _Processes, target: Path | str
) -> subprocess.CompletedProcess[str]:
    """Run the script the Installer runs before it puts the app in place,
    as the Installer does, with the stand-in for `ps` and shorter waits."""
    asks = "/bin/ps -axo pid=,comm="
    assert pack.PREINSTALL.count(asks) == 1
    script = pack.PREINSTALL.replace(asks, f'"{processes.ps}" -axo pid=,comm=')
    for wait, shorter in (
        ("/bin/sleep 0.5\n", "/bin/sleep 0.02\n"),
        ("/bin/sleep 1\n", "/bin/sleep 0.05\n"),
    ):
        assert script.count(wait) == 1
        script = script.replace(wait, shorter)
    file = processes.folder / "preinstall"
    file.write_text(script, encoding="utf-8")
    return subprocess.run(
        ["/bin/sh", str(file), "AutoGPT.pkg", str(target), "/", "/"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@posix_only
def test_what_runs_from_the_app_is_ended_whatever_its_folder_is_called(
    pack: ModuleType, processes: _Processes, tmp_path: Path
) -> None:
    """The Installer would otherwise change the files under a running
    app, and the app it opens afterwards would find one running and end.

    A home folder's name is no pattern. Read as one, a bracket in it stops
    the look with an error, which went unseen, and a star or a `[x]`
    matches another folder's programs. So every process is told by the
    file its program is, letter for letter: what runs from the app is
    ended, the driver in its own folder among it, and what runs from a
    folder that only reads like the app's is left alone."""
    home = tmp_path / "ho(me [x] a.b*"
    target, record = home / "Applications", tmp_path / "asked"
    like_it = tmp_path / "ho(me x a.b and more" / "Applications" / "AutoGPT.app"
    tray = processes.start(target / "AutoGPT.app" / "Contents" / "MacOS" / "AutoGPT")
    app = _an_app_at(target, record, tray.pid)
    driver = processes.start(app / "Contents" / "Frameworks" / "cua_driver" / "bin" / "cua-driver")
    others = [
        processes.start("/usr/sbin/cfprefsd"),
        # An app beside it whose name begins the same.
        processes.start(target / "AutoGPT.app.old" / "Contents" / "MacOS" / "AutoGPT"),
        # One the app's path matches where it is read as a pattern.
        processes.start(like_it / "Contents" / "MacOS" / "AutoGPT"),
        # One that was only given the app's path.
        processes.start(f"/usr/bin/open {app}/Contents/MacOS/AutoGPT"),
    ]

    done = _before_an_install(pack, processes, target)

    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    # Asked to quit first, as the menu's Quit asks, while it still ran.
    assert record.read_text(encoding="utf-8") == "--quit (the app ran: yes)\n"
    assert processes.ended_with(tray) == -signal.SIGTERM
    assert processes.ended_with(driver) == -signal.SIGTERM
    assert [processes.runs(other) for other in others] == [True] * 4


@posix_only
def test_an_app_reached_by_a_link_is_the_same_app(
    pack: ModuleType, processes: _Processes, tmp_path: Path
) -> None:
    """A home folder that is a link to another place: a program is listed
    by either way to it, and both are the app's."""
    real = tmp_path / "the home"
    (real / "Applications").mkdir(parents=True)
    (tmp_path / "home").symlink_to(real)
    target = tmp_path / "home" / "Applications"
    app = _an_app_at(target, tmp_path / "asked")
    by_the_link = processes.start(app / "Contents" / "MacOS" / "AutoGPT")
    as_it_resolves = processes.start(
        real / "Applications" / "AutoGPT.app" / "Contents" / "MacOS" / "autogpt-shim"
    )

    done = _before_an_install(pack, processes, target)

    assert done.returncode == 0
    assert processes.ended_with(by_the_link) == -signal.SIGTERM
    assert processes.ended_with(as_it_resolves) == -signal.SIGTERM


@posix_only
def test_what_does_not_stop_when_asked_is_ended_once_it_had_its_time(
    pack: ModuleType, processes: _Processes, tmp_path: Path
) -> None:
    """As long as the app's own watcher gives a connection, in looks half
    a second apart: then it is ended, and the install goes on."""
    target = tmp_path / "Applications"
    app = _an_app_at(target, tmp_path / "asked")
    stubborn = processes.start(app / "Contents" / "MacOS" / "autogpt-shim", _IGNORES_STOP)

    done = _before_an_install(pack, processes, target)

    assert done.returncode == 0
    assert processes.ended_with(stubborn) == -signal.SIGKILL
    # One look to find it, one after each wait, and one to see it gone.
    assert processes.times_asked() == pack.STOP_LOOKS + 2
    assert pack.STOP_GRACE_SECONDS == macos.STOP_GRACE_SECONDS
    assert pack.STOP_LOOKS * 0.5 == pack.STOP_GRACE_SECONDS


@posix_only
def test_where_the_processes_cant_be_listed_the_install_stops(
    pack: ModuleType, processes: _Processes, tmp_path: Path
) -> None:
    """ "Could not tell" is never "nothing runs": the script ends with 1,
    macOS's Installer stops, and no file of the app that runs is changed.
    Nothing is signalled on a guess."""
    target = tmp_path / "Applications"
    tray = processes.start(target / "AutoGPT.app" / "Contents" / "MacOS" / "AutoGPT")
    _an_app_at(target, tmp_path / "asked", tray.pid)
    processes.fails.write_bytes(b"")

    done = _before_an_install(pack, processes, target)

    assert done.returncode == 1
    assert processes.runs(tray)


@posix_only
def test_where_something_still_runs_from_the_app_the_install_stops(
    pack: ModuleType, processes: _Processes, tmp_path: Path
) -> None:
    """Something this account can't end (another account's program): the
    script has asked it, waited and tried to end it, and it is still
    there."""
    target = tmp_path / "Applications"
    app = _an_app_at(target, tmp_path / "asked")
    processes.say(_NO_PROCESS, app / "Contents" / "MacOS" / "autogpt-shim", always=True)

    done = _before_an_install(pack, processes, target)

    assert done.returncode == 1
    assert processes.times_asked() == pack.STOP_LOOKS + 2


@posix_only
def test_a_first_install_asks_nothing_of_anything(
    pack: ModuleType, processes: _Processes, tmp_path: Path
) -> None:
    """No app is where this one goes, so nothing can run from it."""
    done = _before_an_install(pack, processes, tmp_path / "Applications")

    assert done.returncode == 0 and processes.times_asked() == 0


def test_the_installers_script_asks_ps_as_the_app_does(pack: ModuleType) -> None:
    """Every process, each with the file its program is: `comm`, which on
    a Mac is that file's whole path."""
    assert " ".join(macos._EVERY_PROGRAM) == "/bin/ps -axo pid=,comm="
    assert pack.PREINSTALL.count(" ".join(macos._EVERY_PROGRAM)) == 1
    # And asks the app to quit by the option the app takes for it.
    assert '"$app/Contents/MacOS/AutoGPT" --quit >/dev/null 2>&1\n' in pack.PREINSTALL
    said = (ROOT / "autogpt_local_executor" / "tray" / "app.py").read_text(encoding="utf-8")
    assert '"--quit", action="store_true"' in said


class _AfterAnInstall:
    """The script the Installer runs once the app is in place, run as the
    Installer runs it, with stand-ins: for `open`, which writes down what
    it was given, for the history macOS's Installer writes as it ends an
    install, which is a file of the test's, and for how macOS's `stat`
    is asked for that file's time. Without `deletes`, what the script
    would delete is only written down, in `would-delete`."""

    def __init__(
        self,
        pack: ModuleType,
        folder: Path,
        *,
        deletes: bool = True,
        looks: int = 2,
        after: str = "0.05",
        history: bool = True,
    ) -> None:
        self.folder, self.opened = folder, folder / "opened"
        self.history = folder / "InstallHistory.plist"
        if history:
            self.history.write_bytes(b"what the installs before this one left")
            os.utime(self.history, (1_000_000_000, 1_000_000_000))
        stand_in, stat = folder / "open", folder / "stat"
        stand_in.write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{self.opened}"\n', encoding="utf-8"
        )
        # A file's time as a number: `-f %m` is how macOS's stat is asked.
        stat.write_text(
            '#!/bin/sh\n[ "$1 $2" = "-f %m" ] || exit 64\n'
            'stat -c %Y "$3" 2>/dev/null || /usr/bin/stat -f %m "$3"\n',
            encoding="utf-8",
        )
        script = pack.POSTINSTALL
        swaps = [
            ("/usr/bin/open", f'"{stand_in}"', 1),
            ("/usr/bin/stat -f %m", f'"{stat}" -f %m', 2),
            (f"history={pack.INSTALL_HISTORY}\n", f'history="{self.history}"\n', 1),
            (f"    looks={pack.OPEN_LOOKS}\n", f"    looks={looks}\n", 1),
            (f"    /bin/sleep {pack.OPEN_AFTER_SECONDS}\n", f"    /bin/sleep {after}\n", 1),
        ]
        if not deletes:
            noted, notes = folder / "would-delete", folder / "rm"
            notes.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{noted}"\n', encoding="utf-8")
            notes.chmod(0o755)
            swaps.append(("    rm -rf ", f'    "{notes}" -rf ', 1))
        for old, new, times in swaps:
            assert script.count(old) == times, (old, script.count(old))
            script = script.replace(old, new)
        for made in (stand_in, stat):
            made.chmod(0o755)
        self.file = folder / "postinstall"
        self.file.write_text(script, encoding="utf-8")

    def run(self, target: Path | str, home_said: Path) -> subprocess.CompletedProcess[str]:
        """Run it as the Installer does, which waits for the script's end
        and for its output to be closed, in an environment whose HOME is
        `home_said`."""
        return subprocess.run(
            ["/bin/sh", str(self.file), "AutoGPT.pkg", str(target), "/", "/"],
            env={"HOME": str(home_said), "PATH": "/usr/bin:/bin"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def the_installer_ends_the_install(self) -> None:
        self.history.write_bytes(b"with this install in it")
        os.utime(self.history, (1_000_000_500, 1_000_000_500))

    def opened_with(self, seconds: float = 30) -> list[str]:
        """What `open` was given, once it was asked."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not self.opened.exists():
            time.sleep(0.02)
        return self.opened.read_text(encoding="utf-8").splitlines() if self.opened.exists() else []


def _fetched(home: Path, app: str = "AutoGPTLocalPC") -> Path:
    """A version an app fetched, kept where Velopack keeps one on a Mac."""
    package = hooks.fetched_folder(home).parent / app / "packages" / "a-version.nupkg"
    package.parent.mkdir(parents=True, exist_ok=True)
    package.write_bytes(b"fetched")
    return package


@posix_only
def test_the_app_is_opened_only_once_the_installer_has_ended_the_install(
    pack: ModuleType, tmp_path: Path
) -> None:
    """From the moment an app has been opened, macOS asks its person before
    another program changes anything of it. The Installer is not done with
    the app when its scripts end: it then marks the app as touched. With
    the app opened by the script itself, that was a change to an opened
    app, and macOS asked "Installer.app would like to modify apps on your
    Mac" on top of the app's first window.

    So the script ends at once, with the app not opened and none of its
    output held open (the Installer waits for both), and what it left
    running opens the app once the Installer has written its history,
    which is the last thing it does."""
    target = tmp_path / "the home" / "Applications"
    after = _AfterAnInstall(pack, tmp_path, looks=pack.OPEN_LOOKS, after="0.2")

    began = time.monotonic()
    done = after.run(target, tmp_path)
    took = time.monotonic() - began

    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    # Not for as long as its looks last: the Installer goes on at once.
    assert took < pack.OPEN_LOOKS * 0.25 / 2
    time.sleep(1.0)
    assert not after.opened.exists(), "opened while the Installer was still at work"
    after.the_installer_ends_the_install()
    assert after.opened_with() == [f"{target}/AutoGPT.app"]


@posix_only
def test_the_app_is_opened_a_moment_after_the_install_ended_and_not_at_once(
    pack: ModuleType, tmp_path: Path
) -> None:
    """The Installer still tells macOS of the app it installed once its
    history is written: the app is opened a moment later than that."""
    target = tmp_path / "Applications"
    after = _AfterAnInstall(pack, tmp_path, looks=pack.OPEN_LOOKS, after="1.5")
    after.run(target, tmp_path)

    after.the_installer_ends_the_install()
    time.sleep(0.9)
    assert not after.opened.exists()
    assert after.opened_with() == [f"{target}/AutoGPT.app"]
    assert pack.OPEN_AFTER_SECONDS >= 2


@posix_only
@pytest.mark.parametrize("history", [True, False], ids=["never-written", "not-there"])
def test_where_the_installer_writes_no_history_the_app_is_opened_when_the_looks_run_out(
    pack: ModuleType, tmp_path: Path, history: bool
) -> None:
    """A macOS that keeps no such history, or one that could not be
    read: the app is opened all the same, once the looks have run out,
    by which time the Installer has long been done. Ten seconds of them."""
    target = tmp_path / "Applications"
    after = _AfterAnInstall(pack, tmp_path, looks=6, history=history)

    began = time.monotonic()
    after.run(target, tmp_path)

    assert after.opened_with() == [f"{target}/AutoGPT.app"]
    assert time.monotonic() - began >= 6 * 0.25
    assert pack.OPEN_LOOKS * 0.25 == 10


def test_the_script_waits_for_the_history_macos_writes_as_an_install_ends(
    pack: ModuleType,
) -> None:
    """`Successfully wrote install history to
    /Library/Receipts/InstallHistory.plist` is what macOS's Installer
    logs after `Touched bundle`, as the last of an install."""
    assert pack.INSTALL_HISTORY == "/Library/Receipts/InstallHistory.plist"
    assert f"history={pack.INSTALL_HISTORY}\n" in pack.POSTINSTALL
    # Nothing of the script opens the app but what it leaves running.
    waiting = pack.POSTINSTALL[pack.POSTINSTALL.index("(\n") : pack.POSTINSTALL.index("\n) ")]
    assert pack.POSTINSTALL.count("/usr/bin/open") == waiting.count("/usr/bin/open") == 1


@posix_only
def test_an_install_takes_away_what_an_earlier_install_had_fetched(
    pack: ModuleType, tmp_path: Path
) -> None:
    """A version that was fetched for an install that is gone must not go
    in over the one a person just installed. The folder is the one the
    app's removal takes away, in the home the Installer installed for:
    by where it installed to, not by whatever HOME its script was started
    with. Another app's stay, and then the app is opened."""
    home, said = tmp_path / "the home", tmp_path / "another home"
    target = home / "Applications"
    ours, theirs, elsewhere = _fetched(home), _fetched(home, "AnotherApp"), _fetched(said)
    assert ours.parent.parent == hooks.fetched_folder(home)
    after = _AfterAnInstall(pack, tmp_path)

    done = after.run(target, said)

    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    # By the time the script has ended, and not by what it left running.
    assert not hooks.fetched_folder(home).exists()
    assert theirs.is_file() and elsewhere.is_file()
    assert after.opened_with() == [f"{target}/AutoGPT.app"]


@posix_only
@pytest.mark.parametrize("target", ["somewhere/else", "Applications", "", "/Applications", "/"])
def test_where_it_was_installed_to_is_no_applications_folder_of_a_home_nothing_is_deleted(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """The home is known only by the folder the app goes into. Any other
    place the script is given, or none, names no home: nothing is deleted
    there, under it, or at the top of the disk, which is what is left of
    `/Applications` once that folder's name is taken off."""
    monkeypatch.chdir(tmp_path)
    after = _AfterAnInstall(pack, tmp_path, deletes=False)

    done = after.run(target, tmp_path)

    assert done.returncode == 0
    assert after.opened_with() == [f"{target}/AutoGPT.app"]
    assert not (tmp_path / "would-delete").exists()


@posix_only
def test_what_an_install_deletes_is_the_one_folder_of_the_home_it_installed_for(
    pack: ModuleType, tmp_path: Path
) -> None:
    home = tmp_path / "the home"
    after = _AfterAnInstall(pack, tmp_path, deletes=False)

    after.run(home / "Applications", tmp_path / "another")

    assert after.opened_with()
    assert (tmp_path / "would-delete").read_text(encoding="utf-8").splitlines() == [
        "-rf",
        str(hooks.fetched_folder(home)),
    ]


def test_the_installer_is_signed_only_with_an_identity_it_is_given(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ran = _fake_tools(pack, monkeypatch)

    pack.make_installer(
        tmp_path / "AutoGPT.app", "1.2.3", tmp_path / "Setup.pkg", tmp_path / "work", "Installer ID"
    )

    product = ran[-1]
    assert _given(product, "--sign") == "Installer ID"


def test_a_run_that_leaves_no_installer_stops(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_tools(pack, monkeypatch, leaves_no_installer=True)

    with pytest.raises(SystemExit, match="Setup.pkg"):
        pack.make_installer(
            tmp_path / "AutoGPT.app", "1.2.3", tmp_path / "Setup.pkg", tmp_path / "work", None
        )


def test_the_installer_is_made_on_a_mac_alone(
    pack: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "argv", ["pack_macos_app.py", "app.zip", "--out", str(tmp_path / "o")])

    with pytest.raises(SystemExit, match="made on a Mac"):
        pack.main()
    assert not (tmp_path / "o").exists()


# ── The workflow ─────────────────────────────────────────────────────────────


def _steps() -> list[tuple[str, str]]:
    """The build job's steps, by name, each with its text."""
    text = STANDALONE.read_text(encoding="utf-8")
    found = list(re.finditer(r"^      - name: (.+)$", text, re.MULTILINE))
    ends = [step.start() for step in found[1:]] + [len(text)]
    return [(step[1], text[step.start() : end]) for step, end in zip(found, ends)]


def test_the_installer_is_made_of_the_app_that_was_checked_and_then_proved() -> None:
    """In that order, on the machine that built the app, and nowhere
    else: the app is opened and read first, then packed, then the
    installer is run."""
    steps = dict(_steps())
    names = list(steps)
    opened = "Open the app, read it and take pictures of it (macOS, Apple silicon)"
    made = "Make the Mac installer (macOS, Apple silicon)"
    proved = "Install, update and remove the app with the installer (macOS, Apple silicon)"

    assert names.index(opened) < names.index(made) < names.index(proved)
    for name in (made, proved):
        assert "        if: matrix.target == 'macos-arm64'\n" in steps[name]
    assert (
        "python scripts/pack_macos_app.py dist/AutoGPT-macos-arm64.zip --out dist/mac-setup "
        '"${made_for[@]}"\n'
    ) in steps[made]
    assert (
        "python scripts/check_macos_install.py dist/AutoGPT-macos-arm64.zip --setup dist/mac-setup "
        '"${made_for[@]}" --pictures dist/installer-pictures\n'
    ) in steps[proved]
    # A release's build takes the release's version, and any other the
    # run's number, in both steps alike: the check looks for the files the
    # packer named.
    for name in (made, proved):
        assert 'made_for=(--build-number "$BUILD_NUMBER")\n' in steps[name]
        assert 'made_for=(--release "$RELEASE")\n' in steps[name]


def test_the_installer_and_its_pictures_are_kept_with_the_run_and_attached_to_no_release() -> None:
    """Under names of their own, which the release's job does not fetch:
    attaching the Mac's files to a release is a change of its own."""
    steps = dict(_steps())
    files = steps["Keep the installer, the package and the feed (macOS, Apple silicon)"]
    pictures = steps["Keep the pictures of the install (macOS, Apple silicon)"]

    assert "          name: local-executor-app-installer-macos-arm64\n" in files
    assert "          path: local_executor/dist/mac-setup/*\n" in files
    assert "          if-no-files-found: error\n" in files
    assert "        if: matrix.target == 'macos-arm64'\n" in files
    # Also where a check failed: a picture says what was on the screen.
    assert "        if: always() && matrix.target == 'macos-arm64'\n" in pictures
    assert "          name: local-executor-app-installer-pictures-macos-arm64\n" in pictures
    assert "          path: local_executor/dist/installer-pictures\n" in pictures
    release = RELEASE.read_text(encoding="utf-8")
    assert "local-executor-app-" not in release
    assert "osx-arm64" not in release and "Setup.pkg" not in release


# ── What the proof goes by ───────────────────────────────────────────────────


def test_the_check_goes_by_the_apps_own_words_names_and_folders(check: ModuleType) -> None:
    assert check.UPDATE_READY == model.UPDATE_READY
    assert check.REMOVAL == hooks.BEFORE_REMOVAL
    said = (ROOT / "autogpt_local_executor" / "tray" / "updates.py").read_text(encoding="utf-8")
    assert f'logger.info("{check.UPDATED} %s", self.version)' in said
    assert check.SOURCE == config.environment_variable("update_source")
    assert check.PLATFORM == config.environment_variable("platform_url")
    assert check.OWN == config.environment_variable("fallback_dir")
    home = Path("/Users/someone")
    assert home / check.FETCHED == hooks.fetched_folder(home)
    # Velopack's updater writes its log under the app's ID once it has
    # found the app, and under its own name before.
    assert [log.name for log in check.UPDATER_LOGS] == [
        "velopack_AutoGPTLocalPC.log",
        "velopack.log",
    ]


def test_the_check_reads_the_trays_log_where_a_mac_keeps_it(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(install.platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert tmp_path / check.LOGS == install.default_stdout_log().parent


def test_the_version_the_check_updates_to_is_above_the_builds_and_no_releases(
    check: ModuleType,
) -> None:
    """Above the version being checked, so that the app takes it. Marked
    as the check's, and below the release after, so that it could never
    be taken for one."""
    for version in ("0.0.1-dev.389", "0.12.1", "1.2.3"):
        later = check.later_version(version, 1)

        assert updates.is_version(later) and updates.newer(later, version)
        assert "-check." in later
    assert check.later_version("0.12.1", 4) == "0.12.2-check.4"
    assert updates.newer("0.12.2", check.later_version("0.12.1", 4))
    with pytest.raises(SystemExit, match="no version"):
        check.later_version("next", 1)


def test_the_check_tells_an_install_that_is_not_the_checked_app(check: ModuleType) -> None:
    """Every file the checked app's, byte for byte, but for what Velopack
    adds: its updater, its note of the version and the link to that."""
    checked = {"Contents/MacOS/AutoGPT": "a" * 64, "Contents/Info.plist": "b" * 64}
    added = {
        "Contents/MacOS/UpdateMac": "c" * 64,
        "Contents/Resources/sq.version": "d" * 64,
        "Contents/MacOS/sq.version": "-> ../Resources/sq.version",
    }
    assert check.ADDED == ("Contents/MacOS/UpdateMac", "Contents/Resources/sq.version")

    assert check.unlike_the_app(checked, {**checked, **added}) == []
    assert check.unlike_the_app(
        checked, {**checked, **added, "Contents/MacOS/AutoGPT": "e" * 64}
    ) == ["Contents/MacOS/AutoGPT is not the checked app's"]
    assert check.unlike_the_app(checked, {**added, "Contents/Info.plist": "b" * 64}) == [
        "Contents/MacOS/AutoGPT is not the checked app's"
    ]
    assert check.unlike_the_app(checked, {**checked, **added, "Contents/MacOS/more": "f" * 64}) == [
        "Contents/MacOS/more is in no checked app"
    ]
    without_updater = {name: held for name, held in added.items() if "UpdateMac" not in name}
    assert check.unlike_the_app(checked, {**checked, **without_updater}) == [
        "Contents/MacOS/UpdateMac is missing"
    ]


def test_the_check_reads_the_version_velopack_notes_in_an_app(
    check: ModuleType, tmp_path: Path
) -> None:
    app = tmp_path / "AutoGPT.app"
    assert check.version_noted(app) is None
    note = app / check.VERSION_NOTE
    note.parent.mkdir(parents=True)
    note.write_text(
        "<package><metadata><id>AutoGPTLocalPC</id><version>0.0.2-check.1</version>"
        "</metadata></package>",
        encoding="utf-8",
    )

    assert check.version_noted(app) == "0.0.2-check.1"


def test_the_check_runs_only_on_an_account_that_has_no_app(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """It installs for real, in the account it runs as, and removes what
    it installed: an app that is there already is a person's."""
    setup = tmp_path / "setup"
    setup.mkdir()
    version = check.version_of_no_release(0)
    for name in (check.SETUP, check.package_name(version)):
        (setup / name).write_bytes(b"x")
    (setup / check.FEED).write_text(
        json.dumps({"Assets": [{"FileName": check.package_name(version)}]}), encoding="utf-8"
    )
    home = tmp_path / "home"
    theirs = home / "Applications" / "AutoGPT.app"
    theirs.mkdir(parents=True)
    (theirs / "kept").write_bytes(b"a person's")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "argv", ["check_macos_install.py", "app.zip", "--setup", str(setup)])
    monkeypatch.setattr(check, "failures", [])

    with pytest.raises(SystemExit, match="is there already"):
        check.main()
    assert (theirs / "kept").read_bytes() == b"a person's"


# ── Removal, on a Mac ────────────────────────────────────────────────────────


def _entry(home: Path, command: list[str]) -> Path:
    file = macos.login_agent_file(home)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(plistlib.dumps(macos.login_agent(command)))
    return file


def test_removal_takes_the_entry_that_starts_this_app_at_login(tmp_path: Path) -> None:
    """Whatever options the entry gives the program: the removal does not
    know which the app was started with."""
    program = "/Users/someone/Applications/AutoGPT.app/Contents/MacOS/AutoGPT"
    file = _entry(tmp_path, [program, "--platform-url", "https://example.test"])

    assert macos.forget_login_entry(program, tmp_path) is True
    assert not file.exists()
    assert macos.forget_login_entry(program, tmp_path) is False


def test_removal_leaves_an_entry_that_starts_another_copy(tmp_path: Path) -> None:
    """A copy unpacked elsewhere wrote it, and still starts from it."""
    file = _entry(tmp_path, ["/Users/someone/Downloads/AutoGPT.app/Contents/MacOS/AutoGPT"])
    before = file.read_bytes()

    removed = macos.forget_login_entry(
        "/Users/someone/Applications/AutoGPT.app/Contents/MacOS/AutoGPT", tmp_path
    )

    assert removed is False and file.read_bytes() == before


@pytest.mark.parametrize("held", [b"not a plist", plistlib.dumps(["a list"]), plistlib.dumps({})])
def test_removal_leaves_a_file_that_is_no_entry(tmp_path: Path, held: bytes) -> None:
    file = macos.login_agent_file(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_bytes(held)

    assert (
        macos.forget_login_entry("/Applications/AutoGPT.app/Contents/MacOS/AutoGPT", tmp_path)
        is False
    )
    assert file.read_bytes() == held


@pytest.mark.parametrize(("system", "layer"), [("darwin", "macos"), ("win32", "windows")])
def test_removal_asks_the_os_it_runs_on_to_forget_the_entry(
    monkeypatch: pytest.MonkeyPatch, system: str, layer: str
) -> None:
    asked: list[tuple[str, str]] = []
    for name in ("macos", "windows"):
        module = importlib.import_module(f"autogpt_local_executor.tray.{name}")
        monkeypatch.setattr(
            module,
            "forget_login_entry",
            lambda program, _name=name: asked.append((_name, program)) or True,
        )
    monkeypatch.setattr(packaged, "tray_command", lambda: ["/the/program", "--an-option"])
    monkeypatch.setattr(sys, "platform", system)

    hooks._stop_starting_at_login()

    assert asked == [(layer, "/the/program")]


def test_removal_on_linux_has_no_entry_to_forget(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("macos", "windows"):
        module = importlib.import_module(f"autogpt_local_executor.tray.{name}")
        monkeypatch.setattr(module, "forget_login_entry", lambda program: pytest.fail("asked"))
    monkeypatch.setattr(sys, "platform", "linux")

    hooks._stop_starting_at_login()


def test_a_macs_removal_takes_the_versions_the_app_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Velopack keeps them outside the app on a Mac, and nothing of
    Velopack's runs at a Mac's removal. Another app's are left."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    ours = hooks.fetched_folder()
    theirs = ours.parent / "AnotherApp"
    for folder in (ours / "packages", theirs / "packages"):
        folder.mkdir(parents=True)
        (folder / "a-version.nupkg").write_bytes(b"x")

    monkeypatch.setattr(sys, "platform", "win32")
    hooks._forget_what_was_fetched()
    assert ours.is_dir(), "on Windows they are in the folder Velopack deletes"

    monkeypatch.setattr(sys, "platform", "darwin")
    hooks._forget_what_was_fetched()
    assert not ours.exists() and (theirs / "packages" / "a-version.nupkg").is_file()
    # Nothing there is nothing to do.
    hooks._forget_what_was_fetched()


def test_removal_does_each_part_whatever_became_of_the_one_before(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The login entry, then what was fetched, then the sign-ins and the
    state: one that fails stops none of the others."""
    done: list[str] = []

    def login() -> None:
        done.append("login")
        raise OSError("the entry could not be removed")

    monkeypatch.setattr(hooks, "_own", lambda: tmp_path)
    monkeypatch.setattr(hooks, "_stop_starting_at_login", login)
    monkeypatch.setattr(hooks, "_forget_what_was_fetched", lambda: done.append("fetched"))
    monkeypatch.setattr(hooks, "sign_out", lambda sign_ins: done.append("sign-ins"))
    monkeypatch.setattr(hooks, "_forget_state", lambda own, states: done.append("state"))

    hooks.remove_from_this_account()

    assert done == ["login", "fetched", "sign-ins", "state"]


# ── What the build holds ─────────────────────────────────────────────────────


def test_only_the_app_holds_what_it_updates_itself_with(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Mac's app holds Velopack's package and its licence. The
    command-line folder of the same build, which the terminal's install
    takes, holds neither, and no other Mac's build is made into an app."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    build = importlib.import_module("build_standalone")
    licences = {
        "velopack-1.2.161": ["LICENSE"],
        "velopack-extras-1.0": ["LICENSE"],
        "keyring-25.6.0": ["LICENSE"],
    }

    assert build.MAC_APP_PACKAGES == ("velopack",)
    assert build.without_the_apps_own(licences, "macos-arm64") == {
        "velopack-extras-1.0": ["LICENSE"],
        "keyring-25.6.0": ["LICENSE"],
    }
    for target in ("macos-x86_64", "windows-x86_64", "linux-x86_64"):
        assert build.without_the_apps_own(licences, target) == licences


def test_the_check_gives_each_connection_a_new_audit_log(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The check's keychain keeps nothing, so a connection that found the
    log of the one before would say that a setting keeps AutoGPT from
    starting, which is the check's doing and not the app's. The log goes
    once the connection that last said anything has ended: not while it
    runs, not while it is still ending, and never the next one's."""
    monkeypatch.setenv("HOME", str(tmp_path))
    session = check.Session({check.OWN: str(tmp_path / "own")})
    app = check.Installed(tmp_path / "Applications" / "AutoGPT.app", tmp_path, session, tmp_path)
    # Which processes run is the test's to say, by numbers of its own: a
    # real one's number can be given out again once it has ended.
    running = {11}
    monkeypatch.setattr(app, "runs", lambda pid: pid in running)
    logs = tmp_path / check.LOGS
    logs.mkdir(parents=True)
    state = tmp_path / "own" / "state" / "0123456789abcdef"
    state.mkdir(parents=True)

    def says(phase: str, pid: int, at: float) -> None:
        word = {"phase": phase, "pid": pid, "written_at": at}
        (state / "status.json").write_text(json.dumps(word), encoding="utf-8")

    def kept() -> list[str]:
        return sorted(log.name for log in logs.iterdir())

    def gone() -> bool:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and "audit.log" in kept():
            time.sleep(0.02)
        return kept() == ["tray.log"]

    with check.a_new_audit_log_for_each_connection(app):
        for name in ("audit.log", "audit.log.1", "tray.log"):
            (logs / name).write_text("kept", encoding="utf-8")
        says("running", 11, 1.0)
        time.sleep(0.4)
        assert kept() == ["audit.log", "audit.log.1", "tray.log"]
        # Its last word is written, and it has not ended yet.
        says("stopped", 11, 2.0)
        time.sleep(0.4)
        assert kept() == ["audit.log", "audit.log.1", "tray.log"]
        running.clear()
        assert gone()
        # The next connection's log, while that last word still stands.
        (logs / "audit.log").write_text("the next one's", encoding="utf-8")
        time.sleep(0.4)
        assert kept() == ["audit.log", "tray.log"]
        says("stopped", 12, 4.0)
        assert gone()


# ── What the check tells the session, and takes back ─────────────────────────


def _told(check: ModuleType, monkeypatch: pytest.MonkeyPatch, fails_at: int = 0) -> list[str]:
    """`launchctl` as the check calls it, written down, failing at call
    number `fails_at`."""
    told: list[str] = []

    def launchctl(command: list[str], *, check: bool) -> subprocess.CompletedProcess[bytes]:
        assert command[0] == "/bin/launchctl"
        told.append(" ".join(command[1:]))
        if len(told) == fails_at:
            if check:
                raise subprocess.CalledProcessError(1, command)
            raise OSError("launchctl could not be run")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(check.subprocess, "run", launchctl)
    return told


def test_what_the_session_was_told_is_taken_back_at_the_end(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every app the account opens meanwhile is told the same, a keychain
    that keeps nothing among it: none of it may outlast the check."""
    told = _told(check, monkeypatch)
    session = check.Session({"A": "1", "B": "2"})

    with session:
        assert told == ["setenv A 1", "setenv B 2"]
    assert told[2:] == ["unsetenv B", "unsetenv A"]
    session.take_back()
    assert len(told) == 4, "taken back once"


def test_a_set_up_that_fails_part_of_the_way_takes_back_what_it_had_told(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one that failed as well: a telling that was cut short may have
    been heard."""
    told = _told(check, monkeypatch, fails_at=2)

    with pytest.raises(subprocess.CalledProcessError):
        with check.Session({"A": "1", "B": "2", "C": "3"}):
            pytest.fail("the check went on with a session that was told half")
    assert told == ["setenv A 1", "setenv B 2", "unsetenv B", "unsetenv A"]


def test_one_that_cant_be_taken_back_does_not_keep_the_others(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    told = _told(check, monkeypatch, fails_at=3)

    with check.Session({"A": "1", "B": "2"}):
        pass
    assert told == ["setenv A 1", "setenv B 2", "unsetenv B", "unsetenv A"]


@posix_only
@pytest.mark.parametrize("told_to_end_by", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_check_that_is_told_to_end_takes_back_what_it_told_the_session(
    tmp_path: Path, told_to_end_by: str
) -> None:
    """A job that is cancelled, a terminal that is closed, Ctrl+C: the
    check ends with an exception, and everything it set up is taken back
    on the way out. Left to the signal's own way, it would end at once
    and leave a person's Mac telling every app it opens to keep nothing
    in the keychain."""
    record, stand_in = tmp_path / "told", tmp_path / "launchctl"
    stand_in.write_text(f'#!/bin/sh\necho "$*" >> "{record}"\n', encoding="utf-8")
    stand_in.chmod(0o755)
    runs = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
        "import check_macos_install as check\n"
        f"check.LAUNCHCTL = {str(stand_in)!r}\n"
        "check.end_as_one_interrupted()\n"
        "with check.Session({'A': '1', 'B': '2'}):\n"
        "    print('ready', flush=True)\n"
        "    time.sleep(120)\n"
    )
    running = subprocess.Popen([sys.executable, "-c", runs], stdout=subprocess.PIPE)
    try:
        assert running.stdout is not None and running.stdout.readline().strip() == b"ready"
        running.send_signal(getattr(signal, told_to_end_by))
        ended = running.wait(60)
    finally:
        if running.poll() is None:
            running.kill()
            running.wait(30)
        if running.stdout is not None:
            running.stdout.close()

    assert record.read_text(encoding="utf-8").splitlines() == [
        "setenv A 1",
        "setenv B 2",
        "unsetenv B",
        "unsetenv A",
    ]
    # By an exception, and not by the signal's own way. For the two the
    # check takes it is the check's own, and it ends with the number a
    # shell gives such an end. Python makes Ctrl+C an exception itself,
    # and once that is through ends the program as the signal would have.
    number = int(getattr(signal, told_to_end_by))
    assert ended == (-number if told_to_end_by == "SIGINT" else 128 + number)


class _Reached(Exception):
    pass


def test_the_check_ends_as_one_interrupted_from_before_it_sets_anything_up(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Once the check has refused what it refuses, and before its first
    folder is made."""
    setup = tmp_path / "setup"
    setup.mkdir()
    version = check.version_of_no_release(0)
    for name in (check.SETUP, check.package_name(version)):
        (setup / name).write_bytes(b"x")
    (setup / check.FEED).write_text(
        json.dumps({"Assets": [{"FileName": check.package_name(version)}]}), encoding="utf-8"
    )
    home = tmp_path / "home"
    home.mkdir()

    def reached() -> None:
        raise _Reached

    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "argv", ["check_macos_install.py", "app.zip", "--setup", str(setup)])
    monkeypatch.setattr(check, "failures", [])
    monkeypatch.setattr(check, "end_as_one_interrupted", reached)
    monkeypatch.setattr(check.tempfile, "mkdtemp", lambda **_how: pytest.fail("set up first"))
    monkeypatch.setattr(check, "Pictures", lambda *_given: pytest.fail("set up first"))

    with pytest.raises(_Reached):
        check.main()
    assert sorted(path.name for path in home.iterdir()) == []


def test_the_checks_clean_up_ends_what_runs_from_the_app_and_nothing_else(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By the file each process's program is, as it is written: a folder's
    name is no pattern here either."""
    app = Path("/Users/ho(me [x]*/Applications/AutoGPT.app")
    listing = "\n".join(
        [
            f"  101 {app.as_posix()}/Contents/MacOS/AutoGPT",
            f"  102 {app.as_posix()}/Contents/Frameworks/cua_driver/bin/cua-driver",
            "  103 /Users/ho(me x and more/Applications/AutoGPT.app/Contents/MacOS/AutoGPT",
            f"  104 {app.as_posix()}.old/Contents/MacOS/AutoGPT",
            "  105 /usr/sbin/cfprefsd",
            "not a process's line",
        ]
    )
    asked: list[list[str]] = []
    signalled: list[tuple[int, int]] = []

    def ps(command: list[str], **_how: Any) -> subprocess.CompletedProcess[str]:
        asked.append(command)
        return subprocess.CompletedProcess(command, 0, listing, "")

    monkeypatch.setattr(check.subprocess, "run", ps)
    monkeypatch.setattr(check.os, "kill", lambda pid, number: signalled.append((pid, number)))

    check.end_what_runs_from(app.as_posix())

    assert asked == [["/bin/ps", "-axo", "pid=,comm="]]
    assert signalled == [(101, signal.SIGTERM), (102, signal.SIGTERM)]


# ── What the check holds of the order of an install ──────────────────────────

_INSTALL_LOG = """\
2026-12-07 10:49:12+00 Mac installd[1725]: PackageKit: ----- Begin install -----
2026-12-07 10:49:13+00 Mac package_script_service[1730]: PackageKit: Executing script "postinstall" in /tmp/x
2026-12-07 10:49:13+00 Mac installd[1725]: PackageKit: Touched bundle /Users/runner/Applications/AutoGPT.app
2026-12-07 10:49:13+00 Mac installd[1725]: Successfully wrote install history to /Library/Receipts/InstallHistory.plist
2026-12-07 10:49:13+00 Mac installd[1725]: PackageKit: ----- End install -----
2026-12-07 04:23:27-06 Mac installd[1725]: PackageKit: ----- End install -----
a line that is no line of the log's ----- End install -----
"""


def test_the_check_reads_when_macos_ended_each_install(check: ModuleType) -> None:
    """By the log's own times, each with the zone the log wrote it in."""
    utc = datetime.UTC
    assert check.installs_ended(_INSTALL_LOG) == [
        datetime.datetime(2026, 12, 7, 10, 49, 13, tzinfo=utc),
        datetime.datetime(2026, 12, 7, 10, 23, 27, tzinfo=utc),
    ]
    assert check.installs_ended("") == []
    assert check.END_OF_INSTALL in _INSTALL_LOG


def test_the_check_reads_when_a_process_began(check: ModuleType) -> None:
    """As `ps -o lstart=` writes it, in this computer's own time: with two
    spaces before a day of one digit."""
    began = check.began_at("Mon Dec  7 10:52:21 2026\n")

    assert began is not None and began.tzinfo is not None
    assert (began.year, began.month, began.day) == (2026, 12, 7)
    assert began.replace(tzinfo=None) == datetime.datetime(2026, 12, 7, 10, 52, 21)
    assert check.began_at("") is None and check.began_at("no such process") is None


def test_the_check_fails_an_app_that_was_opened_before_the_installer_was_done(
    check: ModuleType,
) -> None:
    """What made macOS ask "Installer.app would like to modify apps on
    your Mac": the app was opened in the second the Installer ended its
    install, or before. Held to at least a second after, by the two
    clocks the check has, which count in whole seconds."""
    utc = datetime.UTC
    since = datetime.datetime(2026, 12, 7, 10, 49, 0, tzinfo=utc)
    ended = datetime.datetime(2026, 12, 7, 10, 49, 13, tzinfo=utc)

    def began(second: int) -> datetime.datetime:
        return datetime.datetime(2026, 12, 7, 10, 49, second, tzinfo=utc)

    # As it was: opened by the script, in the same second.
    assert check.opened_once_done(_INSTALL_LOG, began(13), since)[0] is False
    assert check.opened_once_done(_INSTALL_LOG, began(12), since)[0] is False
    # As it is: a moment after.
    ok, said = check.opened_once_done(_INSTALL_LOG, began(15), since)
    assert ok is True and "10:49:13" in said and "10:49:15" in said
    # An install the check did not make is none to go by, and neither is
    # a process whose beginning can't be told.
    assert (
        check.opened_once_done(_INSTALL_LOG, began(15), ended + datetime.timedelta(seconds=1))[0]
        is False
    )
    assert check.opened_once_done(_INSTALL_LOG, None, since)[0] is False
    assert check.opened_once_done("", began(15), since)[0] is False


def test_the_check_tells_macos_being_asked_about_changing_apps(check: ModuleType) -> None:
    """Any word of that service in macOS's privacy log while the check
    installed: a question to the person, or one answered for them. Not
    the lines of a reset someone made by hand."""
    log = (
        "2026-12-07 10:49:13.300 I  tccd[385:2027] [com.apple.TCC:access] AUTHREQ_CTX: msgID=1.1, "
        "function=TCCAccessRequest, service=kTCCServiceSystemPolicyAppBundles\n"
        "2026-12-07 10:49:03.021 I  tccutil[1693:2078] [com.apple.TCC:access] SEND: function="
        "TCCAccessResetInternal, service=kTCCServiceSystemPolicyAppBundles,\n"
        "2026-12-07 10:49:03.023 I  tccd[385:2027] [com.apple.TCC:access] REQUEST_MSG: msgID=1693.1\n"
        '    service="kTCCServiceSystemPolicyAccessibility"\n'
    )

    assert check.MODIFY_APPS == "kTCCServiceSystemPolicyAppBundles"
    assert check.asked_to_modify_apps(log) == [log.splitlines()[0]]
    assert check.asked_to_modify_apps("") == []


def _failures(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the checks that run from here on say failed."""
    standalone = importlib.import_module("check_standalone")
    failed: list[str] = []
    monkeypatch.setattr(standalone, "failures", failed)
    return failed


@pytest.mark.parametrize(("second", "fails"), [(13, True), (15, False)])
def test_the_check_holds_each_install_to_that_order(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, second: int, fails: bool
) -> None:
    log = tmp_path / "install.log"
    log.write_text(_INSTALL_LOG, encoding="utf-8")
    monkeypatch.setattr(check, "INSTALL_LOG", log)
    failed = _failures(monkeypatch)
    began = datetime.datetime(2026, 12, 7, 10, 49, second, tzinfo=datetime.UTC)
    app = SimpleNamespace(began=lambda: began)

    check.check_opened_once_done(app, began.replace(second=0), "the app")

    assert bool(failed) is fails
    if fails:
        assert "only once macOS's Installer had ended the install" in failed[0]


def test_an_install_log_that_cant_be_read_fails_the_order_and_says_so(
    check: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Not known is not in order."""
    monkeypatch.setattr(check, "INSTALL_LOG", tmp_path / "no-such-log")
    failed = _failures(monkeypatch)
    began = datetime.datetime(2026, 12, 7, 10, 49, 15, tzinfo=datetime.UTC)

    check.check_opened_once_done(SimpleNamespace(began=lambda: began), began, "the app")

    assert len(failed) == 1
    assert "macOS's install log could not be read" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("logged", "fails"),
    [
        ("", False),
        ("10:49:13.300 I tccd[385] AUTHREQ_CTX: service=kTCCServiceSystemPolicyAppBundles\n", True),
        (
            "10:49:03.021 I tccutil[1693] TCCAccessResetInternal, service=kTCCServiceSystemPolicyAppBundles\n",
            False,
        ),
        (None, False),
    ],
    ids=["nothing", "asked", "a-reset-by-hand", "log-not-read"],
)
def test_the_check_fails_where_macos_was_asked_whether_something_may_modify_apps(
    check: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    logged: str | None,
    fails: bool,
) -> None:
    """The alert "Installer.app would like to modify apps on your Mac" is
    macOS asking this, and so is the same question answered for the
    person. On a Mac whose System Integrity Protection is off macOS asks
    nothing of the kind, and the check says that this is such a Mac."""
    asked_since: list[datetime.datetime] = []

    def privacy_log(since: datetime.datetime) -> str | None:
        asked_since.append(since)
        return logged

    def csrutil(command: list[str], **_how: Any) -> subprocess.CompletedProcess[str]:
        assert command == ["/usr/bin/csrutil", "status"]
        return subprocess.CompletedProcess(
            command, 0, "System Integrity Protection status: disabled.\n", ""
        )

    monkeypatch.setattr(check, "privacy_log", privacy_log)
    monkeypatch.setattr(check.subprocess, "run", csrutil)
    failed = _failures(monkeypatch)
    since = datetime.datetime(2026, 12, 7, 10, 49, 0, tzinfo=datetime.UTC)

    check.check_nothing_asked_to_modify_apps(since)

    assert asked_since == [since]
    assert bool(failed) is fails
    said = capsys.readouterr().out
    assert "System Integrity Protection is off on this Mac" in said
    assert ("privacy log could not be read" in said) is (logged is None)


def test_the_privacy_log_is_asked_for_that_service_since_the_check_began(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the account, and as the administrator where the account may
    not read it. None where neither could."""
    ran: list[list[str]] = []
    answers = iter([1, 0])

    def log(command: list[str], **_how: Any) -> subprocess.CompletedProcess[str]:
        ran.append(command)
        return subprocess.CompletedProcess(command, next(answers), "what it says\n", "")

    monkeypatch.setattr(check.subprocess, "run", log)
    since = datetime.datetime(2026, 12, 7, 10, 49, 0).astimezone()

    assert check.privacy_log(since) == "what it says\n"
    plain, as_administrator = ran
    assert plain[:2] == ["/usr/bin/log", "show"] and as_administrator == [
        "/usr/bin/sudo",
        "-n",
        *plain,
    ]
    assert plain[plain.index("--start") + 1] == "2026-12-07 10:49:00"
    assert plain[plain.index("--predicate") + 1] == (
        'subsystem == "com.apple.TCC" AND eventMessage CONTAINS "kTCCServiceSystemPolicyAppBundles"'
    )

    def cant(command: list[str], **_how: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "log: Could not open local log store")

    monkeypatch.setattr(check.subprocess, "run", cant)
    assert check.privacy_log(since) is None
