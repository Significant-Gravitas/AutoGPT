"""The Mac's installer: what the app is installed as, what `vpk` and
macOS's own tools are asked to make (scripts/pack_macos_app.py), and what
the proof of it goes by (scripts/check_macos_install.py).

The installer itself is made and run on a Mac
(.github/workflows/local-executor-standalone.yml). What decides anything
before that is held here, where it runs on every OS.
"""

from __future__ import annotations

import importlib
import json
import os
import plistlib
import re
import subprocess
import sys
import time
import zipfile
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
    """Windows' on Windows and a Mac's on a Mac. Any other OS has no
    installed app, and keeps the name there was before there were two.
    On a Mac the app takes only packages named as the Mac's packer names
    them (tray.updates.unlike_ours)."""
    assert updates.CHANNEL == updates.CHANNELS.get(sys.platform, updates.CHANNELS["win32"])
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
        # Whatever became of what it ran, the install goes on.
        assert text.startswith("#!/bin/sh\n") and text.rstrip().endswith("exit 0")
    assert (scripts / "postinstall").read_text(encoding="utf-8") == pack.POSTINSTALL
    assert (scripts / "preinstall").read_text(encoding="utf-8") == pack.PREINSTALL
    assert '/usr/bin/open "$2/AutoGPT.app"\n' in pack.POSTINSTALL


def test_an_install_takes_away_what_an_earlier_install_had_fetched(pack: ModuleType) -> None:
    """A version that was fetched for an install that is gone must not go
    in over the one a person just installed. The folder is the one the
    app's removal takes away."""
    home = Path("/Users/someone")
    fetched = hooks.fetched_folder(home).relative_to(home).as_posix()

    assert fetched == "Library/Caches/velopack/AutoGPTLocalPC"
    assert f'rm -rf "$HOME/{fetched}"\n' in pack.POSTINSTALL
    assert pack.POSTINSTALL.index("rm -rf") < pack.POSTINSTALL.index("/usr/bin/open")


def test_an_app_that_runs_is_made_to_quit_before_the_installer_replaces_it(
    pack: ModuleType,
) -> None:
    """The Installer would otherwise change the files under a running
    app, and the app it opens afterwards would find one running and end.
    The app is asked as its menu's Quit asks, and what still runs from it
    is ended. Only what runs from the app: the pattern is held to the
    start of a command line, so it matches neither the script itself,
    whose command line names the folder further on, nor another program
    that was given the app's path."""
    lines = pack.PREINSTALL.splitlines()

    assert lines[1] == 'app="$2/AutoGPT.app"'
    assert lines[2] == 'if [ -x "$app/Contents/MacOS/AutoGPT" ]; then'
    asked, ended = lines[3].strip(), lines[4].strip()
    assert asked == '"$app/Contents/MacOS/AutoGPT" --quit >/dev/null 2>&1'
    assert ended == '/usr/bin/pkill -f "^$app/Contents/MacOS/" >/dev/null 2>&1'
    assert lines[5:] == ["fi", "exit 0"]
    # `--quit` is the option the app takes for it.
    said = (ROOT / "autogpt_local_executor" / "tray" / "app.py").read_text(encoding="utf-8")
    assert '"--quit", action="store_true"' in said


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


@pytest.mark.skipif(sys.platform == "win32", reason="a Mac's processes and paths")
def test_the_check_gives_each_connection_a_new_audit_log(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The check's keychain keeps nothing, so a connection that found the
    log of the one before would say that a setting keeps AutoGPT from
    starting, which is the check's doing and not the app's. The log goes
    once a connection has said its last word and has ended: not while it
    runs, not while it is still ending, and never the next one's."""
    monkeypatch.setenv("HOME", str(tmp_path))
    session = check.Session({check.OWN: str(tmp_path / "own")})
    app = check.Installed(tmp_path / "Applications" / "AutoGPT.app", tmp_path, session, tmp_path)
    logs = tmp_path / check.LOGS
    logs.mkdir(parents=True)
    state = tmp_path / "own" / "state" / "0123456789abcdef"
    state.mkdir(parents=True)
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait(30)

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
        says("running", os.getpid(), 1.0)
        time.sleep(0.4)
        assert kept() == ["audit.log", "audit.log.1", "tray.log"]
        # Its last word is written, and it has not ended yet.
        says("stopped", os.getpid(), 2.0)
        time.sleep(0.4)
        assert kept() == ["audit.log", "audit.log.1", "tray.log"]
        says("stopped", ended.pid, 3.0)
        assert gone()
        # The next connection's log, while that last word still stands.
        (logs / "audit.log").write_text("the next one's", encoding="utf-8")
        time.sleep(0.4)
        assert kept() == ["audit.log", "tray.log"]
        says("stopped", ended.pid, 4.0)
        assert gone()
