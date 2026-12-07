"""The Windows Setup: what the app is called, which version a build gets,
and what `vpk` is asked to make (scripts/pack_windows_setup.py).

Setup itself is made and run on a Windows machine
(scripts/check_windows_setup.py, in .github/workflows/local-executor-standalone.yml).
What decides anything before that is held here, where it runs on every OS.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from xml.etree import ElementTree

import pytest

from autogpt_local_executor import packaged
from autogpt_local_executor.tray import model, updates

ROOT = Path(__file__).resolve().parent.parent
PINS = ROOT / "packaging" / "standalone"


@pytest.fixture
def pack(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script, imported as it imports the build script: from its own
    folder."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("pack_windows_setup")


# ── What the app is called ───────────────────────────────────────────────────


def test_the_apps_id_is_the_one_every_install_is_found_by(pack: ModuleType) -> None:
    """Windows keeps an install by this id: its folder, its entry in the
    list of installed apps. An app built under another id would install
    beside the old one, which would never be offered an update again. So
    the id is written out here, and a change to it fails this test."""
    assert pack.PACK_ID == "AutoGPTLocalPC"
    assert re.fullmatch(r"[A-Za-z0-9]+", pack.PACK_ID), "a plain name: no spaces, no dots"
    # Not the name another AutoGPT app would take for its own folder.
    assert pack.PACK_ID != model.NAME


def test_windows_lists_the_app_by_one_name_in_its_three_places(
    pack: ModuleType, check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the Start menu, in the list of installed apps and among what
    starts at login: "AutoGPT Local PC" in each, from one name. Not
    "AutoGPT" alone, which the desktop app (another program of this
    project, on some of the same computers) has for its own shortcut:
    Setup wrote over a shortcut of that name, and the list of installed
    apps showed two things called AutoGPT."""
    from autogpt_local_executor.tray import windows

    # The start-at-login entry is the package's own, by its one name.
    assert windows.RUN_NAME == model.LISTED_AS == "AutoGPT Local PC"
    # The other two are made by the packer, from its one title, which is
    # written out there (the packer runs without this package).
    assert pack.TITLE == model.LISTED_AS
    command = pack.pack_command(Path("vpk.exe"), tmp_path, "0.12.1", tmp_path, [])
    assert command.count(pack.TITLE) == 1
    assert command[command.index("--packTitle") + 1] == pack.TITLE
    # And the Windows proof looks for each under that name: the Start
    # menu's entry, the entry in the list of installed apps, and the entry
    # among what starts at login.
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    assert check.start_menu_entry().name == "AutoGPT Local PC.lnk"
    assert check.RUN_ENTRY == windows.RUN_NAME
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    assert 'entry.get("DisplayName") == pack.TITLE' in script
    # The app's own windows go on saying AutoGPT, and so does its tooltip.
    assert model.NAME == check.APP_SAYS == "AutoGPT" != model.LISTED_AS
    assert model.welcome(signed_in=False, starts_at_login=True).title == "AutoGPT"
    assert model.WELCOME_HEADING == "AutoGPT is on this computer"


def test_the_first_starts_dialog_says_what_the_start_menu_calls_the_app() -> None:
    """Where to find it again, once it has been quit: by the name the
    Start menu has, which is not the name on the dialog."""
    for signed_in in (False, True):
        text = model.welcome(signed_in=signed_in, starts_at_login=True).text
        assert "In the Start menu it is AutoGPT Local PC." in text
    assert model.LISTED_AS in model.WELCOME_START_MENU


def test_the_main_program_is_the_tray_program_with_its_own_icon(pack: ModuleType) -> None:
    assert pack.MAIN_PROGRAM == f"{packaged.TRAY_NAME}.exe"
    assert pack.ICON.is_file()


def test_the_files_are_named_for_the_processor(pack: ModuleType) -> None:
    """So that a build for another processor can sit on the same release:
    its Setup, its package and its feed would each have a name of their
    own. And Setup's name has no version in it, so that its address is the
    same every week."""
    assert pack.CHANNEL == pack.RUNTIME == "win-x64"
    assert pack.SETUP == "AutoGPTLocalPC-win-x64-Setup.exe"
    assert pack.FEED == "releases.win-x64.json"
    assert pack.package_name("0.12.1") == "AutoGPTLocalPC-0.12.1-win-x64-full.nupkg"


def test_the_installed_app_takes_only_packages_named_as_the_packer_names_them(
    pack: ModuleType,
) -> None:
    """The app holds a feed's entry to the packer's own name for its
    package before it fetches anything (tray.updates.unlike_ours). The
    packer runs on a build machine without this package, so each has the
    id and the channel written out: here they are held to each other."""
    assert (updates.APP_ID, updates.CHANNEL) == (pack.PACK_ID, pack.CHANNEL)
    for version in ("0.12.1", pack.version_of_no_release(7), "0.0.2-check.3"):
        assert updates.package_name(version) == pack.package_name(version)
        assert updates.is_version(version)


# ── The version ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tag", "version"),
    [
        ("autogpt-platform-beta-v0.12.1", "0.12.1"),
        ("autogpt-platform-beta-v0.6.52", "0.6.52"),
        ("autogpt-platform-v1.0.0", "1.0.0"),
        ("autogpt-platform-beta-2-v10.20.30", "10.20.30"),
    ],
)
def test_a_release_build_takes_the_releases_version(
    pack: ModuleType, tag: str, version: str
) -> None:
    assert pack.version_of_release(tag) == version


@pytest.mark.parametrize(
    "tag",
    [
        "autogpt-platform-beta-v0.12",
        "autogpt-platform-beta-v0.12.1.4",
        "autogpt-platform-beta-v0.12.1-rc1",
        "autogpt-platform-beta-v0.12.01",
        "autogpt-platform-beta-0.12.1",
        "autogpt-platform-beta",
        "autogpt-platform-vnext",
        "autogpt-v0.12.1",
        "v0.12.1",
        "autogpt-platform-beta-v0.12.1\n",
    ],
)
def test_a_tag_that_gives_no_version_stops_the_build_and_says_so(
    pack: ModuleType, tag: str
) -> None:
    with pytest.raises(SystemExit, match="gives no version for the Windows app"):
        pack.version_of_release(tag)


def test_a_build_for_no_release_is_never_newer_than_a_release(pack: ModuleType) -> None:
    """Its version is a pre-release of 0.0.1, the lowest version vpk packs
    (it refuses 0.0.0-dev.1): every release's version is above it, so an
    app a release installed is never offered a pull request's build. And
    it reads as what it is."""
    from autogpt_local_executor.tray.updates import newer

    assert pack.version_of_no_release() == "0.0.1-dev.0"
    assert pack.version_of_no_release(41) == "0.0.1-dev.41"
    assert newer(pack.version_of_no_release(42), pack.version_of_no_release(41))
    for tag in ("autogpt-platform-beta-v0.0.1", "autogpt-platform-beta-v0.12.1"):
        release = pack.version_of_release(tag)
        assert "-" not in release
        assert newer(release, pack.version_of_no_release(10**9))
        assert not newer(pack.version_of_no_release(10**9), release)
    with pytest.raises(SystemExit, match="not a build's number"):
        pack.version_of_no_release(-1)


# ── What vpk is asked for ────────────────────────────────────────────────────


def _options(command: list[str]) -> dict[str, str]:
    return {
        part: command[index + 1]
        for index, part in enumerate(command[:-1])
        if part.startswith("--") and not command[index + 1].startswith("--")
    }


def test_setup_is_packed_with_the_tray_program_as_its_main_program(
    pack: ModuleType, tmp_path: Path
) -> None:
    command = pack.pack_command(Path("vpk.exe"), tmp_path / "build", "0.12.1", tmp_path / "out", [])
    options = _options(command)

    assert command[:4] == ["vpk.exe", "--legacyConsole", "--skip-updates", "pack"]
    assert options["--packId"] == pack.PACK_ID
    assert options["--packVersion"] == "0.12.1"
    assert options["--packDir"] == str(tmp_path / "build")
    # A windowed program: Velopack starts the main program again after an
    # update, and a console one would come back in a terminal window.
    assert options["--mainExe"] == "autogpt-tray.exe"
    assert options["--packTitle"] == "AutoGPT Local PC"
    assert options["--runtime"] == options["--channel"] == "win-x64"
    assert options["--icon"].endswith("connected.ico")


def test_setup_puts_one_entry_in_the_start_menu_and_none_on_the_desktop(
    pack: ModuleType, tmp_path: Path
) -> None:
    # With no folder of the test's own in it: one under a "Desktop" is not
    # a shortcut there.
    command = pack.pack_command(Path("vpk.exe"), Path("build"), "0.12.1", Path("out"), [])

    assert _options(command)["--shortcuts"] == "StartMenuRoot"
    assert command.count("--shortcuts") == 1
    assert not any("desktop" in part.lower() for part in command)


def test_only_whole_packages_are_made(pack: ModuleType, tmp_path: Path) -> None:
    """A delta is made against the release before, and a release holds its
    own files alone: a computer two releases behind has no package for the
    delta to be applied to. vpk makes deltas unless told not to."""
    command = pack.pack_command(Path("vpk.exe"), tmp_path, "0.12.1", tmp_path, [])

    assert _options(command)["--delta"] == "None"
    assert "--noPortable" in command


def test_the_files_are_signed_only_when_the_job_says_how(pack: ModuleType, tmp_path: Path) -> None:
    assert pack.signing_options({}) == []
    assert pack.signing_options({"AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS": "  "}) == []
    with_params = pack.signing_options(
        {"AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS": "/a /fd SHA256", "UNRELATED": "1"}
    )
    assert with_params == ["--signParams", "/a /fd SHA256"]
    assert pack.signing_options({"AUTOGPT_SHIM_WINDOWS_SIGN_TEMPLATE": "sign {{file}}"}) == [
        "--signTemplate",
        "sign {{file}}",
    ]
    assert pack.signing_options({"AUTOGPT_SHIM_WINDOWS_TRUSTED_SIGNING_FILE": "m.json"}) == [
        "--azureTrustedSignFile",
        "m.json",
    ]
    command = pack.pack_command(Path("vpk.exe"), tmp_path, "0.12.1", tmp_path, with_params)
    assert command[-2:] == with_params
    unsigned = pack.pack_command(Path("vpk.exe"), tmp_path, "0.12.1", tmp_path, [])
    assert not any(part.startswith("--sign") or part.startswith("--azure") for part in unsigned)


def test_no_certificate_or_key_is_kept_in_the_repository() -> None:
    """Signing is a setting of the job. A certificate committed for a test
    would be one more thing that can sign as this project."""
    kinds = {".pfx", ".p12", ".pem", ".key", ".cer", ".crt", ".snk", ".pvk", ".spc"}
    kept = [name for name in _the_repositorys_files() if Path(name).suffix.lower() in kinds]

    assert kept == []


def _the_repositorys_files() -> list[str]:
    """The files here that git keeps, and the new ones it would take: what
    is in a commit, or about to be. One that git ignores was never the
    repository's (a certificate of a developer's own, for a build they
    sign themselves), and failed this where every file was looked at.
    Where this is no checkout, every file outside what a build leaves."""
    asks = ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    try:
        listed = subprocess.run(
            asks, capture_output=True, check=True, timeout=120, env=_no_repository_named()
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return [
            path.relative_to(ROOT).as_posix()
            for path in ROOT.rglob("*")
            if path.is_file() and not {"build", "dist", ".venv"} & set(path.relative_to(ROOT).parts)
        ]
    return [name for name in listed.decode("utf-8", "surrogateescape").split("\0") if name]


def _no_repository_named() -> dict[str, str]:
    """This environment without git's own variables. A hook that runs the
    tests has GIT_DIR and GIT_INDEX_FILE set for the repository it runs
    in: with those, `git -C` elsewhere still reads, and writes, that one."""
    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


def test_the_rule_reads_what_git_keeps_and_not_what_it_ignores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("git") is None:
        pytest.skip("no git here")
    for name in ("committed.txt", "new.pem", "ignored.cer"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / ".gitignore").write_text("ignored.cer\n", encoding="utf-8")
    # As under a hook of another repository: none of it is that one's.
    elsewhere = tmp_path.parent / f"{tmp_path.name}-another-repository"
    monkeypatch.setenv("GIT_DIR", str(elsewhere / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(elsewhere / ".git" / "index"))
    quiet = {"capture_output": True, "check": True, "env": _no_repository_named()}
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "--quiet"], **quiet)  # type: ignore[call-overload]
    # Whatever this account has git ignore everywhere (`*.pem`, say): this
    # repository goes by its own .gitignore alone.
    nothing = tmp_path.parent / f"{tmp_path.name}-ignores-nothing"
    nothing.write_bytes(b"")
    subprocess.run([*git, "config", "core.excludesFile", str(nothing)], **quiet)  # type: ignore[call-overload]
    subprocess.run([*git, "add", "committed.txt"], **quiet)  # type: ignore[call-overload]

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(sys.modules[__name__], "ROOT", tmp_path)
        files = _the_repositorys_files()

    assert sorted(files) == [".gitignore", "committed.txt", "new.pem"]
    assert not elsewhere.exists()


class _Made:
    """A stand-in for running a command: it writes down what was run, and
    for `vpk pack` leaves the files vpk does."""

    def __init__(self, leave: list[str]) -> None:
        self.ran: list[list[str]] = []
        self.shown: list[list[str]] = []
        self.env: list[dict[str, str]] = []
        self._leave = leave

    def __call__(self, command: list[str], *, env: dict[str, str], shown: list[str] | None = None):
        self.ran.append(command)
        self.shown.append(shown or command)
        self.env.append(dict(env))
        if "pack" in command:
            out = Path(command[command.index("--outputDir") + 1])
            for name in self._leave:
                (out / name).write_bytes(name.encode())


def test_pack_keeps_setup_the_package_and_the_feed_and_no_more(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vpk also writes a list for its own upload command and a feed in an
    older form. Neither is for a computer, so neither goes on a release."""
    wanted = [pack.SETUP, pack.package_name("0.12.1"), pack.FEED]
    made = _Made([*wanted, "assets.win-x64.json", "RELEASES-win-x64"])
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    monkeypatch.delenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS", raising=False)
    out = tmp_path / "out"

    files = pack.pack(Path("vpk.exe"), tmp_path / "build", "0.12.1", out)

    assert sorted(path.name for path in out.iterdir()) == sorted(wanted)
    assert {what: file.name for what, file in files.items()} == {
        "setup": pack.SETUP,
        "package": pack.package_name("0.12.1"),
        "feed": pack.FEED,
    }


def test_pack_stops_when_vpk_leaves_a_file_out(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pack, "run", _Made([pack.SETUP, pack.FEED]))
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))

    with pytest.raises(SystemExit, match="vpk left no AutoGPTLocalPC-0.12.1-win-x64-full.nupkg"):
        pack.pack(Path("vpk.exe"), tmp_path / "build", "0.12.1", tmp_path / "out")


def test_pack_takes_an_empty_folder_only(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vpk reads the releases a folder holds already, and would make a
    delta against one and list it in the feed."""
    made = _Made([])
    monkeypatch.setattr(pack, "run", made)
    out = tmp_path / "out"
    out.mkdir()
    (out / pack.package_name("0.12.0")).write_bytes(b"an earlier release's")

    with pytest.raises(SystemExit, match="is not empty"):
        pack.pack(Path("vpk.exe"), tmp_path / "build", "0.12.1", out)
    assert made.ran == []


def test_a_signing_setting_is_not_printed(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It can hold a certificate's password, and a build's log is public."""
    made = _Made([pack.SETUP, pack.package_name("0.12.1"), pack.FEED])
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    monkeypatch.setenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS", "/f cert /p hunter2")

    pack.pack(Path("vpk.exe"), tmp_path / "build", "0.12.1", tmp_path / "out")

    assert "/f cert /p hunter2" in made.ran[0]
    assert "hunter2" not in " ".join(made.shown[0])
    assert made.shown[0][made.shown[0].index("--signParams") + 1] == "********"
    # Nothing else of the command is hidden.
    assert made.shown[0][: made.shown[0].index("--signParams")] == made.ran[0][:-2]


def test_a_command_that_fails_is_said_as_it_was_shown(
    pack: ModuleType, capfd: pytest.CaptureFixture[str]
) -> None:
    """Left to raise, the error named the command as it was run, and the
    build's log had the certificate's password after all."""
    fails = [sys.executable, "-c", "import sys; sys.exit(3)", "--signParams", "/f cert /p hunter2"]
    shown = [*fails[:-1], "********"]

    with pytest.raises(SystemExit) as ended:
        pack.run(fails, env=dict(os.environ), shown=shown)

    said = str(ended.value)
    assert said.startswith("It ended with 3: ") and said.endswith("--signParams ********")
    assert ended.value.__cause__ is None and ended.value.__context__ is None
    printed = capfd.readouterr()
    assert "hunter2" not in said + printed.out + printed.err

    # One that ends well ends nothing.
    pack.run([sys.executable, "-c", "pass"], env=dict(os.environ))


def test_the_packer_is_told_nothing_by_the_shell_that_builds(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """vpk takes each option from a variable named for it as well. One
    left in the shell that builds signed files this run notes as unsigned
    (the check then compares them with the build's bytes), or put a
    shortcut on the desktop."""
    made = _Made([pack.SETUP, pack.package_name("0.12.1"), pack.FEED])
    monkeypatch.setattr(pack, "run", made)
    theirs = {"PATH": "p", "DOTNET_ROOT": "r", "VPKG": "not vpk's"}
    stray = {"VPK_SIGN_PARAMS": "/f other", "vpk_shortcuts": "Desktop", "VPK_EXCLUDE": ".*"}
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {**theirs, **stray}))

    pack.pack(Path("vpk.exe"), tmp_path / "build", "0.12.1", tmp_path / "out", signing=[])

    assert made.env == [theirs]


def test_a_run_notes_which_signing_options_it_gave_the_packer(
    pack: ModuleType, tmp_path: Path
) -> None:
    """The check that opens Setup has to know whether the packer was told
    to sign: the files it signs are no longer the build's bytes. The names
    of the options are written down, and never what a setting holds."""
    assert pack.signing_noted(tmp_path) is None

    pack.note_signing(tmp_path, ["--signParams", "/f cert /p hunter2"])

    assert pack.signing_noted(tmp_path) == ["--signParams"]
    assert "hunter2" not in (tmp_path / pack.SIGNING_NOTE).read_text(encoding="utf-8")

    pack.note_signing(tmp_path, [])

    assert pack.signing_noted(tmp_path) == []
    for no_note in ("", "not json", '{"--signParams": true}', "[1]"):
        (tmp_path / pack.SIGNING_NOTE).write_text(no_note, encoding="utf-8")
        assert pack.signing_noted(tmp_path) is None, no_note


@pytest.mark.parametrize(
    ("setting", "noted"),
    [("/a /fd SHA256", ["--signParams"]), ("", [])],
    ids=["told how to sign", "not told"],
)
def test_the_run_that_makes_setup_notes_what_it_gave_the_packer(
    pack: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    noted: list[str],
) -> None:
    """The whole run, with stand-ins for vpk: what the note says is what
    `vpk pack` was given, from the job's settings."""
    archive = tmp_path / "autogpt-shim-windows-x86_64.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for program in ("autogpt-tray.exe", "autogpt-shim.exe"):
            bundle.writestr(f"autogpt-shim/{program}", program)
    made = _Made([pack.SETUP, pack.package_name("0.0.1-dev.7"), pack.FEED])
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    monkeypatch.setattr(pack, "fetch_vpk", lambda work: work / "vpk.exe")
    for name in pack.SIGNING:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    if setting:
        monkeypatch.setenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS", setting)
    work = tmp_path / "work"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pack_windows_setup.py", str(archive), "--out", str(tmp_path / "out")]
        + ["--work", str(work), "--build-number", "7"],
    )

    pack.main()

    assert pack.signing_noted(work) == noted
    (command,) = made.ran
    assert ("--signParams" in command) is bool(setting)
    if setting:
        assert command[command.index("--signParams") + 1] == setting


_NOT_SIGNED = {"AUTOGPT_SHIM_WINDOWS_SIGNING_SET_UP": "true"}
_RELEASE = "autogpt-platform-beta-v0.12.1"


@pytest.mark.parametrize(
    ("release", "signing", "environ", "made"),
    [
        (_RELEASE, [], _NOT_SIGNED, False),
        (_RELEASE, [], {"AUTOGPT_SHIM_WINDOWS_SIGNING_SET_UP": " True\n"}, False),
        # Handed what it signs with: a release's own run, or one by hand on
        # the default branch.
        (_RELEASE, ["--signParams", "/a /fd SHA256"], _NOT_SIGNED, True),
        # Nothing set up to sign with: unsigned, as every build is so far.
        (_RELEASE, [], {"AUTOGPT_SHIM_WINDOWS_SIGNING_SET_UP": "false"}, True),
        (_RELEASE, [], {"AUTOGPT_SHIM_WINDOWS_SIGNING_SET_UP": ""}, True),
        (_RELEASE, [], {}, True),
        # For no release: a pull request's build is never signed.
        (None, [], _NOT_SIGNED, True),
    ],
)
def test_a_release_that_would_go_out_unsigned_from_a_repository_that_signs_is_not_built(
    pack: ModuleType,
    release: str | None,
    signing: list[str],
    environ: dict[str, str],
    made: bool,
) -> None:
    """A run by hand on a branch that is not the default one is handed no
    signing settings. Its unsigned Setup, package and feed were attached
    to the release all the same, and every later run kept them."""
    refused = pack.unsigned_release(release, signing, environ)

    assert (refused is None) is made
    if refused is not None:
        assert refused.startswith(
            f"The Windows app for the release {_RELEASE} would not be signed, and this "
            "repository is set up to sign it."
        )
        assert "Start the run again on the default branch:" in refused
        assert f"--ref <default branch> -f tag={_RELEASE}" in refused


def test_the_refusal_names_the_default_branch_and_the_command_to_run(pack: ModuleType) -> None:
    environ = {**_NOT_SIGNED, "AUTOGPT_SHIM_DEFAULT_BRANCH": "master"}

    refused = pack.unsigned_release(_RELEASE, [], environ)

    assert refused is not None
    assert "or that was started by hand on the default branch (master)." in refused
    assert (
        "    gh workflow run local-executor-release.yml --ref master " f"-f tag={_RELEASE}\n"
    ) in refused
    assert "Nothing was made." in refused
    # In the words of a build's log: what happened, and what to do.
    assert not {"vulnerab", "attack", "exploit"} & set(re.findall(r"[a-z]+", refused.lower()))


def test_the_run_stops_before_it_fetches_unpacks_or_runs_anything(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the step that would make the three files, and with none of them
    made: the job fails there, and nothing is attached."""
    archive = tmp_path / "autogpt-shim-windows-x86_64.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for program in ("autogpt-tray.exe", "autogpt-shim.exe"):
            bundle.writestr(f"autogpt-shim/{program}", program)
    made = _Made([pack.SETUP, pack.package_name("0.12.1"), pack.FEED])
    fetched: list[Path] = []
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    monkeypatch.setattr(pack, "fetch_vpk", lambda work: fetched.append(work) or work / "vpk.exe")
    for name in pack.SIGNING:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv(pack.SIGNING_SET_UP, "true")
    monkeypatch.setenv(pack.DEFAULT_BRANCH, "master")
    work, out = tmp_path / "work", tmp_path / "out"
    arguments = ["pack_windows_setup.py", str(archive), "--out", str(out), "--work", str(work)]
    monkeypatch.setattr(sys, "argv", [*arguments, "--release", _RELEASE])

    with pytest.raises(SystemExit) as stopped:
        pack.main()

    assert str(stopped.value).startswith(f"The Windows app for the release {_RELEASE} would not")
    assert "--ref master" in str(stopped.value)
    assert made.ran == [] and fetched == []
    assert not work.exists() and not out.exists()

    # The same run, handed what it signs with, is made and signed.
    monkeypatch.setenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS", "/a /fd SHA256")
    pack.main()
    assert "--signParams" in made.ran[0] and pack.signing_noted(work) == ["--signParams"]
    # And one for no release is made unsigned, whatever is set up.
    for_none = _Made([pack.SETUP, pack.package_name("0.0.1-dev.0"), pack.FEED])
    monkeypatch.setattr(pack, "run", for_none)
    monkeypatch.delenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS")
    monkeypatch.setattr(sys, "argv", [*arguments[:3], str(tmp_path / "out-2"), *arguments[4:]])
    pack.main()
    assert "--signParams" not in for_none.ran[0] and pack.signing_noted(work) == []


def test_pack_signs_as_it_is_told_whatever_the_settings_say(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that names the signing options is taken at its word: none
    means not signed, with the job's settings there or not."""
    made = _Made([pack.SETUP, pack.package_name("0.12.1"), pack.FEED])
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    monkeypatch.setenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS", "/a /fd SHA256")

    pack.pack(Path("vpk.exe"), tmp_path / "build", "0.12.1", tmp_path / "out", signing=[])

    assert not {"--signParams", "--signTemplate", "--azureTrustedSignFile"} & set(made.ran[0])


# ── vpk itself ───────────────────────────────────────────────────────────────


def _pinned_velopack() -> str:
    (pin,) = re.findall(
        r"^velopack==([0-9.]+) ; sys_platform == 'win32' \\$",
        (PINS / "requirements.txt").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    return pin


def test_the_packer_and_the_package_the_app_calls_are_one_version(pack: ModuleType) -> None:
    """Velopack releases the two together: Setup and the updater come out
    of the packer, and the app's side of an update out of the package. And
    the licence text kept is that version's."""
    version, digest = pack.vpk_pin()

    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert version == _pinned_velopack()
    asked_for = (PINS / "requirements.in").read_text(encoding="utf-8")
    assert f"\nvelopack=={version}; sys_platform == 'win32'\n" in asked_for
    licence = (PINS / "notices" / f"velopack-{version}" / "LICENSE").read_text(encoding="utf-8")
    assert "Velopack Ltd." in licence and "Permission is hereby granted" in licence


def test_the_app_holds_velopack_on_windows_alone() -> None:
    """Windows is where Setup installs it. No other build holds the
    package, and the app there runs without it."""
    spec = (PINS / "autogpt-shim.spec").read_text(encoding="utf-8")
    windows = spec[spec.index("if ON_WINDOWS:\n    hidden +=") :]
    windows = windows[: windows.index("\n\n")]

    assert '"velopack", "velopack.velopack"' in windows
    assert spec.count('"velopack"') == 1
    locked = (PINS / "requirements.txt").read_text(encoding="utf-8")
    assert re.findall(r"^velopack==.*$", locked, re.MULTILINE) == [
        f"velopack=={_pinned_velopack()} ; sys_platform == 'win32' \\"
    ]


def test_the_windows_build_carries_velopacks_licence(pack: ModuleType) -> None:
    """The build copies the licence of every package it holds, and walks
    them from the shim's own requirements, which Velopack's is not one of."""
    build = importlib.import_module("build_standalone")

    assert build.WINDOWS_PACKAGES == ("velopack",)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "vpk==1.2.161\n",
        "vpk==1.2.161 --hash=sha256:abc\n",
        "vpk>=1.2.161 --hash=sha256:" + "a" * 64 + "\n",
        "vpk==1.2.161 --hash=sha256:"
        + "a" * 64
        + "\nvpk==1.2.162 --hash=sha256:"
        + "b" * 64
        + "\n",
    ],
)
def test_a_pin_without_a_version_and_a_hash_stops_the_build(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    pin = tmp_path / "vpk.txt"
    pin.write_text("# vpk\n" + text, encoding="utf-8")
    monkeypatch.setattr(pack, "VPK_PIN", pin)

    with pytest.raises(SystemExit, match="must hold one line"):
        pack.vpk_pin()


def test_a_vpk_that_is_not_the_pinned_file_is_never_run(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file is checked before dotnet is given it: installing a tool
    runs nothing of it, and `vpk pack` would."""
    made = _Made([])
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    fetched: list[str] = []

    def another_file(address: str, timeout: float) -> io.BytesIO:
        fetched.append(address)
        return io.BytesIO(b"not the file that was pinned")

    monkeypatch.setattr(pack.urllib.request, "urlopen", another_file)

    with pytest.raises(SystemExit, match="is not the file vpk.txt pins"):
        pack.fetch_vpk(tmp_path)

    version, _digest = pack.vpk_pin()
    assert fetched == [f"https://api.nuget.org/v3-flatcontainer/vpk/{version}/vpk.{version}.nupkg"]
    assert made.ran == []
    assert list((tmp_path / "vpk-package").iterdir()) == []


@pytest.mark.parametrize("named", ["work", "R&D", "it's here"])
def test_the_pinned_vpk_is_installed_from_its_own_folder_alone(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    """With the machine's own package sources left in, dotnet could take
    the tool from one of them, whatever the file that was checked holds.
    Whatever the folder is called: its name went into the file as it was,
    and under `R&D` the file was no XML that dotnet could read."""
    content = b"the pinned file"
    pin = tmp_path / "vpk.txt"
    digest = pack.hashlib.sha256(content).hexdigest()
    pin.write_text(f"vpk==9.9.9 --hash=sha256:{digest}\n", encoding="utf-8")
    monkeypatch.setattr(pack, "VPK_PIN", pin)
    monkeypatch.setattr(pack.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(content))
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    work = tmp_path / named

    def installs(command: list[str], *, env: dict[str, str], shown: list[str] | None = None):
        tool = Path(command[command.index("--tool-path") + 1])
        tool.mkdir()
        for name in ("vpk", "vpk.exe"):
            (tool / name).write_bytes(b"")
        ran.append(command)

    ran: list[list[str]] = []
    monkeypatch.setattr(pack, "run", installs)

    program = pack.fetch_vpk(work)

    assert program.parent == work / "vpk-tool"
    (command,) = ran
    assert command[:6] == ["dotnet", "tool", "install", "vpk", "--version", "9.9.9"]
    config = ElementTree.parse(command[command.index("--configfile") + 1]).getroot()
    [sources] = config.findall("packageSources")
    assert [source.tag for source in sources] == ["clear", "add"]
    assert sources[1].get("value") == str(work / "vpk-package")
    assert [path.name for path in (work / "vpk-package").iterdir()] == ["vpk.9.9.9.nupkg"]


# ── The check that opens Setup ───────────────────────────────────────────────


@pytest.fixture
def check(pack: ModuleType) -> ModuleType:
    return importlib.import_module("check_windows_setup")


@pytest.mark.parametrize(
    ("version", "first", "second"),
    [
        ("0.12.1", "0.12.2-check.1", "0.12.2-check.2"),
        ("0.0.1-dev.41", "0.0.2-check.1", "0.0.2-check.2"),
    ],
)
def test_the_versions_the_check_updates_to_are_above_the_builds_and_no_releases(
    check: ModuleType, version: str, first: str, second: str
) -> None:
    from autogpt_local_executor.tray.updates import newer

    assert (check.later_version(version, 1), check.later_version(version, 2)) == (first, second)
    assert newer(first, version) and newer(second, first)
    # Below the release after: no release's version is ever one of these.
    major, minor, patch = (int(part) for part in first.split("-")[0].split("."))
    assert newer(f"{major}.{minor}.{patch}", second)


def test_the_check_tells_an_install_that_is_not_the_build(check: ModuleType) -> None:
    build = {"autogpt-tray.exe": "a", "_internal/base_library.zip": "b", "LICENSE": "c"}

    assert check.differences(build, {**build, "sq.version": "velopack's own"}) == []
    assert check.differences(
        build, {"autogpt-tray.exe": "changed", "LICENSE": "c", "extra.dll": "d"}
    ) == [
        "_internal/base_library.zip is missing",
        "autogpt-tray.exe is not the build's",
        "extra.dll was added",
    ]


# The files of a build, as far as the proof of them goes: two programs of
# the app's own and a library, which the packer signs when it is told how;
# cua-driver's program, which carries its maker's signature already; and
# files of other kinds, which nothing signs.
_BUILD = {
    "autogpt-tray.exe": b"the tray program",
    "autogpt-shim.exe": b"the console program",
    "_internal/python312.DLL": b"python",
    "_internal/cua_driver/bin/cua-driver.exe": b"the driver, signed by its maker",
    "_internal/_ssl.pyd": b"a module",
    "_internal/base_library.zip": b"modules",
    "licenses/LICENSE.txt": b"a licence",
}
_SIGNED = b", signed by the packer"
_OTHERS = b", signed by somebody else"


def _written(folder: Path, files: dict[str, bytes]) -> Path:
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    return folder


def _named(failed: str) -> list[str]:
    """The differences a failed step of the proof names, at its end."""
    found = re.search(r"\((\[.*\])\)$", failed)
    assert found, failed
    return ast.literal_eval(found[1])


def _thumbprint(of: str) -> str:
    """The thumbprint of a made-up signer's certificate: 40 hex digits in
    capitals, as Windows prints one."""
    return hashlib.sha1(of.encode(), usedforsecurity=False).hexdigest().upper()


_PACKER, _MAKER, _SOMEBODY = (
    _thumbprint("the packer"),
    _thumbprint("its maker"),
    _thumbprint("somebody else"),
)


def _windows_says(files: list[Path]) -> list[Any]:
    """What Windows says of each file's signature, for files these tests
    wrote: one that says who signed it carries a valid signature of
    theirs."""
    check = importlib.import_module("check_windows_setup")
    said = []
    for file in files:
        _content, signed, whom = file.read_bytes().rpartition(b"signed by ")
        said.append(
            check.Signature("Valid", _thumbprint(whom.decode()))
            if signed
            else check.Signature("NotSigned", "")
        )
    return said


class _Packed:
    """A build, the Setup and the package the packer makes of it, and what
    Setup installs from that package: laid out in folders as the check
    finds them. `signs` is whether the packer was told how to sign."""

    def __init__(self, check: ModuleType, folder: Path, *, signs: bool) -> None:
        self.build = _written(folder / "unpacked" / "autogpt-shim", _BUILD)
        added = {
            "Squirrel.exe": b"the updater",
            "AutoGPT Local PC_ExecutionStub.exe": b"the starter",
        }
        self.in_package = {**_BUILD, **added, "sq.version": b"<version>0.12.1</version>"}
        if signs:
            # Every program and library that carries no signature yet.
            for name in (*added, "autogpt-tray.exe", "autogpt-shim.exe", "_internal/python312.DLL"):
                self.in_package[name] += _SIGNED
        self.setup = folder / "AutoGPTLocalPC-win-x64-Setup.exe"
        self.setup.write_bytes(b"Setup" + (_SIGNED if signs else b""))
        self.package = folder / "AutoGPTLocalPC-0.12.1-win-x64-full.nupkg"
        self.root = folder / "AutoGPTLocalPC"
        self._scratch = folder / "scratch"
        self._checks = 0
        self.signing = ["--signParams"] if signs else []
        self._check = check
        self.pack()
        self.install()

    def pack(self) -> None:
        with zipfile.ZipFile(self.package, "w") as bundle:
            bundle.writestr("AutoGPTLocalPC.nuspec", "<version>0.12.1</version>")
            for name, content in self.in_package.items():
                bundle.writestr(f"lib/app/{name}", content)

    def install(self) -> None:
        """As Setup does: the updater and the starter beside the app's
        folder, and every other file of the package in it."""
        beside = {
            "Squirrel.exe": "Update.exe",
            "AutoGPT Local PC_ExecutionStub.exe": "AutoGPT Local PC.exe",
        }
        shutil.rmtree(self.root, ignore_errors=True)
        _written(
            self.root,
            {beside.get(name, f"current/{name}"): held for name, held in self.in_package.items()},
        )

    def checked(
        self,
        monkeypatch: pytest.MonkeyPatch,
        says: Callable[[list[Path]], list[Any]] = _windows_says,
        signer: str | None = None,
    ) -> list[str]:
        """Run the check's proof of the files, and return what failed.
        `signer` is the thumbprint the run was given to expect."""
        seen: list[tuple[bool, str]] = []
        monkeypatch.setattr(self._check, "expect", lambda ok, said: seen.append((ok, said)))
        # A folder of its own each time, as the check's is.
        self._checks += 1
        scratch = self._scratch / str(self._checks)
        self._check.check_files(
            self.build, self.package, self.root, self.setup, self.signing, scratch, says, signer
        )
        assert seen, "the proof looked at nothing"
        self.passed = [said for ok, said in seen if ok]
        return [said for ok, said in seen if not ok]


def test_with_nothing_signed_every_installed_file_is_the_builds_byte_for_byte(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As before signing could be set: nothing is taken on a signature's
    word. A program that is not the build's bytes fails the proof, in the
    package and in the install, though Windows calls its signature valid."""
    packed = _Packed(check, tmp_path, signs=False)

    assert packed.checked(monkeypatch) == []

    packed.in_package["autogpt-tray.exe"] += _SIGNED
    packed.pack()
    packed.install()

    in_the_package, in_the_install = packed.checked(monkeypatch)
    assert in_the_package.startswith("nothing was to be signed: every file of the build is in")
    assert _named(in_the_package) == ["autogpt-tray.exe is not the build's"]
    assert "every file of the build is in the install byte for byte" in in_the_install
    assert _named(in_the_install) == ["autogpt-tray.exe is not the build's"]


def test_a_package_whose_programs_the_packer_signed_passes_the_proof(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the signing settings there, `vpk pack` signs the app's programs
    and libraries, which are then not the bytes the build's `.zip` holds.
    The proof holds the install to the package byte for byte, and the
    package to the build but for those files, which carry a signature
    Windows calls valid."""
    packed = _Packed(check, tmp_path, signs=True)
    changed = sorted(name for name in _BUILD if packed.in_package[name] != _BUILD[name])
    assert changed == ["_internal/python312.DLL", "autogpt-shim.exe", "autogpt-tray.exe"]

    assert packed.checked(monkeypatch) == []


def test_a_signed_package_is_held_to_the_signer_the_run_was_given_to_expect(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thumbprint of the certificate that signs, which is no secret:
    Setup and every file the packer signed must be signed with it. And
    with none given, the files are held to whoever signed Setup."""
    packed = _Packed(check, tmp_path, signs=True)

    assert packed.checked(monkeypatch, signer=_PACKER) == []
    assert any(f"by {_PACKER}" in said for said in packed.passed)

    of_setup, of_the_files = packed.checked(monkeypatch, signer=_SOMEBODY)
    assert of_setup.startswith(
        f"AutoGPTLocalPC-win-x64-Setup.exe itself carries a signature Windows calls valid, "
        f"by {_SOMEBODY} ('Valid', by '{_PACKER}')"
    )
    assert _named(of_the_files) == [
        f"_internal/python312.DLL was to be signed, and is signed by {_PACKER}, not by {_SOMEBODY}",
        f"autogpt-shim.exe was to be signed, and is signed by {_PACKER}, not by {_SOMEBODY}",
        f"autogpt-tray.exe was to be signed, and is signed by {_PACKER}, not by {_SOMEBODY}",
        f"AutoGPT Local PC_ExecutionStub.exe, which Velopack adds, is signed by {_PACKER}, "
        f"not by {_SOMEBODY}",
        f"Squirrel.exe, which Velopack adds, is signed by {_PACKER}, not by {_SOMEBODY}",
    ]
    # The driver's program is its maker's, and nobody else's to sign: it is
    # held to the build's bytes, and to no signer.
    assert not any("cua-driver" in said for said in _named(of_the_files))


def test_a_setup_signed_by_another_than_its_files_fails_with_no_signer_given(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = _Packed(check, tmp_path, signs=True)
    packed.setup.write_bytes(b"Setup" + _OTHERS)

    (failed,) = packed.checked(monkeypatch)

    assert f"by {_SOMEBODY}, and no other but Velopack's own three" in failed
    assert len(_named(failed)) == 5
    assert all(f"is signed by {_PACKER}, not by {_SOMEBODY}" in said for said in _named(failed))


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("a1b2c3d4e5f60718293a4b5c6d7e8f9012345678", "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678"),
        (
            " A1 B2 C3 D4 E5 F6 07 18 29 3A 4B 5C 6D 7E 8F 90 12 34 56 78\n",
            "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678",
        ),
    ],
)
def test_the_signer_to_expect_is_a_thumbprint_as_windows_shows_one(
    check: ModuleType, given: str | None, expected: str | None
) -> None:
    assert check.signer_to_expect(given) == expected


@pytest.mark.parametrize(
    "given",
    ["CN=AutoGPT", "a1b2c3", "A1B2C3D4E5F60718293A4B5C6D7E8F901234567", "g" * 40, "ab" * 32],
)
def test_a_signer_to_expect_that_is_no_thumbprint_stops_the_check(
    check: ModuleType, given: str
) -> None:
    """Not passed over: it would be expected of no file, with nobody the
    wiser."""
    with pytest.raises(SystemExit) as stopped:
        check.signer_to_expect(given)

    assert "is not a certificate's thumbprint: 40 hex digits" in str(stopped.value)
    assert check.SIGNER == "AUTOGPT_SHIM_WINDOWS_SIGNER_THUMBPRINT" in str(stopped.value)
    assert given not in str(stopped.value)


THUMBPRINT = "A1B2C3D4E5F60718293A4B5C6D7E8F9012345678"


def test_a_thumbprint_to_expect_of_artifact_signing_stops_the_check_at_once(
    check: ModuleType, pack: ModuleType
) -> None:
    """That service signs with a certificate it makes anew about every
    day. A thumbprint that was right on the day it was set would pass
    that day's build and fail the release after it, downloads and all."""
    artifact_signing = pack.SIGNING["AUTOGPT_SHIM_WINDOWS_TRUSTED_SIGNING_FILE"]
    assert check.SHORT_LIVED_SIGNER == artifact_signing

    with pytest.raises(SystemExit) as stopped:
        check.signer_to_expect(THUMBPRINT, [artifact_signing])

    said = str(stopped.value)
    assert check.SIGNER in said and "Leave it unset" in said
    assert "Artifact Signing" in said and THUMBPRINT not in said


def test_a_thumbprint_to_expect_is_for_a_certificate_that_lasts(
    check: ModuleType, pack: ModuleType
) -> None:
    """With a signing command of one's own, and with a build that is not
    signed at all, where it is expected of no file. And none given is
    none, whatever signs."""
    for option in ("--signParams", "--signTemplate"):
        assert option in pack.SIGNING.values()
        assert check.signer_to_expect(THUMBPRINT, [option]) == THUMBPRINT
    assert check.signer_to_expect(THUMBPRINT, []) == THUMBPRINT
    assert check.signer_to_expect(None, [check.SHORT_LIVED_SIGNER]) is None
    assert check.signer_to_expect("  ", [check.SHORT_LIVED_SIGNER]) is None


def test_the_runbook_says_which_signing_the_thumbprint_is_for() -> None:
    runbook = (ROOT / "docs" / "RELEASE_RUNBOOK.md").read_text(encoding="utf-8")
    said = " ".join(runbook.split())

    assert (
        "**Leave it unset with Artifact Signing** (`LOCAL_EXECUTOR_WINDOWS_TRUSTED_SIGNING_FILE`)"
        in said
    )
    assert "set it when the signing settings are" not in said


def test_the_check_is_given_the_signer_to_expect_by_its_own_setting() -> None:
    """A setting of the check's, which is none of the signing settings: by
    the script's own lines, which run on Windows, and the workflow's."""
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")

    assert "    signer = signer_to_expect(os.environ.get(SIGNER), signing)\n" in script
    assert "setup, app, build, package, signing, scratch, version, target, at_login, signer\n" in (
        script
    )
    workflow = ROOT.parent / ".github" / "workflows" / "local-executor-standalone.yml"
    if workflow.is_file():
        text = workflow.read_text(encoding="utf-8")
        proves = text[text.index("Install, update and remove the app with Setup") :]
        proves = proves[: proves.index("\n\n")]
        assert (
            "          AUTOGPT_SHIM_WINDOWS_SIGNER_THUMBPRINT: "
            "${{ vars.LOCAL_EXECUTOR_WINDOWS_SIGNER_THUMBPRINT }}\n"
        ) in proves


def _a_program_left_unsigned(packed: _Packed) -> str:
    packed.in_package["autogpt-shim.exe"] = _BUILD["autogpt-shim.exe"]
    return "autogpt-shim.exe was to be signed, and carries no valid signature"


def _a_library_left_unsigned(packed: _Packed) -> str:
    packed.in_package["_internal/python312.DLL"] = _BUILD["_internal/python312.DLL"]
    return "_internal/python312.DLL was to be signed, and carries no valid signature"


def _a_program_changed_and_not_signed(packed: _Packed) -> str:
    packed.in_package["autogpt-tray.exe"] = b"another program"
    return "autogpt-tray.exe was to be signed, and carries no valid signature"


def _a_file_nothing_signs_changed(packed: _Packed) -> str:
    """Not a kind the packer signs: no signature accounts for the change,
    whatever the file says of itself."""
    packed.in_package["_internal/_ssl.pyd"] += _SIGNED
    return "_internal/_ssl.pyd is not the build's"


def _a_file_of_the_build_left_out(packed: _Packed) -> str:
    del packed.in_package["licenses/LICENSE.txt"]
    return "licenses/LICENSE.txt is missing"


def _a_file_the_build_has_not(packed: _Packed) -> str:
    packed.in_package["_internal/another.dll"] = b"a library" + _SIGNED
    return "_internal/another.dll was added"


def _velopacks_updater_left_unsigned(packed: _Packed) -> str:
    packed.in_package["Squirrel.exe"] = b"the updater"
    return "Squirrel.exe, which Velopack adds, carries no valid signature"


def _a_program_signed_by_somebody_else(packed: _Packed) -> str:
    """Another program in its place, with a signature Windows calls valid:
    valid is not enough."""
    packed.in_package["autogpt-tray.exe"] = b"another program" + _OTHERS
    return f"autogpt-tray.exe was to be signed, and is signed by {_SOMEBODY}, not by {_PACKER}"


def _velopacks_starter_signed_by_somebody_else(packed: _Packed) -> str:
    packed.in_package["AutoGPT Local PC_ExecutionStub.exe"] = b"another starter" + _OTHERS
    return (
        "AutoGPT Local PC_ExecutionStub.exe, which Velopack adds, is signed by "
        f"{_SOMEBODY}, not by {_PACKER}"
    )


_DRIVER = "_internal/cua_driver/bin/cua-driver.exe"


def _the_drivers_program_replaced_by_one_the_packer_signed(packed: _Packed) -> str:
    """It carried its maker's signature in the build, and the packer
    leaves such a file alone: it is the build's bytes or it is not the
    driver, whoever signed what is there."""
    packed.in_package[_DRIVER] = b"another driver" + _SIGNED
    return f"{_DRIVER} carried a valid signature in the build, and is not the build's"


def _the_drivers_program_replaced_by_another_its_maker_signed(packed: _Packed) -> str:
    packed.in_package[_DRIVER] = b"an older driver, signed by its maker"
    return f"{_DRIVER} carried a valid signature in the build, and is not the build's"


def _the_drivers_program_with_its_signature_gone(packed: _Packed) -> str:
    packed.in_package[_DRIVER] = b"the driver"
    return f"{_DRIVER} carried a valid signature in the build, and is not the build's"


@pytest.mark.parametrize(
    "change",
    [
        _a_program_left_unsigned,
        _a_library_left_unsigned,
        _a_program_changed_and_not_signed,
        _a_file_nothing_signs_changed,
        _a_file_of_the_build_left_out,
        _a_file_the_build_has_not,
        _velopacks_updater_left_unsigned,
        _a_program_signed_by_somebody_else,
        _velopacks_starter_signed_by_somebody_else,
        _the_drivers_program_replaced_by_one_the_packer_signed,
        _the_drivers_program_replaced_by_another_its_maker_signed,
        _the_drivers_program_with_its_signature_gone,
    ],
    ids=lambda change: change.__name__.strip("_"),
)
@pytest.mark.parametrize("given", [None, _PACKER], ids=["by Setup's signer", "by a given one"])
def test_a_signed_package_is_still_held_to_the_build(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change, given: str | None
) -> None:
    """Signing accounts for a program or a library that is not the build's
    bytes where the packer signed it, and for nothing else: each of those
    carries a valid signature by the expected signer, one that carried a
    valid signature in the build is still the build's, and so is every
    other file."""
    packed = _Packed(check, tmp_path, signs=True)
    says = change(packed)
    packed.pack()
    packed.install()

    (failed,) = packed.checked(monkeypatch, signer=given)

    assert failed.startswith("packed with --signParams: every file of the build is in the")
    assert _named(failed) == [says]


def test_how_many_files_are_in_each_group_is_held_and_not_only_said(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which files the packer was to sign and which it was to leave alone
    is read off the build, and the proof fails where that is not what is
    known of a build: its own programs unsigned, the driver's signed."""
    packed = _Packed(check, tmp_path, signs=True)

    assert packed.checked(monkeypatch) == []
    (groups,) = (said for said in packed.passed if "were the packer's to sign" in said)
    assert groups.startswith(
        "of the package's 6 programs and libraries, 5 were the packer's to sign, the app's "
        "two programs, the updater and the starter among them, and 1 carried a valid "
        "signature in the build and are left as they were, the driver's program among them"
    )

    # A build whose console program came signed already: the packer would
    # leave it alone, and it would go out under whatever signature that is.
    (packed.build / "autogpt-shim.exe").write_bytes(_BUILD["autogpt-shim.exe"] + _OTHERS)
    packed.in_package["autogpt-shim.exe"] = _BUILD["autogpt-shim.exe"] + _OTHERS
    packed.pack()
    packed.install()

    (failed,) = packed.checked(monkeypatch)
    assert failed.startswith(
        "of the package's 6 programs and libraries, 4 were the packer's to sign"
    )
    assert failed.endswith("(['autogpt-shim.exe'], True)")

    # And one whose driver carries no valid signature: Windows would not
    # tell it from any other program.
    packed = _Packed(check, tmp_path / "another", signs=True)
    (packed.build / _DRIVER).write_bytes(b"the driver")
    packed.in_package[_DRIVER] = b"the driver" + _SIGNED
    packed.pack()
    packed.install()

    failed = packed.checked(monkeypatch)
    assert failed[-1].startswith(
        "of the package's 6 programs and libraries, 6 were the packer's to sign"
    )
    assert failed[-1].endswith("([], False)")


def test_a_setup_that_carries_no_valid_signature_fails_a_signed_build(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = _Packed(check, tmp_path, signs=True)
    packed.setup.write_bytes(b"Setup")

    of_setup, of_the_files = packed.checked(monkeypatch)

    assert of_setup.startswith(
        "AutoGPTLocalPC-win-x64-Setup.exe itself carries a signature Windows calls valid, by "
        "a signer Windows names ('NotSigned', by '')"
    )
    # With no signer to go by, no file is taken to be signed as it should be.
    assert len(_named(of_the_files)) == 5
    assert all("not by a signer that is known" in said for said in _named(of_the_files))

    of_setup, *_others = packed.checked(monkeypatch, signer=_PACKER)
    assert f"by {_PACKER} ('NotSigned', by '')" in of_setup and _others == []


@pytest.mark.parametrize("signs", [False, True], ids=["nothing signed", "signed"])
def test_what_setup_installs_is_held_to_the_package_either_way(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signs: bool
) -> None:
    """Byte for byte, always: a file of the install that is not the
    package's, one the package has and the install lacks, and one the
    package doesn't have. The updater and the starter, which Setup puts
    beside the app's folder, among them."""
    packed = _Packed(check, tmp_path, signs=signs)
    (packed.root / "current" / "autogpt-tray.exe").write_bytes(b"another program" + _SIGNED)
    (packed.root / "current" / "licenses" / "LICENSE.txt").unlink()
    (packed.root / "current" / "_internal" / "extra.pyd").write_bytes(b"a module")
    (packed.root / "Update.exe").write_bytes(b"another updater" + _SIGNED)
    (packed.root / "AutoGPT Local PC.exe").unlink()

    failed = packed.checked(monkeypatch)

    assert failed[0].startswith("every file Setup installed is the package's byte for byte")
    assert _named(failed[0]) == [
        "AutoGPT Local PC.exe is missing",
        "current/licenses/LICENSE.txt is missing",
        "Update.exe is not the package's",
        "current/autogpt-tray.exe is not the package's",
        "current/_internal/extra.pyd was added",
    ]
    # With nothing signed the install is also held to the build itself.
    assert len(failed) == (1 if signs else 2)


@pytest.mark.parametrize("signs", [False, True], ids=["nothing signed", "signed"])
@pytest.mark.parametrize(
    "says",
    [
        lambda files: [("Valid", _MAKER)] * len(files),
        lambda files: [("NotSigned", "")] * len(files),
        lambda files: [("", "")] * len(files),
        lambda files: [],
    ],
    ids=["all valid", "none signed", "no answer", "nothing said"],
)
def test_the_proof_asks_windows_about_a_signed_program_and_an_unsigned_one_first(
    check: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    signs: bool,
    says: Callable[[list[Path]], list[tuple[str, str]]],
) -> None:
    """Whatever was signed, at every build: an answer that calls the
    build's unsigned program valid, or its signed one not, is one a signed
    package's files could not be held to."""
    packed = _Packed(check, tmp_path, signs=signs)
    asked: list[list[str]] = []

    def answers(files: list[Path]) -> list[Any]:
        asked.append([file.relative_to(tmp_path).as_posix() for file in files])
        return [check.Signature(*one) for one in says(files)]

    failed = packed.checked(monkeypatch, answers)

    assert asked[0] == [
        "unpacked/autogpt-shim/_internal/cua_driver/bin/cua-driver.exe",
        "unpacked/autogpt-shim/autogpt-tray.exe",
    ]
    assert any(
        said.startswith("Windows tells a program that carries a valid signature from one")
        for said in failed
    ), failed
    # With nothing signed that is all Windows is asked.
    assert signs or len(asked) == 1


@pytest.mark.parametrize("signs", [False, True], ids=["nothing signed", "signed"])
def test_the_proof_has_windows_name_who_signed_at_every_build(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signs: bool
) -> None:
    """Who signed is what a signed package's files are held to, and no
    package has been signed yet: so the reading of it is run at every
    build, on the driver's program, which names its maker, and on the
    tray program, which names nobody."""
    packed = _Packed(check, tmp_path, signs=signs)

    def nobody_named(files: list[Path]) -> list[Any]:
        return [check.Signature(said.status, "") for said in _windows_says(files)]

    failed = packed.checked(monkeypatch, nobody_named)

    assert failed[0].startswith(
        "and names who signed the first, by a certificate's thumbprint, and nobody for the "
        "second (['', ''])"
    )
    assert packed.checked(monkeypatch) == []
    assert any(f"(['{_MAKER}', ''])" in said for said in packed.passed)


def test_an_install_is_laid_out_as_setup_lays_it_out(check: ModuleType) -> None:
    package = {
        "autogpt-tray.exe": "a",
        "_internal/python312.dll": "b",
        "sq.version": "c",
        "Squirrel.exe": "d",
        "AutoGPT Local PC_ExecutionStub.exe": "e",
    }
    installed = {
        "current/autogpt-tray.exe": "a",
        "current/_internal/python312.dll": "b",
        "current/sq.version": "c",
        "Update.exe": "d",
        "AutoGPT Local PC.exe": "e",
    }

    assert check.as_installed(package) == installed
    assert check.unlike_the_package(package, installed) == []
    # The names are the packer's, made from the title Setup was packed with.
    assert check.STARTER_IN_PACKAGE == "AutoGPT Local PC_ExecutionStub.exe"
    assert check.STARTER == f"{model.LISTED_AS}.exe" == "AutoGPT Local PC.exe"


@pytest.mark.parametrize(
    ("path", "signed"),
    [
        ("autogpt-tray.exe", True),
        ("_internal/python312.dll", True),
        ("_internal/VCRUNTIME140.DLL", True),
        ("_internal/addon.Node", True),
        ("_internal/_ssl.pyd", False),
        ("_internal/base_library.zip", False),
        ("_internal/exe", False),
        ("sq.version", False),
    ],
)
def test_the_packer_signs_programs_and_libraries_by_their_endings(
    check: ModuleType, path: str, signed: bool
) -> None:
    """Velopack 1.2.161 takes a file for one to sign by these three
    endings, in any case. A change of version is where to read them again
    (PathUtil.FileIsLikelyPEImage)."""
    assert check.set_to_sign(path) is signed
    assert check.SIGNED_KINDS == (".exe", ".dll", ".node")
    assert _pinned_velopack() == "1.2.161"


def test_windows_is_asked_about_each_file_by_its_number(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One command for many files, and each answer read by the file's
    number in it: a file Windows gives no line for has no answer, and is
    never given the next file's."""
    files = [tmp_path / f"program-{number}.exe" for number in range(check.SIGNATURES_AT_ONCE + 2)]
    files[1] = tmp_path / "it's.exe"
    ran: list[list[str]] = []

    class Answered:
        def __init__(self, stdout: str) -> None:
            self.stdout = stdout

    def answer(command: list[str], *, env: dict[str, str], cwd: Path, no_window: bool = False):
        assert no_window, "a console window of the check's would be taken for the app's"
        ran.append(command)
        asked = command[-1].count("Get-AuthenticodeSignature")
        # Out of order, with one file given no line, and a line for no file.
        lines = [
            f"{number}|Valid|{_PACKER.lower()}" if number % 2 else f"{number}|NotSigned|"
            for number in range(asked)
        ]
        if asked > 6:
            lines[5] = "5|Valid|CN=no thumbprint"
            lines[6] = "6|UnknownError"
        return Answered(
            "\r\n".join(reversed([*lines[:3], *lines[4:], f"{asked}|Valid|{_PACKER}", "junk"]))
        )

    monkeypatch.setattr(check, "run", answer)

    said = check.signatures_of(files)

    assert [command[:4] for command in ran] == [
        ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
    ] * 2
    first = ran[0][-1]
    who = "$($s.SignerCertificate.Thumbprint)"
    assert first.startswith(
        f"$s = Get-AuthenticodeSignature -LiteralPath '{files[0]}'; \"0|$($s.Status)|{who}\"; "
        f"$s = Get-AuthenticodeSignature -LiteralPath '{tmp_path / 'it'}''s.exe'; "
        f'"1|$($s.Status)|{who}"; '
    )
    assert first.count("Get-AuthenticodeSignature") == check.SIGNATURES_AT_ONCE
    assert ran[1][-1].count("Get-AuthenticodeSignature") == 2
    assert f"-LiteralPath '{files[-1]}'; \"1|$($s.Status)|{who}\"" in ran[1][-1]
    assert len(said) == len(files)
    # Each with who signed it, in capitals; nobody where none is named, or
    # where what is named is no thumbprint.
    assert said[:7] == [
        ("NotSigned", ""),
        ("Valid", _PACKER),
        ("NotSigned", ""),
        ("", ""),
        ("NotSigned", ""),
        ("Valid", ""),
        ("", ""),
    ]
    assert said[check.SIGNATURES_AT_ONCE :] == [("NotSigned", ""), ("Valid", _PACKER)]
    assert check.signatures_of([]) == []
    # One command stays well inside the 32,767 characters Windows takes,
    # with every path as long as Windows lets a path be without its
    # long-path setting.
    longest = [Path("C:/" + "a" * 257)] * check.SIGNATURES_AT_ONCE
    assert len(check.signatures_command(longest)) < 16_000
    # Windows PowerShell takes the curved quotes for quotes as well: each
    # is doubled, as the plain one is.
    curved = check.signatures_command([Path("C:/Users/O\u2019Neil/a\u2018b\u201ac\u201bd.exe")])
    assert (
        "O\u2019\u2019Neil" in curved and "a\u2018\u2018b\u201a\u201ac\u201b\u201bd.exe'" in curved
    )


def test_the_check_takes_how_setup_was_packed_from_the_run_that_packed_it(
    check: ModuleType,
    pack: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The note is where the run that made Setup worked, which is where the
    check looks for vpk too. With no note the files are held to the build
    byte for byte, as files that were not signed, and the check says so."""
    assert check.signing_of(tmp_path) == []
    assert "has no note of how Setup was packed" in capsys.readouterr().out

    pack.note_signing(tmp_path, ["--azureTrustedSignFile", "metadata.json"])

    assert check.signing_of(tmp_path) == ["--azureTrustedSignFile"]
    assert capsys.readouterr().out == ""

    # The two scripts work in one folder unless told otherwise, and the
    # build's workflow tells neither.
    scripts = [
        (ROOT / "scripts" / name).read_text(encoding="utf-8")
        for name in ("pack_windows_setup.py", "check_windows_setup.py")
    ]
    for script in scripts:
        assert script.count('default=ROOT / "build" / "windows-setup",') == 1
    workflow = ROOT.parent / ".github" / "workflows" / "local-executor-standalone.yml"
    if workflow.is_file():
        assert "--work" not in workflow.read_text(encoding="utf-8")
    # And the check hands what it read to the proof of the files.
    assert "    signing = signing_of(args.work.resolve())\n" in scripts[1]
    assert (
        "    check_files(build, package, root, setup, signing, scratch, signer=signer)\n"
        in scripts[1]
    )
    assert (
        "if check_install(\n            setup, app, build, package, signing, scratch, "
        in scripts[1]
    )


def test_the_later_versions_the_check_makes_are_never_signed(
    check: ModuleType, pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They go nowhere, and each is held, once an update has put it in
    place, to the folder it was packed from byte for byte. So they are
    packed unsigned, with the signing settings there or not."""
    made = _Made([pack.SETUP, pack.package_name("0.12.2-check.1"), pack.FEED])
    monkeypatch.setattr(pack, "run", made)
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    monkeypatch.setenv("AUTOGPT_SHIM_WINDOWS_SIGN_PARAMS", "/a /fd SHA256")
    build = _written(tmp_path / "unpacked" / "autogpt-shim", _BUILD)

    check.Releases(build, "0.12.1", Path("vpk.exe"), tmp_path).make(1)

    (command,) = made.ran
    assert command[command.index("--packVersion") + 1] == "0.12.2-check.1"
    assert not {"--signParams", "--signTemplate", "--azureTrustedSignFile"} & set(command)


def test_the_check_reads_the_version_velopack_keeps_in_an_install(
    check: ModuleType, tmp_path: Path
) -> None:
    assert check.installed_version(tmp_path) is None
    (tmp_path / "current").mkdir()
    (tmp_path / "current" / "sq.version").write_text(
        "<package><metadata><id>AutoGPTLocalPC</id><version>0.0.1-check.3</version>"
        "</metadata></package>",
        encoding="utf-8",
    )

    assert check.installed_version(tmp_path) == "0.0.1-check.3"


def test_the_check_presses_the_buttons_the_dialog_has(check: ModuleType) -> None:
    from autogpt_local_executor.tray import model, windows

    asked = model.welcome(signed_in=False, starts_at_login=True)

    assert dict(zip(asked.buttons, windows.button_ids(asked))) == {
        "Sign in": check.SIGN_IN_BUTTON,
        "Not now": check.NOT_NOW_BUTTON,
    }
    assert check.UPDATE_ENTRY == model.UPDATE_READY


# ── The check's stand-ins are held to what they stand in for ─────────────────


def test_the_check_goes_by_the_apps_own_times_and_file_names(
    check: ModuleType, tmp_path: Path
) -> None:
    from autogpt_local_executor import local_state, supervise
    from autogpt_local_executor.tray import hooks, model, updates

    assert check.QUIET_SECONDS == model.HELD_SECONDS
    assert check.ASK_AGAIN_SECONDS == updates.ASK_AGAIN_SECONDS
    assert check.SIGN_INS == hooks.SIGN_INS
    assert check.STOPPED_IDLE == local_state.IDLE
    assert check.IDLE_STOP == supervise.IDLE_STOP
    # The files a daemon is asked through are the ones the app writes.
    local_state.ask_to_stop(tmp_path, 7)
    local_state.ask_to_stop_if_idle(tmp_path, 7, "a-run", 300)
    assert (tmp_path / check.STOP).is_file() and (tmp_path / check.STOP_IF_IDLE).is_file()
    # A run's name is a new one each time, as a daemon's is.
    assert check.a_run() != check.a_run() and len(check.a_run()) == 16


@pytest.mark.parametrize(
    ("given", "answer"),
    [
        ({"busy": True, "ended_ago": None}, "no"),
        ({"busy": True, "ended_ago": 9000}, "no"),
        ({"busy": False, "ended_ago": 0}, "no"),
        ({"busy": False, "ended_ago": 240}, "no"),
        ({"busy": False, "ended_ago": 299.9}, "no"),
        ({"busy": False, "ended_ago": 300}, "stops"),
        ({"busy": False, "ended_ago": 301}, "stops"),
        ({"busy": False, "ended_ago": None}, "stops"),
        ({}, "stops"),
    ],
)
def test_the_stand_in_daemon_answers_the_app_as_a_daemon_does(
    check: ModuleType, tmp_path: Path, given: dict[str, object], answer: str
) -> None:
    """Asked by the app's own code, and read by it: a request under way,
    or one that ended within the time asked for, is a no, in the file the
    app reads a no from, by the ask's own name."""
    from autogpt_local_executor import local_state

    ask = local_state.ask_to_stop_if_idle(tmp_path, 4321, "its-run", 300)

    assert check.answer_as_a_daemon(tmp_path, 4321, "its-run", given) == (answer, 300.0, ask.id)

    assert local_state.declined(tmp_path, ask) is (answer == "no")
    assert not (tmp_path / "stop-if-idle").exists(), "taken, as a daemon takes it"
    assert check.answer_as_a_daemon(tmp_path, 4321, "its-run", given) is None


def test_the_stand_in_daemon_takes_only_what_is_asked_of_it_and_in_time(
    check: ModuleType, tmp_path: Path
) -> None:
    from autogpt_local_executor import local_state

    assert check.answer_as_a_daemon(tmp_path, 4321, "its-run", {}) is None, "nothing asked"
    local_state.ask_to_stop_if_idle(tmp_path, 4322, "its-run", 300)
    local_state.ask_to_stop(tmp_path, 4322)
    assert check.answer_as_a_daemon(tmp_path, 4321, "its-run", {}) is None, "another process"
    assert (tmp_path / "stop-if-idle").exists() and (tmp_path / "stop").exists()
    # An earlier run of a process that had the same number.
    assert check.answer_as_a_daemon(tmp_path, 4322, "a-later-run", {"busy": True}) == (
        "stop",
        None,
        None,
    )
    assert not (tmp_path / "stop").exists()
    assert check.answer_as_a_daemon(tmp_path, 4322, "a-later-run", {}) is None, "another run"
    assert (tmp_path / "stop-if-idle").exists()

    late = local_state.ask_to_stop_if_idle(tmp_path, 4321, "its-run", 300)
    assert (
        check.answer_as_a_daemon(tmp_path, 4321, "its-run", {}, clock=lambda: late.by + 1) is None
    )
    assert not local_state.declined(tmp_path, late)


class _StandInRuns:
    """The stand-in daemon, run as the stand-in program runs it, as a
    process the app's own keeper of a daemon can start and wait for."""

    def __init__(self, check: ModuleType, tmp_path: Path) -> None:
        import os
        import threading

        self.pid = os.getpid()
        self.control, self.folder = tmp_path / "control", tmp_path / "state"
        self.control.mkdir(parents=True)
        self.folder.mkdir()
        (self.control / "folder.txt").write_text(str(self.folder), encoding="utf-8")
        self.give({"busy": True})
        # The lock a daemon holds, which on Windows the stand-in takes too.
        (self.folder / "lock").write_bytes(b"")
        self.ended: list[int] = []
        self._thread = threading.Thread(
            target=lambda: self.ended.append(check.stand_in_daemon(self.control, self.pid)),
            daemon=True,
        )

    def __call__(self, _command: list[str], **_options: object) -> _StandInRuns:
        self._thread.start()
        return self

    def give(self, given: dict[str, object]) -> None:
        # In one step, as the check's own stand-in is given it: read between
        # an emptied file and its text, it said nothing, which the daemon
        # takes for nothing under way.
        new = self.control / "given.json.new"
        new.write_text(json.dumps(given), encoding="utf-8")
        os.replace(new, self.control / "given.json")

    def poll(self) -> int | None:
        return self.ended[0] if self.ended else None

    def wait(self, timeout: float | None = None) -> int:
        self._thread.join(timeout)
        assert self.ended, "the stand-in daemon is still running"
        return self.ended[0]

    def terminate(self) -> None:
        self.give({"exit": True})

    def asked(self) -> list[dict[str, object]]:
        try:
            lines = (self.control / "asked.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(line) for line in lines]


def _wait_until(holds: Callable[[], object], what: str) -> None:
    import time

    give_up = time.monotonic() + 30
    while not holds():
        assert time.monotonic() < give_up, f"never happened: {what}"
        time.sleep(0.02)


def test_the_stand_in_daemon_says_of_itself_what_the_app_reads_of_a_daemon(
    check: ModuleType, tmp_path: Path
) -> None:
    """Run as the stand-in program runs it, and asked as the app asks."""
    import os

    from autogpt_local_executor import local_state

    daemon = _StandInRuns(check, tmp_path)
    folder = daemon.folder
    # Asked of a daemon before this one, and never taken back.
    left = local_state.ask_to_stop_if_idle(folder, os.getpid(), "an-earlier-run", 0)
    daemon([])

    _wait_until(lambda: (daemon.control / "up.txt").is_file(), "the stand-in came up")
    read: list[local_state.State] = []

    def wrote() -> bool:
        # Read once: on Windows a read can meet the file being replaced.
        said = local_state.read(folder)
        if said is not None:
            read.append(said)
        return said is not None

    _wait_until(wrote, "it wrote its state")
    said = read[-1]
    assert said.live and said.connected and said.signed_in is True
    assert said.pid == os.getpid() and not said.busy and said.last_work_at is None
    assert said.run and said.run != "an-earlier-run"
    assert not (folder / "stop-if-idle").exists(), "a daemon that starts takes it away"
    assert local_state.stopped_for(folder, os.getpid()) is None

    first = local_state.ask_to_stop_if_idle(folder, os.getpid(), said.run, 300)
    _wait_until(lambda: local_state.declined(folder, first), "it said no")
    assert daemon.poll() is None and not local_state.declined(folder, left)

    daemon.give({"busy": False, "ended_ago": 301})
    second = local_state.ask_to_stop_if_idle(folder, os.getpid(), said.run, 300)

    assert daemon.wait(30) == check.IDLE_STOP
    # Its yes, as the app takes one: by what it ended with, and in its last
    # word, by the ask's name.
    last = local_state.read(folder)
    assert last is not None and (last.phase, last.why, last.live) == ("stopped", "idle", False)
    assert last.answered == second.id and last.run == said.run
    assert local_state.stopped_for(folder, os.getpid()) == second.id
    assert daemon.asked() == [
        {"answer": "no", "quiet": 300.0},
        {"answer": "stops", "quiet": 300.0},
    ]


def test_a_stand_in_daemon_leaves_a_program_running_only_where_it_is_told_to(
    check: ModuleType, tmp_path: Path
) -> None:
    """The Windows proof holds an update to this: what the app's daemon
    started and left is still running once the app has ended."""
    import os
    import signal
    import sys

    from autogpt_local_executor import local_state

    quiet = _StandInRuns(check, tmp_path / "quiet")
    quiet([])
    _wait_until(lambda: (quiet.control / "up.txt").is_file(), "it is up")
    quiet.terminate()
    assert quiet.wait(30) == 0
    assert not (quiet.control / check.LEFT_RUNNING).exists()

    told = _StandInRuns(check, tmp_path / "told")
    (told.control / check.LEAVES_ONE_RUNNING).write_bytes(b"")
    told([])
    _wait_until(lambda: (told.control / "up.txt").is_file(), "it is up")
    left = int((told.control / check.LEFT_RUNNING).read_text(encoding="ascii"))
    try:
        told.terminate()
        assert told.wait(30) == 0
        assert local_state.process_runs(left), "the program ended with the stand-in"
        assert check.is_this_python(sys.executable)
        assert not check.is_this_python("") and not check.is_this_python(sys.executable + "w")
    finally:
        os.kill(left, signal.SIGTERM)
        if sys.platform != "win32":
            os.waitpid(left, 0)


def test_a_stand_in_daemon_that_is_told_to_stop_has_not_said_yes(
    check: ModuleType, tmp_path: Path
) -> None:
    import os

    from autogpt_local_executor import local_state

    daemon = _StandInRuns(check, tmp_path)
    daemon([])
    _wait_until(lambda: local_state.read(daemon.folder) is not None, "it wrote its state")

    local_state.ask_to_stop(daemon.folder, os.getpid())

    assert daemon.wait(30) == 0
    last = local_state.read(daemon.folder)
    assert last is not None and (last.phase, last.why, last.answered) == (
        "stopped",
        "stopped",
        None,
    )
    assert local_state.stopped_for(daemon.folder, os.getpid()) is None


def test_the_apps_own_keeper_takes_the_stand_in_daemons_no_and_its_yes(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole of it, with the code the installed app runs: the app's
    keeper starts the stand-in as its daemon, asks it to stop if nothing
    is using the computer, and goes by what it answers. So what the proof
    on Windows shows of the app is not something its stand-in made easy."""
    from autogpt_local_executor import local_state, supervise
    from autogpt_local_executor.tray import app

    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    daemon = _StandInRuns(check, tmp_path)
    keeper = app.Keeper(lambda: ["the-stand-in"], daemon.folder, tmp_path / "logs", popen=daemon)
    keeper.start()
    told: list[bool] = []

    def asked(times: int) -> bool:
        """Ask until the daemon has taken that many asks: one it was not
        asked (its state was being replaced as it was read) is no answer."""
        _wait_until(
            lambda: told.append(keeper.stop_if_idle(300.0)) or len(daemon.asked()) >= times,
            f"the daemon was asked {times} time(s)",
        )
        return told[-1]

    try:
        _wait_until(lambda: local_state.read(daemon.folder) is not None, "it wrote its state")

        assert asked(1) is False, "a request is under way"
        assert daemon.poll() is None and keeper.keeping
        assert not (daemon.folder / "stop-if-idle").exists()

        daemon.give({"busy": False, "ended_ago": 299})
        assert asked(2) is False, "one ended a second short of the time"
        assert daemon.poll() is None and keeper.keeping

        daemon.give({"busy": False, "ended_ago": 300})
        assert asked(3) is True
        # Its yes, as the real daemon gives it: by what it ends with too.
        assert daemon.poll() == supervise.IDLE_STOP == check.IDLE_STOP
        assert not keeper.keeping
        assert [asked["answer"] for asked in daemon.asked()] == ["no", "no", "stops"]
        assert not (daemon.folder / "stop-if-idle").exists()
    finally:
        daemon.give({"exit": True})
        keeper.stop(for_good=True)


def test_the_address_that_gives_no_answer_holds_a_request_until_it_is_let_go(
    check: ModuleType,
) -> None:
    """What stands in for a look that is under way: a request to it is
    neither answered nor refused for as long as the check holds it, and
    fails once the check lets go."""
    import threading
    import urllib.error
    import urllib.request

    no_answer = check.NoAnswer()
    came_to: list[object] = []

    def ask() -> None:
        try:
            with urllib.request.urlopen(no_answer.address + "releases.win-x64.json", timeout=60):  # noqa: S310
                came_to.append("answered")
        except (urllib.error.URLError, OSError) as exc:
            came_to.append(exc)

    assert no_answer.address.startswith("https://127.0.0.1:") and no_answer.asked() == 0
    # An address the app's own setting takes for one.
    from autogpt_local_executor.config import ShimConfig

    assert ShimConfig(update_source=no_answer.address).update_source == no_answer.address
    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    try:
        _wait_until(lambda: no_answer.asked() == 1, "the request reached it")
        asking.join(1.5)
        assert asking.is_alive() and came_to == [], "held, with no answer"
    finally:
        no_answer.let_go()
    asking.join(30)

    assert not asking.is_alive()
    assert len(came_to) == 1 and isinstance(came_to[0], OSError)
    # And a second time there is nothing left to let go of.
    no_answer.let_go()


def test_the_proof_runs_its_steps_in_the_order_each_needs() -> None:
    """By the script's own lines, which run on Windows: the versions each
    step updates to are made first, the step that holds a version behind
    a look and the one that holds it under the first start's dialog come
    after the last version before them is in place, and the removal is
    last."""
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    main = script[script.index("def main() -> None:") :]

    made = main.index("        for number in range(1, 8):\n            releases.make(number)\n")
    steps = [
        "check_update_while_idle(app, releases, wanted_at_login)",
        "check_two_releases_behind(app, releases)",
        "check_update_the_daemon_decides(app, releases, scratch)",
        "check_update_at_the_next_start(app, releases)",
        "check_update_not_behind_a_look(app, releases)",
        "check_update_not_under_a_dialog(app, releases)",
        "check_a_removals_name_alone(app)",
        "check_removal(app, keychain, scratch)",
    ]
    places = [main.index(f"            {step}\n") for step in steps]
    assert made < places[0] and places == sorted(places)
    # Each of the two takes the version after the one the step before left.
    behind_a_look = script[script.index("def check_update_not_behind_a_look(") :]
    behind_a_look = behind_a_look[: behind_a_look.index("\ndef ")]
    assert "releases.version(5)" in behind_a_look and "releases.feeds[6]" in behind_a_look
    under_a_dialog = script[script.index("def check_update_not_under_a_dialog(") :]
    under_a_dialog = under_a_dialog[: under_a_dialog.index("\ndef ")]
    assert "releases.version(6)" in under_a_dialog and "releases.feeds[7]" in under_a_dialog
    # Its first start is made one as an install makes it, by the app's own
    # start for that moment, with the app's log held by another program.
    assert '"--veloapp-install"' in under_a_dialog
    assert 'app.own / "tray" / "first-start"' in under_a_dialog
    assert "    with held_alone(app.logs / " in under_a_dialog


def test_the_stand_in_program_is_told_where_everything_is(check: ModuleType) -> None:
    source = check.stand_in_source(
        r"C:\Python\python.exe", r'C:\a "quoted" folder\check.py', r"C:\Temp\stand-in"
    )

    assert r'start.FileName = @"C:\Python\python.exe";' in source
    # A quote inside a C# string written with @ is written twice.
    assert r'""C:\a ""quoted"" folder\check.py"" --stand-in-daemon ""C:\Temp\stand-in""' in source
    assert "-E -s" in source, "this machine's Python settings are not the daemon's"
    assert "{" + "python}" not in source and "{" + "control}" not in source
    assert "CreateNoWindow = true" in source and "WaitForExit" in source


def test_the_checks_keychain_is_one_keyring_loads_and_the_removal_empties(
    check: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file that stands in for the keychain, the record the check puts
    in it and the address that stands in for AutoGPT, with the app's own
    removal: the two tokens are sent to that address, and the entry is
    deleted."""
    import configparser

    import keyring.errors

    from autogpt_local_executor import auth

    env = {"LOCALAPPDATA": str(tmp_path / "Local"), "PYTHON_KEYRING_BACKEND": "x", "PATH": "p"}
    keychain = check.Keychain(tmp_path, env)
    assert keychain.env == {"LOCALAPPDATA": env["LOCALAPPDATA"], "PATH": "p"}
    config = configparser.RawConfigParser()
    config.read(tmp_path / "Local" / "Python Keyring" / "keyringrc.cfg", encoding="utf-8")
    assert config.get("backend", "default-keyring") == "check_keyring.FileKeyring"
    assert Path(config.get("backend", "keyring-path")) == keychain.folder

    # Loaded as keyring loads it: by its name, from the folder the config names.
    monkeypatch.syspath_prepend(str(keychain.folder))
    monkeypatch.delitem(sys.modules, "check_keyring", raising=False)
    backend = importlib.import_module("check_keyring").FileKeyring()
    backend.set_password("a-service", "kept", "one")
    assert backend.get_password("a-service", "kept") == "one"
    assert backend.get_password("a-service", "never") is None
    with pytest.raises(keyring.errors.PasswordDeleteError):
        backend.delete_password("a-service", "never")

    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    monkeypatch.setattr(auth.keyring, "get_password", backend.get_password)
    monkeypatch.setattr(auth.keyring, "delete_password", backend.delete_password)
    autogpt = check.AutoGPT()
    try:
        kept = auth.KeptSignIn(
            service="autogpt-local-executor",
            entry="oauth_v1_of-the-check",
            revoke_url=f"{autogpt.address}/api/oauth/revoke",
            client_id="autogpt-local-executor",
        )
        keychain.keep(
            kept.service,
            kept.entry,
            check.a_sign_in(kept.revoke_url, kept.client_id, "an-access", "a-refresh"),
        )

        assert auth.end_kept_sign_in(kept, seconds=20) == auth.Ended("revoked", in_turn=True)
    finally:
        autogpt.stop()

    # The two are sent at the same time, and arrive in either order.
    asked = sorted((path, body["token"], body["token_type_hint"]) for path, body in autogpt.asked)
    assert asked == [
        ("/api/oauth/revoke", "a-refresh", "refresh_token"),
        ("/api/oauth/revoke", "an-access", "access_token"),
    ]
    assert [kept.service, kept.entry] in keychain.deleted()
    assert keychain.kept() == {"a-service": {"kept": "one"}, kept.service: {}}


@pytest.mark.parametrize(
    ("listed_now", "shortcut_now", "shortcut_before", "left"),
    [
        (False, False, False, []),
        (True, False, False, ["the entry in the list of installed apps"]),
        (False, True, False, ["the Start menu's entry"]),
        (True, True, False, ["the entry in the list of installed apps", "the Start menu's entry"]),
        # An entry of that name that was there before the check is not the check's.
        (False, True, True, []),
        (True, True, True, ["the entry in the list of installed apps"]),
    ],
)
def test_the_check_takes_away_what_setup_left_and_nothing_that_was_there_before(
    check: ModuleType, listed_now: bool, shortcut_now: bool, shortcut_before: bool, left: list[str]
) -> None:
    assert (
        check.left_by_setup(
            listed_now=listed_now, shortcut_now=shortcut_now, shortcut_before=shortcut_before
        )
        == left
    )


@pytest.mark.parametrize(
    ("before", "now", "done"),
    [
        # None before, none now: nothing to do.
        (None, None, None),
        # Setup's own, which the uninstaller took away.
        (None, None, None),
        # Setup's own, which a Setup that stopped part way left.
        (None, b"setup's", "took away the Start menu's entry, which the uninstaller left"),
        # Somebody else's of the same name, as it was.
        (b"\x4c\x00another program's\r\n\x00", b"\x4c\x00another program's\r\n\x00", None),
        # Which Setup wrote its own over, and an uninstaller that failed left.
        (
            b"\x4c\x00another program's\r\n\x00",
            b"setup's",
            "put back the Start menu's entry that was there before the check, which Setup "
            "wrote over",
        ),
        # Which Setup wrote over, and the uninstaller then removed.
        (
            b"\x4c\x00another program's\r\n\x00",
            None,
            "put back the Start menu's entry that was there before the check, which Setup "
            "and the uninstaller took away",
        ),
    ],
)
def test_a_start_menu_entry_that_was_there_before_the_check_is_put_back_byte_for_byte(
    check: ModuleType, tmp_path: Path, before: bytes | None, now: bytes | None, done: str | None
) -> None:
    """The check took an entry of the app's name that was there before it
    for one to leave alone, and remembered only that there was one. Setup
    writes its own over such an entry and the uninstaller removes that:
    the account was left without the entry it had, or with Setup's in its
    place. It is kept whole before anything is installed, and put back."""
    entry = tmp_path / "Programs" / "AutoGPT Local PC.lnk"
    entry.parent.mkdir()
    if before is not None:
        entry.write_bytes(before)
    assert check.read_shortcut(entry) == before
    # What Setup and the uninstaller did to it since.
    if now is None:
        entry.unlink(missing_ok=True)
    else:
        entry.write_bytes(now)

    assert check.put_shortcut_back(entry, before) == done

    assert check.read_shortcut(entry) == before
    assert sorted(path.name for path in entry.parent.iterdir()) == (
        [] if before is None else [entry.name]
    ), "nothing of the check's is left beside it"
    # And a second time there is nothing left to do.
    assert check.put_shortcut_back(entry, before) is None


def test_the_check_keeps_the_start_menus_entry_before_setup_and_puts_it_back_after() -> None:
    """By the script's own lines, which run on Windows: what is there is
    read before Setup is opened, and put back once the uninstaller has
    run, whatever happened in between."""
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")

    before = script.index("    shortcut_before = read_shortcut(start_menu_entry())\n")
    # One that is there and can't be read stops the check before Setup.
    assert script.index("so it could not be put back after the check. Nothing was installed.") < (
        script.index("scratch = Path(tempfile.mkdtemp(")
    )
    install = script.index(
        "if check_install(\n            setup, app, build, package, signing, scratch, "
    )
    whatever_happened = script.index("    finally:\n        if watch is not None:")
    uninstalled = script.index('uninstall = [str(updater), "--uninstall", "--silent"]')
    after = script.index("done = put_shortcut_back(start_menu_entry(), shortcut_before)")
    assert before < install < whatever_happened < uninstalled < after
    # Elsewhere only whether there was one is asked, and nothing but
    # put_shortcut_back removes or writes the entry.
    assert "shortcut_before=shortcut_before is not None," in script
    assert "start_menu_entry().unlink()" not in script


# ── The check's watch of the desktop ─────────────────────────────────────────


def test_the_setup_check_looks_at_the_desktop_as_often_as_the_build_check(
    check: ModuleType,
) -> None:
    """Every 200 ms, it missed a window that was there for less: the
    build check's own watch looks twenty times a second for that reason.
    Both go by one number."""
    import inspect

    build_check = importlib.import_module("check_standalone")
    every = inspect.signature(check.Watch.__init__).parameters["every"].default

    assert every == build_check.LOOK_EVERY == 0.05
    assert inspect.signature(build_check.ConsoleWatch.__init__).parameters["every"].default == every
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    assert "self._stop.wait(self._every)" in script and "wait(0.2)" not in script


class _Desktop:
    """Stands in for the desktop: what a look finds there, look by look."""

    def __init__(self) -> None:
        self.looks = 0
        self.fails: Exception | None = None

    def windows(self) -> dict[int, tuple[int, str, str]]:
        self.looks += 1
        if self.fails is not None and self.looks > 1:
            raise self.fails
        found = {1: (100, "Shell_TrayWnd", "")}
        if self.looks == 4:
            # There for one look, and gone by the next.
            found[7] = (4242, "#32770", "A window of the app's")
            found[8] = (4343, "#32770", "The first start's dialog")
            found[9] = (5555, "Notepad", "Somebody else's")
        return found

    def consoles(self) -> dict[int, str]:
        return {3: "ConsoleWindowClass"} if self.looks in (0, 5) else {}

    def program(self, pid: int) -> str:
        # With "/", which names a file on Windows too: the test runs anywhere.
        ours = {4242: "autogpt-tray.exe", 4343: "autogpt-tray.exe"}
        folder = "C:/Users/Ada/AppData/Local/AutoGPTLocalPC/current"
        return f"{folder}/{ours[pid]}" if pid in ours else ""


def test_the_watch_sees_a_window_that_is_there_for_one_look(check: ModuleType) -> None:
    import time

    desktop = _Desktop()
    # A console that was there before the watch began is not the app's.
    desktop_before = desktop.consoles()
    assert desktop_before == {3: "ConsoleWindowClass"}
    desktop.consoles = lambda: (  # type: ignore[method-assign]
        {3: "ConsoleWindowClass", **({4: "ConsoleWindowClass"} if desktop.looks == 5 else {})}
    )
    watch = check.Watch(
        lambda program: "AutoGPTLocalPC" in program,
        windows=desktop.windows,
        consoles=desktop.consoles,
        program=desktop.program,
        every=0.001,
    )
    watch.allowed.add(4343)
    give_up = time.monotonic() + 30
    while desktop.looks < 8:
        assert time.monotonic() < give_up, "the watch never looked"
        time.sleep(0.001)
    watch.stop()

    assert watch.failed is None
    assert watch.consoles == {4: "ConsoleWindowClass"}
    assert watch.windows == [
        (7, 4242, "#32770", "A window of the app's", "autogpt-tray.exe"),
        (8, 4343, "#32770", "The first start's dialog", "autogpt-tray.exe"),
    ]
    assert watch.unexpected() == ['autogpt-tray.exe: #32770 "A window of the app\'s"']


def test_a_release_feed_is_held_to_its_packages_size_too(
    check: ModuleType, pack: ModuleType, tmp_path: Path
) -> None:
    """The installed app takes no entry without a size above zero. A feed
    that named the right file by the right SHA-256 and gave its size as 0
    passed the check, and would have updated no computer."""
    package = tmp_path / pack.package_name("0.12.1")
    package.write_bytes(b"the package")
    entry = {
        "Version": "0.12.1",
        "Type": "Full",
        "FileName": package.name,
        "SHA256": hashlib.sha256(b"the package").hexdigest().upper(),
        "Size": len(b"the package"),
    }

    assert check.feed_lists({"Assets": [entry]}, package, "0.12.1")

    for wrong in (
        {"Size": 0},
        {"Size": len(b"the package") + 1},
        {"Size": str(len(b"the package"))},
        # A number that is no whole one, which the app takes no entry with.
        {"Size": float(len(b"the package"))},
        {"Size": True},
        {"SHA256": "0" * 64},
        {"FileName": "another.nupkg"},
        {"Version": "0.12.2"},
        {"Type": "Delta"},
    ):
        assert not check.feed_lists({"Assets": [{**entry, **wrong}]}, package, "0.12.1"), wrong
    without = {name: value for name, value in entry.items() if name != "Size"}
    assert not check.feed_lists({"Assets": [without]}, package, "0.12.1")
    for no_such_feed in ({"Assets": [entry, entry]}, {"Assets": []}, {}, [], {"Assets": ["x"]}):
        assert not check.feed_lists(no_such_feed, package, "0.12.1"), no_such_feed
    # Yes is no size either, though Python counts it as 1.
    package.write_bytes(b"1")
    one = {**entry, "SHA256": hashlib.sha256(b"1").hexdigest()}
    assert check.feed_lists({"Assets": [{**one, "Size": 1}]}, package, "0.12.1")
    assert not check.feed_lists({"Assets": [{**one, "Size": True}]}, package, "0.12.1")


def test_the_stand_ins_build_is_given_its_paths_and_not_written_with_them(
    check: ModuleType,
) -> None:
    """Written into the command between quotes, a temporary folder with
    an apostrophe in its name broke it off, a curved one (which Windows
    PowerShell takes for a quote too) as much as a plain one. The paths
    are in the command's environment, and no part of its text. And the
    source is written as UTF-8 with no byte-order mark, which Windows
    PowerShell reads in the account's own code page unless it is told: a
    path in it with a letter outside ASCII was compiled in as another,
    and the stand-in started nothing."""
    source = Path("C:/Users/O\u2019Neil's/Temp/stand-in.cs")
    program = Path("C:/Users/O\u2019Neil's/Temp/stand-in.exe")
    # Whatever the two were set to before: an earlier run's, say.
    with pytest.MonkeyPatch.context() as before:
        before.setenv("AUTOGPT_CHECK_STAND_IN_SOURCE", "an-earlier-one.cs")
        before.setenv("AUTOGPT_CHECK_STAND_IN_PROGRAM", "an-earlier-one.exe")
        replaced = check.build_environment(source, program)
        assert replaced["AUTOGPT_CHECK_STAND_IN_SOURCE"] == str(source)
        assert replaced["AUTOGPT_CHECK_STAND_IN_PROGRAM"] == str(program)
        assert len(replaced) == len(os.environ)

    environment = check.build_environment(source, program)

    # By the names the command reads them under, spelled out here: given
    # the name of another of the script's constants, the program's whole
    # source became the name of a variable, which Windows refuses.
    # Whatever this environment already holds, those two among it.
    given = {
        "AUTOGPT_CHECK_STAND_IN_SOURCE": str(source),
        "AUTOGPT_CHECK_STAND_IN_PROGRAM": str(program),
    }
    assert {name: environment[name] for name in given} == given
    assert all(
        f"$env:{name})" in check.BUILD_COMMAND or f"$env:{name} " in check.BUILD_COMMAND
        for name in given
    )
    assert {name: value for name, value in environment.items() if name not in given} == {
        name: value for name, value in os.environ.items() if name not in given
    }
    # The stand-in's source is still what the script compiles, under its own name.
    assert "class" in check.STAND_IN_PROGRAM and "=" in check.STAND_IN_PROGRAM
    assert check.BUILD_COMMAND == (
        "Add-Type -TypeDefinition (Get-Content -Raw -Encoding UTF8 "
        "-LiteralPath $env:AUTOGPT_CHECK_STAND_IN_SOURCE) "
        "-OutputAssembly $env:AUTOGPT_CHECK_STAND_IN_PROGRAM -OutputType WindowsApplication"
    )
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    assert "                BUILD_COMMAND,\n" in script
    assert "env=build_environment(source, self.program)," in script
    assert script.count("Add-Type -TypeDefinition") == 1
    # The same for the folder whose running programs are asked for: the
    # command names a variable, and the folder is in the environment.
    assert check.RUNNING_COMMAND == (
        "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        "$_.ExecutablePath.StartsWith($env:AUTOGPT_CHECK_INSTALL_ROOT, 'OrdinalIgnoreCase') } | "
        'ForEach-Object { "$($_.Name) $($_.ProcessId)" }'
    )
    assert check.RUNNING_UNDER == "AUTOGPT_CHECK_INSTALL_ROOT"
    assert '"-Command", RUNNING_COMMAND],' in script
    assert 'env=dict(os.environ, **{RUNNING_UNDER: f"{self.root}\\\\"}),' in script
    assert "StartsWith('" not in script


def test_a_step_of_the_clean_up_that_fails_leaves_the_steps_after_it_to_be_made(
    check: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    """The uninstaller not ending in its time raised out of the clean-up:
    the Start menu's entry, what starts at login and Velopack's log were
    then left as the check had changed them, on whoever's account it ran."""
    made: list[str] = []

    def never_ends() -> None:
        raise subprocess.TimeoutExpired(["Update.exe", "--uninstall", "--silent"], 300)

    def refused() -> None:
        raise PermissionError(13, "Access is denied")

    check.as_found("run the uninstaller to its end", never_ends)
    check.as_found("put back what this account starts at login", refused)
    check.as_found("do what can be done", lambda: made.append("done"))

    printed = capsys.readouterr().out
    assert made == ["done"]
    assert "note  could not run the uninstaller to its end: " in printed
    assert "timed out after 300 seconds" in printed
    assert "note  could not put back what this account starts at login: " in printed
    # By the script's own lines, which run on Windows: both go through it.
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    cleans_up = script[script.index("    finally:\n        if watch is not None:") :]
    assert "lambda: subprocess.run(uninstall, env=env, timeout=300, check=False)," in cleans_up
    assert "lambda: set_starts_at_login(at_login_kept, at_login_kind)," in cleans_up
    assert "subprocess.run(" not in cleans_up.replace("lambda: subprocess.run(", "")


def test_what_starts_at_login_is_kept_as_the_registry_holds_it(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Made into text when it was read, a value of another kind (bytes)
    went back as text under the kind it had been, which is not what was
    there."""
    held: dict[str, tuple[Any, int]] = {check.RUN_ENTRY: (b"\x01\x02", 3)}

    class Registry:
        HKEY_CURRENT_USER, REG_SZ = "HKCU", 1

        @contextlib.contextmanager
        def _key(self, _root: str, _path: str) -> Any:
            yield self

        CreateKey = OpenKey = _key

        def QueryValueEx(self, _key: Any, name: str) -> tuple[Any, int]:  # noqa: N802
            return held[name]

        def SetValueEx(self, _key: Any, name: str, _zero: int, kind: int, value: Any) -> None:  # noqa: N802
            held[name] = (value, kind)

    monkeypatch.setitem(sys.modules, "winreg", Registry())
    kept = check.kept_at_login()
    assert kept == (b"\x01\x02", 3)

    held[check.RUN_ENTRY] = ("C:\\the\\app.exe", 1)
    check.set_starts_at_login(*kept)

    assert held[check.RUN_ENTRY] == (b"\x01\x02", 3)
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    assert "at_login = None if at_login_kept is None else str(at_login_kept)" in script


@pytest.mark.parametrize("kind", [1, 2, None])
def test_what_starts_at_login_is_put_back_as_the_kind_of_value_it_was(
    check: ModuleType, monkeypatch: pytest.MonkeyPatch, kind: int | None
) -> None:
    """An entry with %variables% in it, which Windows fills in, came back
    as plain text: changed by the check, though every check passed."""

    class Registry:
        HKEY_CURRENT_USER, REG_SZ, REG_EXPAND_SZ = "HKCU", 1, 2

        def __init__(self) -> None:
            self.held: dict[str, tuple[str, int]] = {}

            self.refuses: OSError | None = None

        @contextlib.contextmanager
        def _key(self, _root: str, _path: str) -> Any:
            yield self

        CreateKey = OpenKey = _key

        def QueryValueEx(self, _key: Any, name: str) -> tuple[str, int]:  # noqa: N802
            if self.refuses is not None:
                raise self.refuses
            if name not in self.held:
                raise FileNotFoundError(name)
            return self.held[name]

        def SetValueEx(self, _key: Any, name: str, _zero: int, kind: int, value: str) -> None:  # noqa: N802
            self.held[name] = (value, kind)

        def DeleteValue(self, _key: Any, name: str) -> None:  # noqa: N802
            if name not in self.held:
                raise FileNotFoundError(name)
            del self.held[name]

    registry = Registry()
    monkeypatch.setitem(sys.modules, "winreg", registry)
    before = ("%LOCALAPPDATA%\\Other\\other.exe", kind) if kind else None
    if before is not None:
        registry.held[check.RUN_ENTRY] = before
    assert check.kept_at_login() == before
    # One that may be there and can't be read is not none: taken for none,
    # the check deleted it at its end.
    registry.refuses = PermissionError(5, "Access is denied")
    with pytest.raises(PermissionError):
        check.kept_at_login()
    registry.refuses = None

    # What the app that the check installs writes there, and its removal.
    registry.held[check.RUN_ENTRY] = ("C:\\the\\app.exe", 1)
    check.set_starts_at_login(before[0] if before else None, kind)

    assert registry.held.get(check.RUN_ENTRY) == before
    # With none there before, and none there now, there is nothing to take away.
    if before is None:
        check.set_starts_at_login(None, None)
        assert registry.held == {}


def test_a_start_menu_entry_that_cant_be_read_is_not_taken_for_none(
    check: ModuleType, tmp_path: Path
) -> None:
    """Taken for none, Setup wrote its own over it, and the check had
    nothing to put back: only one that is not there is none."""
    assert check.read_shortcut(tmp_path / "none.lnk") is None
    unreadable = tmp_path / "AutoGPT Local PC.lnk"
    unreadable.mkdir()

    with pytest.raises(OSError) as refused:
        check.read_shortcut(unreadable)

    assert not isinstance(refused.value, FileNotFoundError)


def _looks(check: ModuleType, *looks: dict[int, tuple[int, str, str]]) -> Any:
    """A watch that is shown `looks`, one after another: the first is what
    is on the desktop when it begins."""
    desktop = _Desktop()
    shown = iter(looks)
    watch = check.Watch(
        lambda program: "AutoGPTLocalPC" in program,
        # The last of them again for the look a watch makes as it stops.
        windows=lambda: next(shown, looks[-1]),
        consoles=dict,
        program=desktop.program,
        # Looked at by the test, one look at a time.
        every=3600,
    )
    for _look in looks[1:]:
        watch.look()
    watch._stop.set()
    watch._thread.join(15)
    return watch


def test_only_the_dialog_that_was_found_is_let_through_and_no_other_window_of_its_program(
    check: ModuleType,
) -> None:
    """Every window of the program that shows the first start's dialog
    was let through: a second one, there for a moment, went unseen."""
    shell = {1: (100, "Shell_TrayWnd", "")}
    dialog = {8: (4343, "#32770", "The first start's dialog")}
    watch = _looks(
        check,
        shell,
        {**shell, **dialog},
        {**shell, **dialog, 10: (4343, "#32770", "A second window of its")},
        {**shell, **dialog},
    )

    assert watch.expect_one_dialog(4343, lambda _pid: [8])

    assert watch.unexpected() == ["autogpt-tray.exe: #32770 'A second window of its'"]
    # By its process as well: the same handle in another program's hands is not it.
    watch.expected = {(8, 4242)}
    assert len(watch.unexpected()) == 2
    # With two up in the look that says which is meant, neither is let
    # through: the second could close again before anything counted them.
    watch.expected = set()
    assert not watch.expect_one_dialog(4343, lambda _pid: [8, 10])
    assert not watch.expect_one_dialog(4343, lambda _pid: [])
    assert watch.expected == set() and len(watch.unexpected()) == 2


def test_a_window_that_is_given_the_handle_of_one_that_closed_is_looked_at(
    check: ModuleType,
) -> None:
    """Windows gives a closed window's handle to a later one. Every handle
    the watch had seen stayed known for good, so a window of the app's
    with such a handle was never asked whose it is: of one that was there
    before the check, or of one that came and went during it."""
    shell = {1: (100, "Shell_TrayWnd", ""), 2: (5555, "Notepad", "There before the check")}
    watch = _looks(
        check,
        shell,
        {1: shell[1], 9: (5555, "Notepad", "Somebody else's")},
        {1: shell[1]},
        {1: shell[1], 9: (4242, "#32770", "With the handle of one that came and went")},
        {1: shell[1], 9: (4242, "#32770", "With the handle of one that came and went")},
        {1: shell[1], 2: (4242, "#32770", "With the handle of one from before")},
    )

    assert watch.failed is None
    assert [(window, title) for window, _pid, _kind, title, _program in watch.windows] == [
        (9, "With the handle of one that came and went"),
        (2, "With the handle of one from before"),
    ]


def test_a_watch_that_could_not_look_at_the_desktop_says_so(check: ModuleType) -> None:
    """Seeing nothing proves nothing then, and the check fails on it."""
    desktop = _Desktop()
    desktop.fails = OSError("no desktop to look at")
    watch = check.Watch(
        lambda _program: True,
        windows=desktop.windows,
        consoles=desktop.consoles,
        program=desktop.program,
        every=0.001,
    )
    watch.stop()

    assert isinstance(watch.failed, OSError) and watch.windows == []
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")
    assert "            watch.failed is None,\n" in script


def test_the_check_leaves_velopacks_log_as_it_found_it() -> None:
    """One that was there before the check is put back, and one the check
    made is deleted: by the script's own lines, which run on Windows."""
    script = (ROOT / "scripts" / "check_windows_setup.py").read_text(encoding="utf-8")

    before = script.index("log_before = velopack_log().read_bytes() if velopack_log().is_file()")
    install = script.index(
        "if check_install(\n            setup, app, build, package, signing, scratch, "
    )
    after = script.index("velopack_log().write_bytes(log_before)")
    assert before < install < after
    assert "if log_before is None:\n                velopack_log().unlink()" in script


# ── The first start's window, as the check reads it and photographs it ──────


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The check's look at a Windows desktop, imported as the check
    imports it."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("windows_desktop")


def test_what_the_check_expects_a_screen_reader_to_find_is_what_the_window_holds(
    desktop: ModuleType,
) -> None:
    """The check holds what UI Automation says of the installed app's
    window to what the app writes down of the question it asks. That is
    the window's own parts for every case of it: each line a text and each
    button a button, in the order the window makes them, and no logo."""
    from autogpt_local_executor.tray import first_window, windows

    for signed_in in (True, False):
        for computer_use in (True, False):
            for commands in (True, False):
                for administrator in (None, *model.Administrator):
                    asked = model.welcome(
                        signed_in=signed_in,
                        starts_at_login=True,
                        allowed=model.Allowed(computer_use=computer_use, commands=commands),
                        administrator=administrator,
                    )
                    written = {
                        "heading": asked.heading,
                        "text": asked.text,
                        "buttons": list(asked.buttons),
                    }

                    assert desktop.asked_in_order(written) == [
                        ("button" if part.kind == "button" else "text", part.text)
                        for part in first_window.parts(asked, windows.button_ids(asked))
                        if part.kind != "logo"
                    ]


def test_the_checks_pictures_are_png_files(desktop: ModuleType) -> None:
    """Made by the check itself, from the screen's pixels as Windows hands
    them over (blue first): read back here pixel for pixel."""
    import struct
    import zlib

    blue_green_red = bytes([10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 1, 2, 3, 255])

    made = desktop.png(2, 2, blue_green_red)

    assert made.startswith(b"\x89PNG\r\n\x1a\n")
    chunks: dict[bytes, bytes] = {}
    at = 8
    while at < len(made):
        (size,) = struct.unpack(">I", made[at : at + 4])
        kind, data = made[at + 4 : at + 8], made[at + 8 : at + 8 + size]
        (checked,) = struct.unpack(">I", made[at + 8 + size : at + 12 + size])
        assert checked == zlib.crc32(kind + data), kind
        chunks[kind] = data
        at += 12 + size
    assert struct.unpack(">IIBBBBB", chunks[b"IHDR"]) == (2, 2, 8, 2, 0, 0, 0)
    assert zlib.decompress(chunks[b"IDAT"]) == bytes(
        [0, 30, 20, 10, 60, 50, 40, 0, 90, 80, 70, 3, 2, 1]
    )


def test_the_check_goes_by_the_first_windows_own_names_and_numbers(
    check: ModuleType, desktop: ModuleType
) -> None:
    from autogpt_local_executor.tray import first_window, hooks, windows

    assert check.FIRST_RUN == hooks.FIRST_RUN_VARIABLE
    assert check.WINDOW_PICTURES == (first_window.LOGO_ON_LIGHT, first_window.LOGO_ON_DARK)
    asked = model.welcome(signed_in=True, starts_at_login=True)
    # The one button of a computer that is signed in is the first.
    assert windows.button_ids(asked) == [check.SIGN_IN_BUTTON]
    # The address of the settings-file case is one the app is otherwise
    # never started for, and not the one that must stay so.
    assert len({check.A_THIRD_PLATFORM, check.ANOTHER_PLATFORM, check.NO_PLATFORM}) == 3
    # The window is 440 pixels wide inside at 100%, which the check holds
    # each scaling's window to.
    assert first_window.WIDTH == 440
    assert "inside == round(440 * scaling / 100)" in (
        ROOT / "scripts" / "check_windows_setup.py"
    ).read_text(encoding="utf-8")
    # Every scaling the check asks for is one Settings offers.
    assert {100, 150, 200} <= set(desktop.SCALINGS)
    assert desktop.PERSONALIZE_KEY == first_window.PERSONALIZE_KEY
    assert first_window.APPS_LIGHT in desktop.LIGHT_NAMES


def test_the_check_expects_the_apps_own_words_of_running_as_an_administrator(
    check: ModuleType,
) -> None:
    """Written out in the check, which reads no code of the app's, and
    held to the app's here. And the check goes by the app's own reading of
    Windows' answer for a start that was made so once."""
    from autogpt_local_executor.tray import windows

    assert check.AS_ADMINISTRATOR == model.ADMINISTRATOR_WARNING
    assert check.AS_YOURSELF == model.ADMINISTRATOR_AS_YOURSELF
    assert check.STARTED_SO_THIS_ONCE == windows._ELEVATION_FULL
    # What the check expects of a build machine, whose every program runs
    # as an administrator: the warning alone, as its own paragraph after
    # the sign-in.
    always = model.welcome(
        signed_in=False, starts_at_login=True, administrator=model.Administrator.ALWAYS
    )
    assert always.text.split("\n\n")[1:2] == [check.AS_ADMINISTRATOR]
    assert check.AS_YOURSELF not in always.text


def test_an_environment_is_handed_to_a_new_process_as_windows_takes_one(
    desktop: ModuleType,
) -> None:
    """For the app the check starts as a person: each name with its value
    and a NUL, in the order Windows keeps them (by name, capitals and
    small letters alike), and one more NUL to end the list."""
    block = desktop.environment_block({"b": "2", "A": "1", "C": "x=y"})

    assert block == "A=1\0b=2\0C=x=y\0\0"
    assert desktop.environment_block({}) == "\0"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows starts one")
def test_off_windows_the_check_starts_nothing_as_a_person(
    desktop: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(OSError, match="Windows only"):
        desktop.start_as_a_person("program", env={}, cwd=tmp_path)
    with pytest.raises(OSError, match="Windows only"):
        desktop.runs_as_an_administrator()


@pytest.mark.skipif(sys.platform != "win32", reason="calls into Windows")
def test_on_windows_a_program_started_as_a_person_runs_as_no_administrator(
    desktop: ModuleType, tmp_path: Path
) -> None:
    """Whatever this test runs as: started so, a program is told by
    Windows that it runs as no administrator, and it has the environment
    and the folder it was given."""
    import ctypes

    says = tmp_path / "says.json"
    script = tmp_path / "says.py"
    script.write_text(
        "import ctypes, json, os, sys\n"
        "json.dump({'administrator': bool(ctypes.WinDLL('shell32').IsUserAnAdmin()),\n"
        "           'given': os.environ.get('GIVEN'), 'in': os.getcwd()},\n"
        "          open(sys.argv[1], 'w'))\n",
        encoding="utf-8",
    )
    command = subprocess.list2cmdline([sys.executable, str(script), str(says)])

    started = desktop.start_as_a_person(
        command, env={**os.environ, "GIVEN": "a value"}, cwd=tmp_path
    )

    assert started.wait(60) == 0
    said = json.loads(says.read_text(encoding="utf-8"))
    assert said == {"administrator": False, "given": "a value", "in": str(tmp_path)}
    assert started.pid > 0 and started.poll() == 0
    # And this process's own answer is Windows' other answer for it.
    is_one = bool(ctypes.WinDLL("shell32").IsUserAnAdmin())  # type: ignore[attr-defined]
    elevated, kind = desktop.runs_as_an_administrator()
    assert elevated is is_one and kind in (1, 2, 3)


def test_what_reads_the_window_on_the_build_machine_is_pinned_and_is_not_in_the_build() -> None:
    """One package, by its hash, installed for the check alone: the build
    itself takes nothing but what its own list names."""
    pinned = (PINS / "check-windows.txt").read_text(encoding="utf-8")
    named = [line for line in pinned.splitlines() if line and not line.startswith(("#", " "))]

    assert len(named) == 1 and re.fullmatch(r"comtypes==[\d.]+ \\", named[0]), named
    assert pinned.count("--hash=sha256:") == 1
    assert "comtypes" not in (PINS / "requirements.txt").read_text(encoding="utf-8")
    assert "comtypes" not in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    workflow = (ROOT.parent / ".github" / "workflows" / "local-executor-standalone.yml").read_text(
        encoding="utf-8"
    )
    installed = workflow.index(
        "pip install --require-hashes --no-deps -r packaging/standalone/check-windows.txt"
    )
    checked = workflow.index('scripts/check_windows_setup.py "$ARCHIVE" --setup dist/setup')
    assert installed < checked
    # The pictures are kept also where the check failed: a picture says
    # what was on the screen.
    assert "--pictures dist/app-pictures" in workflow[checked : workflow.index("\n", checked)]
    kept = workflow[workflow.index("Keep the pictures of the app's first window (Windows)") :]
    assert "if: always() && runner.os == 'Windows'" in kept
    assert "path: local_executor/dist/app-pictures" in kept
