"""The Windows Setup: what the app is called, which version a build gets,
and what `vpk` is asked to make (scripts/pack_windows_setup.py).

Setup itself is made and run on a Windows machine
(scripts/check_windows_setup.py, in .github/workflows/local-executor-standalone.yml).
What decides anything before that is held here, where it runs on every OS.
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path
from types import ModuleType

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


def test_a_person_reads_the_name_the_tray_shows(pack: ModuleType) -> None:
    assert pack.TITLE == model.NAME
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
    assert options["--packTitle"] == "AutoGPT"
    assert options["--runtime"] == options["--channel"] == "win-x64"
    assert options["--icon"].endswith("connected.ico")


def test_setup_puts_one_entry_in_the_start_menu_and_none_on_the_desktop(
    pack: ModuleType, tmp_path: Path
) -> None:
    command = pack.pack_command(Path("vpk.exe"), tmp_path, "0.12.1", tmp_path, [])

    assert _options(command)["--shortcuts"] == "StartMenuRoot"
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
    kept = [
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in kinds
        and not {"build", "dist", ".venv"} & set(path.relative_to(ROOT).parts)
    ]

    assert kept == []


class _Made:
    """A stand-in for running a command: it writes down what was run, and
    for `vpk pack` leaves the files vpk does."""

    def __init__(self, leave: list[str]) -> None:
        self.ran: list[list[str]] = []
        self.shown: list[list[str]] = []
        self._leave = leave

    def __call__(self, command: list[str], *, env: dict[str, str], shown: list[str] | None = None):
        self.ran.append(command)
        self.shown.append(shown or command)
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


def test_the_pinned_vpk_is_installed_from_its_own_folder_alone(
    pack: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the machine's own package sources left in, dotnet could take
    the tool from one of them, whatever the file that was checked holds."""
    content = b"the pinned file"
    pin = tmp_path / "vpk.txt"
    digest = pack.hashlib.sha256(content).hexdigest()
    pin.write_text(f"vpk==9.9.9 --hash=sha256:{digest}\n", encoding="utf-8")
    monkeypatch.setattr(pack, "VPK_PIN", pin)
    monkeypatch.setattr(pack.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(content))
    monkeypatch.setattr(pack, "dotnet_environment", lambda: ("dotnet", {}))
    work = tmp_path / "work"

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
    config = Path(command[command.index("--configfile") + 1]).read_text(encoding="utf-8")
    assert "<clear />" in config
    assert re.findall(r'<add key="[^"]+" value="([^"]+)" />', config) == [str(work / "vpk-package")]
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
