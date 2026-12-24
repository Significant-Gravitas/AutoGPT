"""Adding computer use keeps the shim that is installed.

The hint that preflight, `doctor` and the driver's errors show for a shim
without cua-driver ran `pipx install --force` on the repository with no
revision. A person who had installed the revision their deployment pins,
and followed it, had their shim replaced by whatever was on the default
branch, which may speak another protocol than their deployment.

The hint adds the extra's packages to the install that is there now. pip
leaves an installed package as it is, whatever it was installed from, so
the shim keeps its revision without the hint having to name one. It names
the packages themselves and adds them with `pipx inject`, so that pipx's
record of what the shim was installed from stays the revision as well.

It gives `pipx inject` its `--force`, which is about the packages it names
and not the shim: without it pipx leaves a package the environment already
has as it is, at whatever version, and still exits 0. A person with a
driver of another version, which the shim refuses, ran the hint and had the
same driver afterwards.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import NoReturn

import pytest
from packaging.version import InvalidVersion, Version

from autogpt_local_executor import doctor
from autogpt_local_executor.computer_use import driver
from autogpt_local_executor.computer_use.catalog import REVIEWED_DRIVER_VERSION
from autogpt_local_executor.computer_use.driver import (
    COMPUTER_USE_INSTALL,
    CuaDriverBridge,
    DriverUnavailable,
)
from autogpt_local_executor.config import ShimConfig

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "github.com/Significant-Gravitas/autogpt-local-executor"


def test_the_hint_adds_what_computer_use_needs_to_the_install_that_is_there() -> None:
    pinned = f'"cua-driver=={REVIEWED_DRIVER_VERSION}"'
    assert driver.computer_use_install("linux") == (
        f"pipx inject --force autogpt-local-executor {pinned}"
    )
    assert driver.computer_use_install("win32") == driver.computer_use_install("linux")
    assert driver.computer_use_install("darwin") == (
        f"pipx inject --force autogpt-local-executor {pinned} "
        '"pyobjc-framework-ApplicationServices>=10.0" "pyobjc-framework-Cocoa>=10.0" '
        '"pyobjc-framework-Quartz>=10.0"'
    )
    assert COMPUTER_USE_INSTALL == driver.computer_use_install(sys.platform)
    for hint in (driver.computer_use_install("linux"), driver.computer_use_install("darwin")):
        # Nothing in it installs the shim again, from anywhere: its --force
        # is `pipx inject`'s, for the packages it names.
        assert "pipx install" not in hint
        assert "git+" not in hint
        assert REPOSITORY not in hint
        # As cmd.exe, PowerShell and POSIX shells all take it: nothing they
        # read as their own outside the double quotes, and none of what
        # they read inside them.
        outside_the_quotes = "".join(hint.split('"')[::2])
        assert not set(outside_the_quotes) & set("'$`!%^&|<>")
        assert not set(hint) & set("'$`!%^&|")


def test_the_hint_names_the_shim_only_as_the_install_to_add_to() -> None:
    """`pipx runpip <app> install "<app>[extra]"` left the shim's files as
    they were, but pipx took `<app>[extra]` for the app's new source, in
    place of the revision it was installed from. A later `pipx reinstall`
    or `pipx upgrade` would then have fetched the shim by name from the
    package index: another release, or none. `pipx inject` adds packages
    to the app's environment, records them as injected, and leaves the
    app's own source as it was."""
    for platform in ("linux", "win32", "darwin"):
        words = driver.computer_use_install(platform).split()
        assert words[:4] == ["pipx", "inject", "--force", "autogpt-local-executor"]
        for requirement in words[4:]:
            assert "autogpt-local-executor" not in requirement, requirement


def test_the_hints_packages_are_the_extras() -> None:
    """What the hint adds is what `pip install "<shim>[computer-use]"` would
    have: pyproject.toml's list for the extra, by OS."""
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    everywhere, on_macos = [], []
    for requirement in project["optional-dependencies"]["computer-use"]:
        package, _, marker = (part.strip() for part in requirement.partition(";"))
        if not marker:
            everywhere.append(package)
        else:
            assert marker == "sys_platform == 'darwin'", requirement
            on_macos.append(package)

    assert list(driver.COMPUTER_USE_PACKAGES) == everywhere
    assert list(driver.COMPUTER_USE_PACKAGES_MACOS) == on_macos


async def test_a_missing_driver_is_answered_with_the_hint(monkeypatch) -> None:
    monkeypatch.setattr(driver, "find_driver_binary", lambda _explicit=None: None)
    bridge = CuaDriverBridge(tools=frozenset({"click"}), platform="linux")
    try:
        with pytest.raises(DriverUnavailable) as missing:
            await bridge.snapshot()
    finally:
        await bridge.close()

    assert COMPUTER_USE_INSTALL in missing.value.message
    assert "einstall" not in missing.value.message
    assert "leaves the local executor" in missing.value.message


def test_doctor_shows_the_hint(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setattr(doctor, "find_driver_binary", lambda _path=None: None)
    config = ShimConfig(
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "_audit.log",
        platform_url="http://localhost:9999",
        machine_id="test-machine",
        enable_computer_use=True,
    )

    doctor.run_doctor(config)

    out = capsys.readouterr().out
    assert COMPUTER_USE_INSTALL in out
    assert "pipx install --force" not in out


# ── What the hint rests on ───────────────────────────────────────────────────


def _wheel(
    folder: Path,
    name: str,
    *,
    version: str = "1.0",
    requires: str = "",
    extra: str = "",
    script: str = "",
) -> Path:
    """A wheel made by hand: no build tool, and nothing fetched. `script`
    is a command it installs, which pipx asks of a package it installs."""
    module = name.replace("-", "_")
    info = f"{module}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    if extra:
        metadata += f'Provides-Extra: {extra}\nRequires-Dist: {requires}; extra == "{extra}"\n'
    files = {
        f"{module}/__init__.py": "INSTALLED = 'the first one'\n",
        f"{info}/METADATA": metadata,
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: by-hand\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    if script:
        files[f"{module}/__init__.py"] += "\n\ndef main():\n    pass\n"
        files[f"{info}/entry_points.txt"] = f"[console_scripts]\n{script} = {module}:main\n"
    record = []
    for path, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=")
        record.append(f"{path},sha256={digest.decode()},{len(text.encode())}")
    files[f"{info}/RECORD"] = "\n".join([*record, f"{info}/RECORD,,"]) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / f"{module}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, text in files.items():
            archive.writestr(path, text)
    return wheel


def _run(*command: str, **settings: str) -> subprocess.CompletedProcess[str]:
    """Run `command` without the pip, pipx and uv settings of whoever runs
    the tests: their PIP_*, PIPX_* and UV_* variables and their pip
    configuration files. `--no-index` turns none of those off, and with a PIP_TARGET of
    theirs the package went to that folder: outside the test's environment,
    where the test then looked for it in vain. `settings` are the ones the
    command gets in their place.

    Nor with their umask, where there is one: under 002, which many a Linux
    account has, the folders pipx makes are the group's to change, and a
    pipx from 1.19.3 on then refuses to use them."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(("PIP_", "PIPX_", "UV_"))
    }
    environment["PIP_CONFIG_FILE"] = os.devnull
    environment.update(settings)
    return subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        check=False,
        env=environment,
        umask=0o022 if os.name == "posix" else -1,
    )


def test_pip_adds_the_extras_package_and_leaves_the_installed_package_alone(
    tmp_path: Path,
) -> None:
    """What the hint asks pip to do, with real pip and nothing fetched: the
    shim is installed (from a file here; pip records a Git revision or an
    index the same way), and then the package its extra names is asked
    for by its own name, with only that package to be had. pip can't fetch
    the shim again, and isn't asked to: it adds the package."""
    environment = tmp_path / "environment"
    made = _run(sys.executable, "-m", "venv", str(environment))
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if made.returncode != 0 or not python.exists():
        pytest.skip(f"no virtual environment with pip can be made here: {made.stderr[-200:]}")
    shim = _wheel(tmp_path / "only-the-shim", "theshim", requires="thedriver==1.0", extra="use")
    _wheel(tmp_path / "only-the-driver", "thedriver")
    pip = (str(python), "-m", "pip", "--disable-pip-version-check")
    installed = _run(*pip, "install", "--no-index", str(shim))
    assert installed.returncode == 0, installed.stderr
    module = next(environment.rglob("theshim/__init__.py"))
    module.write_text("INSTALLED = 'the first one, untouched'\n", encoding="utf-8")

    # What `pipx inject` runs in the shim's environment: pip, for the
    # packages it was given.
    added = _run(
        *pip,
        "install",
        "--no-index",
        "--find-links",
        str(tmp_path / "only-the-driver"),
        "thedriver==1.0",
    )

    assert added.returncode == 0, added.stdout + added.stderr
    listed = _run(*pip, "list", "--format=freeze").stdout
    assert "theshim==1.0" in listed
    assert "thedriver==1.0" in listed
    # The installed package wasn't written again.
    assert module.read_text(encoding="utf-8") == "INSTALLED = 'the first one, untouched'\n"


# ── What pipx does with the hint ─────────────────────────────────────────────

SHIM = "autogpt-local-executor"
DRIVER = "cua-driver"
# A driver the shim refuses (another minor version), as an earlier install
# of computer use left it.
OTHER_DRIVER_VERSION = "0.1.0"


# The first pipx that reads PIPX_DISABLE_SHARED_LIBS_AUTO_UPGRADE. An older
# one upgrades its own pip from the index first, which the test shuts off,
# and fails there, before the hint is ever run.
PIPX_AT_LEAST = (1, 13, 0)
# The first pipx that refuses, as its own pip, the one its Python comes
# with: it wants pip 26.2.2 or later (`_PIP_FLOOR` in its shared_libs.py).
# With nothing fetched it takes a newer one only from a pip wheel in a
# folder it is handed with --find-links; PIP_FIND_LINKS it does not read
# for this.
PIPX_WANTS_A_NEWER_PIP_FROM = (1, 19, 3)
# The folder that wheel is in. CI downloads it before the tests run
# (.github/workflows/local-executor-ci.yml), so the test still fetches
# nothing. For such a pipx here:
#   python -m pip download pip --no-deps --dest <folder>
PIP_WHEELS = "AUTOGPT_SHIM_TEST_PIP_WHEELS"
# The first uv such a pipx installs with. With an older one on PATH (a
# prerelease of this one too), or one that doesn't run, it installs with pip
# (`_MIN_UV_VERSION` and `find_uv_binary` in its backends/uv.py).
UV_AT_LEAST = Version("0.9.17")


def _pipx_version(said: str) -> tuple[int, ...]:
    """The numbers of what `pipx --version` printed."""
    return tuple(int(number) for number in re.findall(r"\d+", said)[:3])


def _uv_version(said: str) -> Version | None:
    """What `uv --version` printed, read as pipx reads it (`_VERSION_RE`
    and `Version` in its backends/uv.py), or None."""
    found = re.search(r"uv\s+(\S+)", said)
    if found is None:
        return None
    try:
        return Version(found.group(1))
    except InvalidVersion:
        return None


def _pipx_installs_with_uv() -> bool:
    """Whether pipx would install with the uv on PATH: as pipx itself asks,
    only one that runs and says it is new enough."""
    uv = shutil.which("uv")
    if uv is None:
        return False
    try:
        said = subprocess.run(
            [uv, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    version = _uv_version(said.stdout)
    return said.returncode == 0 and version is not None and version >= UV_AT_LEAST


def _left_out(why: str) -> NoReturn:
    """A skip. Not on GitHub's runners, which have all the test needs:
    there it must run, on each OS, and a runner it can't run on is a
    failure to look into, not a test quietly left out."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        pytest.fail(f"{why} on this runner; the hint can't be checked against it")
    pytest.skip(f"{why} here (CI runs this on every OS)")


def _pipx() -> tuple[str, tuple[int, ...]]:
    """The pipx to run and its release, unless the test is left out for
    having no pipx, or one too old for it."""
    pipx = shutil.which("pipx")
    if pipx is None:
        _left_out("pipx is not on PATH")
    said = subprocess.run(
        [pipx, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    ).stdout.strip()
    release = _pipx_version(said)
    if release < PIPX_AT_LEAST:
        wanted = ".".join(map(str, PIPX_AT_LEAST))
        _left_out(f"pipx {said} is older than {wanted}, the first this test can run offline with")
    return pipx, release


def _a_newer_pip_for(release: tuple[int, ...], folder: Path) -> list[str]:
    """What `pipx install` is given so that its own pip is new enough with
    nothing fetched: the pip wheel that was downloaded before the tests, in
    `folder`. Nothing where none was downloaded, which a pipx that takes the
    pip its Python comes with can do without, and so can one that installs
    with uv (it does with a uv on PATH that runs and is new enough), which
    has no pip of its own."""
    downloaded = os.environ.get(PIP_WHEELS, "")
    wheels = sorted(Path(downloaded).glob("pip-*.whl")) if downloaded else []
    if not wheels:
        if release >= PIPX_WANTS_A_NEWER_PIP_FROM and not _pipx_installs_with_uv():
            _left_out(
                "pipx wants a newer pip than Python comes with, "
                f"and {PIP_WHEELS} names no folder with a pip wheel in it"
            )
        return []
    # pipx takes the wheel only from where no other account can change it,
    # which a folder made under a umask of 002 is not: a copy that is.
    folder.mkdir(mode=0o700)
    for wheel in wheels:
        copy = folder / wheel.name
        shutil.copyfile(wheel, copy)
        copy.chmod(0o644)
    # With forward slashes, and quoted: pipx splits these words as a POSIX
    # shell does, on Windows too (there without backslash escapes).
    return [f"--pip-args=--find-links={shlex.quote(folder.as_posix())}"]


@pytest.mark.parametrize(
    ("said", "new_enough"),
    [("1.13.0", True), ("1.19.2", True), ("2.0.0", True), ("1.12.9", False), ("1.8.0", False)],
)
def test_a_pipx_too_old_for_the_test_is_told_from_one_that_is_not(
    said: str, new_enough: bool
) -> None:
    assert (_pipx_version(said) >= PIPX_AT_LEAST) is new_enough


@pytest.mark.parametrize(
    ("said", "wants_one"),
    [("1.19.3", True), ("1.21.5", True), ("2.0.0", True), ("1.19.2", False), ("1.13.0", False)],
)
def test_a_pipx_that_wants_a_newer_pip_is_told_from_one_that_does_not(
    said: str, wants_one: bool
) -> None:
    assert (_pipx_version(said) >= PIPX_WANTS_A_NEWER_PIP_FROM) is wants_one


@pytest.mark.skipif(
    os.name != "posix", reason="Windows has no umask, and pipx checks nothing there"
)
def test_the_pip_wheel_is_handed_to_pipx_from_a_folder_only_this_account_can_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a umask of 002 a downloaded wheel, and a folder made for it,
    are the group's to change, and pipx then passes the wheel over without
    a word and fails for want of a newer pip."""
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    (downloaded / "pip-26.3-py3-none-any.whl").write_bytes(b"a wheel")
    monkeypatch.setenv(PIP_WHEELS, str(downloaded))
    before = os.umask(0o002)
    try:
        words = _a_newer_pip_for(PIPX_WANTS_A_NEWER_PIP_FROM, tmp_path / "p")
    finally:
        os.umask(before)

    assert words == [f"--pip-args=--find-links={shlex.quote((tmp_path / 'p').as_posix())}"]
    [copy] = (tmp_path / "p").iterdir()
    assert copy.read_bytes() == b"a wheel"
    for path in (tmp_path / "p", copy):
        assert path.stat().st_mode & 0o022 == 0, path


@pytest.mark.parametrize("on_a_runner", [True, False])
def test_a_pipx_that_wants_a_newer_pip_and_is_given_none_is_left_out_not_run(
    on_a_runner: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run all the same, it fails on pipx's own message about its pip,
    which says nothing of the folder this test reads. On a runner that is
    a failure that names the folder; elsewhere a skip that does."""
    monkeypatch.delenv(PIP_WHEELS, raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    if on_a_runner:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
    else:
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    outcome = pytest.fail.Exception if on_a_runner else pytest.skip.Exception

    with pytest.raises(outcome, match=PIP_WHEELS):
        _a_newer_pip_for(PIPX_WANTS_A_NEWER_PIP_FROM, tmp_path / "p")

    assert _a_newer_pip_for((1, 19, 2), tmp_path / "p") == []


@pytest.mark.parametrize(
    ("said", "new_enough"),
    [
        ("uv 0.9.17", True),
        ("uv 0.12.5 (210d1f678 2026-08-14 x86_64-pc-windows-msvc)", True),
        ("uv 1.0.0", True),
        ("uv 0.9.16", False),
        ("uv 0.9.17rc1", False),
        ("uv 0.5.31 (Homebrew 2024-12-01)", False),
        ("uv not-a-version", False),
        ("", False),
    ],
)
def test_a_uv_pipx_installs_with_is_told_from_one_it_passes_over(
    said: str, new_enough: bool
) -> None:
    version = _uv_version(said)
    assert (version is not None and version >= UV_AT_LEAST) is new_enough


@pytest.mark.parametrize(
    ("answer", "installs_with_uv"),
    [
        (subprocess.CompletedProcess(["uv"], 0, "uv 0.9.17\n", ""), True),
        (subprocess.CompletedProcess(["uv"], 0, "uv 0.9.16\n", ""), False),
        (subprocess.CompletedProcess(["uv"], 2, "", "error"), False),
        (OSError("Exec format error"), False),
    ],
)
def test_a_uv_pipx_passes_over_is_no_uv_to_the_test(
    answer: subprocess.CompletedProcess[str] | OSError,
    installs_with_uv: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With an old uv on PATH, or one that doesn't run, pipx installs with
    pip and, given no wheel, fails on its own message. So the test is left
    out naming the folder, as with no uv at all."""
    monkeypatch.delenv(PIP_WHEELS, raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: "uv" if name == "uv" else None)

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        if isinstance(answer, OSError):
            raise answer
        return answer

    monkeypatch.setattr(subprocess, "run", run)

    if installs_with_uv:
        assert _a_newer_pip_for(PIPX_WANTS_A_NEWER_PIP_FROM, tmp_path / "p") == []
    else:
        with pytest.raises(pytest.skip.Exception, match=PIP_WHEELS):
            _a_newer_pip_for(PIPX_WANTS_A_NEWER_PIP_FROM, tmp_path / "p")


def test_the_wheel_folder_reaches_pipx_as_one_word_whatever_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pipx splits --pip-args as a POSIX shell does, so a folder with a
    quote or a space in its name must come out of that whole."""
    downloaded = tmp_path / "downloaded"
    downloaded.mkdir()
    (downloaded / "pip-26.3-py3-none-any.whl").write_bytes(b"a wheel")
    monkeypatch.setenv(PIP_WHEELS, str(downloaded))
    folder = tmp_path / "o'brien pip"

    [words] = _a_newer_pip_for(PIPX_WANTS_A_NEWER_PIP_FROM, folder)

    # As pipx's `_split_pip_args` (main.py) splits it.
    lexer = shlex.shlex(words.removeprefix("--pip-args="), posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if os.name == "nt":
        lexer.escape = ""
    assert list(lexer) == [f"--find-links={folder.as_posix()}"]


def _normal(name: str) -> str:
    """A package's name as pip and pipx compare it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _hints_packages(words: list[str]) -> dict[str, str]:
    """Each package the hint names, with the version a wheel of it needs to
    be the one asked for (`name==1.2`) or enough (`name>=1.2`)."""
    packages = {}
    for requirement in words[words.index(SHIM) + 1 :]:
        named = re.fullmatch(r"([A-Za-z0-9._-]+)(?:==|>=)([0-9.]+)", requirement)
        assert named is not None, requirement
        packages[named.group(1)] = named.group(2)
    return packages


def test_pipx_runs_the_hint_and_keeps_what_the_shim_was_installed_from(tmp_path: Path) -> None:
    """The hint as pipx itself takes it, with nothing fetched: wheels made
    here stand in for the shim and for each package the hint names, under
    their real names, and pipx is pointed at them alone.

    The shim is installed from a file (pipx records a Git revision the same
    way), with a driver of another version already added to it. After the
    hint the environment has the packages the hint names at the versions it
    names, the shim is as it was installed, and pipx's record of what the
    shim was installed from (`package_or_url`) is still that file. The
    test above runs pip, which can't show that record, or that pipx leaves
    a package it already has alone unless it is given --force."""
    pipx, release = _pipx()
    words = shlex.split(COMPUTER_USE_INSTALL)
    assert words[0] == "pipx"
    packages = _hints_packages(words)
    assert DRIVER in packages and packages[DRIVER] != OTHER_DRIVER_VERSION
    # Short names: the environment's paths sit under these, and Windows
    # paths have a limit.
    shim = _wheel(
        tmp_path / "s",
        SHIM,
        version="0.1.0",
        requires=f"{DRIVER}=={packages[DRIVER]}",
        extra="computer-use",
        script="autogpt-shim",
    )
    wheels = tmp_path / "w"
    for name, version in packages.items():
        _wheel(wheels, name, version=version)
    _wheel(wheels, DRIVER, version=OTHER_DRIVER_VERSION)
    settings = {
        "PIPX_HOME": str(tmp_path / "h"),
        "PIPX_BIN_DIR": str(tmp_path / "b"),
        "PIPX_MAN_DIR": str(tmp_path / "m"),
        # pipx's own pip is the one its Python comes with, not the index's.
        "PIPX_DISABLE_SHARED_LIBS_AUTO_UPGRADE": "1",
        # Only the wheels made above, whichever of pip and uv this pipx
        # installs with (it takes uv when uv is on PATH, and uv reads none
        # of pip's settings).
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(wheels),
        "UV_NO_INDEX": "1",
        "UV_FIND_LINKS": str(wheels),
        "UV_OFFLINE": "1",
        "UV_NO_CONFIG": "1",
        "UV_CACHE_DIR": str(tmp_path / "c"),
    }

    def recorded() -> dict:
        listed = _run(pipx, "list", "--json", **settings)
        assert listed.returncode == 0, listed.stdout + listed.stderr
        return json.loads(listed.stdout)["venvs"][SHIM]["metadata"]

    def added_to_it(metadata: dict) -> dict[str, str]:
        return {
            _normal(name): package["package_version"]
            for name, package in metadata["injected_packages"].items()
        }

    def installed_in_it() -> dict[str, str]:
        """What the shim's environment holds, as its own Python sees it."""
        [python] = [
            path
            for path in (tmp_path / "h" / "venvs" / SHIM).glob("*/python*")
            if path.name in ("python", "python.exe")
        ]
        listed = _run(
            str(python),
            "-c",
            "import importlib.metadata as m, json;"
            "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))",
        )
        assert listed.returncode == 0, listed.stdout + listed.stderr
        return {_normal(name): version for name, version in json.loads(listed.stdout).items()}

    # Short, as the names above are.
    newer_pip = _a_newer_pip_for(release, tmp_path / "p")
    installed = _run(pipx, "install", "--python", sys.executable, *newer_pip, str(shim), **settings)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    source = recorded()["main_package"]["package_or_url"]
    assert os.path.samefile(source, shim)
    older = _run(pipx, "inject", SHIM, f"{DRIVER}=={OTHER_DRIVER_VERSION}", **settings)
    assert older.returncode == 0, older.stdout + older.stderr
    assert added_to_it(recorded()) == {DRIVER: OTHER_DRIVER_VERSION}
    assert installed_in_it()[DRIVER] == OTHER_DRIVER_VERSION
    module = next((tmp_path / "h").rglob("autogpt_local_executor/__init__.py"))
    untouched = module.read_text(encoding="utf-8") + "# untouched\n"
    module.write_text(untouched, encoding="utf-8")

    added = _run(pipx, *words[1:], **settings)

    assert added.returncode == 0, added.stdout + added.stderr
    after = recorded()
    # The packages the hint names, at its versions: the driver that was
    # there is replaced, in the environment and in pipx's record of it.
    wanted = {_normal(name): version for name, version in packages.items()}
    assert added_to_it(after) == wanted
    in_it = installed_in_it()
    assert {name: in_it.get(name) for name in wanted} == wanted
    # The shim is the one that was installed, from where it was installed.
    assert after["main_package"]["package_or_url"] == source
    assert after["main_package"]["package_version"] == "0.1.0"
    assert in_it[SHIM] == "0.1.0"
    assert module.read_text(encoding="utf-8") == untouched


# ── The docs ─────────────────────────────────────────────────────────────────

_HEADING = re.compile(r"^#{1,6} +(.*)$")
# What names a revision after the repository: a placeholder for one
# (`@<revision>`, `@v<version>`), a commit (7 to 40 hex digits) or a release
# tag (`@v1.2.3`, `@0.4.0`). A name (`@main`) is a branch, which moves.
_REVISION = re.compile(r"(\.git)?@(v?<[^>\s]+>|[0-9a-f]{7,40}(?![\w./-])|v?\d+(\.\d+)+(?![\w/-]))")


def _unpinned_installs(text: str) -> list[tuple[str, str]]:
    """Each line that installs the shim from its repository without naming
    a revision, with the heading it is under."""
    found: list[tuple[str, str]] = []
    heading = ""
    for line in text.splitlines():
        if title := _HEADING.match(line):
            heading = title.group(1)
        if "pipx install" not in line or REPOSITORY not in line:
            continue
        after = line.split(REPOSITORY, 1)[1]
        if not _REVISION.match(after):
            found.append((heading, line.strip()))
    return found


@pytest.mark.parametrize(
    "document",
    [
        "README.md",
        "packaging/README.md",
        *sorted(f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md")),
    ],
)
def test_the_docs_install_a_named_revision_except_for_development(document: str) -> None:
    """The README's first command was the unpinned one. A person follows
    the README, and their deployment's platform may speak another protocol
    than the default branch's head."""
    for heading, line in _unpinned_installs((ROOT / document).read_text(encoding="utf-8")):
        assert "development" in heading.lower(), (document, heading, line)


def test_the_check_tells_a_pinned_install_from_an_unpinned_one() -> None:
    text = (
        "## Install\n"
        f"pipx install git+https://{REPOSITORY}.git@0123abc\n"
        f"pipx install git+https://{REPOSITORY}.git@0123456789abcdef0123456789abcdef01234567\n"
        f'pipx install "git+https://{REPOSITORY}.git@<revision>"\n'
        f'pipx install "git+https://{REPOSITORY}.git@v<version>"\n'
        f"pipx install git+https://{REPOSITORY}.git@v1.2.3\n"
        f"pipx install git+https://{REPOSITORY}@0.4.0\n"
        f"pipx install git+https://{REPOSITORY}.git\n"
        "### For development\n"
        f"pipx install git+https://{REPOSITORY}.git\n"
    )

    assert _unpinned_installs(text) == [
        ("Install", f"pipx install git+https://{REPOSITORY}.git"),
        ("For development", f"pipx install git+https://{REPOSITORY}.git"),
    ]


@pytest.mark.parametrize("moving", ["main", "master", "dev", "HEAD", "feat/cua-driver", "latest"])
def test_a_branchs_name_is_no_revision(moving: str) -> None:
    """`@main` passed for a pin: anything after the `@` did. A branch moves,
    so an install that names one gets whatever is at its head that day, as
    the unpinned install does."""
    line = f"pipx install git+https://{REPOSITORY}.git@{moving}"

    assert _unpinned_installs(f"## Install\n{line}\n") == [("Install", line)]


def test_the_readme_sends_a_person_to_their_deployments_setup_card() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    install = readme[readme.index("## Install") : readme.index("### Which platform")]

    assert "setup card" in install
    assert f"{REPOSITORY}.git@<revision>" in install
    assert "### For development" in install


def test_computer_use_md_adds_computer_use_the_way_the_shim_says() -> None:
    document = (ROOT / "docs" / "COMPUTER_USE.md").read_text(encoding="utf-8")
    # The commands it gives to run: the lines of its fenced blocks.
    commands = [
        line.strip()
        for block in document.split("```")[1::2]
        for line in block.splitlines()[1:]
        if line.strip()
    ]

    assert driver.computer_use_install("linux") in commands
    assert driver.computer_use_install("darwin") in commands
    assert "pipx install --force" not in document
    # It says why not to name the extra, and doesn't give that to run.
    assert "runpip" in document
    assert not [command for command in commands if "runpip" in command]
