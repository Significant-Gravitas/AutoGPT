"""The release workflow, the build it runs and the script that attaches
the builds stay in step.

A release puts programs on people's computers, so what the workflows may
do, and in which order, is held here: a change to one of them that drops a
check, widens a permission or lets something unpinned into a build fails a
test and is seen in review.

The release workflow can't be run before it is on the default branch, so
its parts are run here: the first job's check of the tag, and the script
that attaches the builds, each with a stand-in for `gh`.

The builds themselves are proven where they are made: every change to the
companion builds each download and runs it
(.github/workflows/local-executor-standalone.yml, scripts/check_standalone.py).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from autogpt_local_executor.computer_use import driver

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT.parent / ".github" / "workflows"
RELEASE = "local-executor-release.yml"
STANDALONE = "local-executor-standalone.yml"
CI = "local-executor-ci.yml"
PINS = ROOT / "packaging" / "standalone"


def _workflow(name: str) -> str:
    """A workflow's text. It lives in the repository around the package,
    which a copy of local_executor/ alone doesn't have: only then is there
    nothing to check. In the repository, a workflow that isn't under its
    name is a break these tests are for."""
    if not WORKFLOWS.is_dir():
        pytest.skip("this copy of the package has no repository around it")
    workflow = WORKFLOWS / name
    if not workflow.is_file():
        pytest.fail(f"{name} is gone or renamed, and the other workflows call it by that name")
    return workflow.read_text(encoding="utf-8")


def _job(workflow: str, name: str) -> str:
    """One job's lines, from its key to the next job's."""
    found = re.search(rf"^  {re.escape(name)}:\n(?:(?:    .*)?\n)+", workflow, re.MULTILINE)
    assert found, f"no job named {name}"
    return found.group(0)


def _build_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_standalone", ROOT / "scripts" / "build_standalone.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── What starts the workflow, and what it may do ─────────────────────────────


def _jobs(workflow: str) -> list[str]:
    return re.findall(r"^  ([\w-]+):\n", workflow[workflow.index("\njobs:\n") :], re.MULTILINE)


def _needs(job: str) -> list[str]:
    needs = re.search(r"^    needs: (.+)$", job, re.MULTILINE)
    return re.findall(r"[\w-]+", needs.group(1)) if needs else []


def _step_script(job: str, step: str) -> str:
    """The script of the step named `step`, as bash is given it."""
    found = re.search(
        rf"^      - name: {re.escape(step)}\n(?:        .*\n|\n)*?        run: \|\n((?:          .*\n|\n)+)",
        job,
        re.MULTILINE,
    )
    assert found, f"no step named {step!r} with a script"
    return "".join(line[10:] if line.strip() else "\n" for line in found.group(1).splitlines(True))


def test_only_the_job_that_attaches_can_write_to_the_repository() -> None:
    """Attaching a file to a release takes `contents: write`. The jobs that
    build run PyInstaller and the programs it made, and the jobs that
    install run a download, so none of them may hold it, however the
    permission is spelled, and no job proves itself to another service."""
    release = _workflow(RELEASE)
    standalone = _workflow(STANDALONE)

    attach = _job(release, "attach")
    assert re.search(r"^      contents: write\b", attach, re.MULTILINE)
    assert len(re.findall(r"^\s*contents\s*:\s*write", release, re.MULTILINE)) == 1
    # The one scope any job may write with, whatever the scope is called.
    assert re.findall(r"^\s*([\w-]+)\s*:\s*write\b", release, re.MULTILINE) == ["contents"]
    for workflow in (release, standalone):
        top_level = re.search(r"^permissions:\n((?:  .*\n)+)", workflow, re.MULTILINE)
        assert top_level and top_level.group(1).split() == ["contents:", "read"]
        assert not re.search(r"^\s*id-token\s*:", workflow, re.MULTILINE)
        # Scope by scope, on the lines under it: `permissions: write-all`
        # (or read-all) grants every scope and names none.
        assert not re.search(r"^\s*permissions\s*:[ \t]*[^\s#]", workflow, re.MULTILINE)
    assert ": write" not in standalone
    assert "secrets" not in release + standalone
    # The job that may write neither unpacks an archive nor runs one.
    for runs in ("check_standalone", "prove_install_script", "tar ", "unzip", "autogpt-shim --"):
        assert runs not in attach, runs


def test_it_starts_for_every_published_release_and_works_for_a_platform_release_alone() -> None:
    """This repository publishes other releases too. For one whose tag is
    not a platform release's the first job is skipped, and every other job
    with it: each needs it, and has no condition of its own that could
    run it all the same. A skipped run is not a failed one."""
    release = _workflow(RELEASE)

    assert re.search(r"^on:\n  release:\n    types: \[published\]\n", release, re.MULTILINE)
    # Exactly this: an added `|| true` would run it for every release.
    assert re.search(
        r"^    if: github\.event_name == 'workflow_dispatch' \|\| "
        r"startsWith\(github\.event\.release\.tag_name, 'autogpt-platform-'\)$",
        _job(release, "check"),
        re.MULTILINE,
    )
    assert _jobs(release) == ["check", "build", "attach", "install"]
    for name in ("build", "attach", "install"):
        job = _job(release, name)
        assert "check" in _needs(job), name
        assert not re.search(r"^    if:", job, re.MULTILINE), name
    # In this order: built, attached, and only then installed from.
    assert "build" in _needs(_job(release, "attach"))
    assert "attach" in _needs(_job(release, "install"))


def test_a_run_by_hand_takes_the_tag_of_a_release() -> None:
    """For a release whose build failed and needed a fix: it builds from
    the ref it is run on and attaches to the release that is named. The
    tag reaches the scripts through the environment, never as text put
    into one."""
    release = _workflow(RELEASE)

    assert re.search(
        r"^  workflow_dispatch:\n    inputs:\n      tag:\n(?:        .*\n)*?        required: true\n",
        release,
        re.MULTILINE,
    )
    tag = "${{ github.event.release.tag_name || inputs.tag }}"
    assert release.count("inputs.") == 2
    assert f"  group: local-executor-release-{tag}\n" in release
    assert f"          TAG: {tag}\n" in _job(release, "check")
    for job in ("build", "attach", "install"):
        text = _job(release, job)
        assert "needs.check.outputs.tag" in text, job
        assert "github.event.release" not in text and "inputs." not in text, job
    for script in re.findall(
        r"^        run: (?:\|\n(?:          .*\n|\n)+|.+\n)", release, re.MULTILINE
    ):
        assert "${{" not in script, script


posix = pytest.mark.skipif(sys.platform == "win32", reason="the step is a bash script")


@posix
@pytest.mark.parametrize(
    ("tag", "released", "why"),
    [
        ("autogpt-platform-beta-v0.12.2", True, None),
        # Another release of this repository, and another product's tag.
        ("preview-seed-fixture", True, "is not a platform release's tag"),
        ("local-executor-v1.0.0", True, "is not a platform release's tag"),
        ("v0.12.2", True, "is not a platform release's tag"),
        ("", True, "is not a plain tag name"),
        # It is recorded in each build, and goes into an address.
        ("autogpt-platform-beta-v1 && id", True, "is not a plain tag name"),
        ("autogpt-platform-../../x", True, "is not a plain tag name"),
        ("autogpt-platform-$(id)", True, "is not a plain tag name"),
        # A second line would be a second line of the job's output.
        ("autogpt-platform-beta-v0.12.2\nother=1", True, "is not a plain tag name"),
        ("autogpt-platform-beta-v0.0.0", False, "has no published release"),
        # The Windows app takes its version from the tag, and is offered to
        # an installed app by that number alone.
        ("autogpt-platform-beta-v0.12", True, "gives no version for the Windows app"),
        ("autogpt-platform-beta-v0.12.2-rc1", True, "gives no version for the Windows app"),
        ("autogpt-platform-beta-v0.12.02", True, "gives no version for the Windows app"),
        ("autogpt-platform-beta-0.12.2", True, "gives no version for the Windows app"),
        ("autogpt-platform-nightly", True, "gives no version for the Windows app"),
        ("autogpt-platform-v1.0.0", True, None),
    ],
)
def test_the_tag_is_held_to_a_platform_release_that_exists(
    tmp_path: Path, tag: str, released: bool, why: str | None
) -> None:
    """The first job's step, run as bash runs it, with a stand-in for gh."""
    if shutil.which("bash") is None:
        pytest.skip("this computer has no bash")
    script = _step_script(
        _job(_workflow(RELEASE), "check"),
        "Check the tag is a platform release's, and that the release exists",
    )
    stand_ins = tmp_path / "stand-ins"
    stand_ins.mkdir()
    asked = tmp_path / "asked"
    gh = stand_ins / "gh"
    gh.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {asked}\n"
        + ('echo "$3"\n' if released else "echo 'release not found' >&2\nexit 1\n"),
        encoding="utf-8",
    )
    gh.chmod(0o755)
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")

    ran = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        env={
            "PATH": f"{stand_ins}{os.pathsep}/usr/bin{os.pathsep}/bin",
            "TAG": tag,
            "GITHUB_REPOSITORY": "an-owner/a-repository",
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    if why is None:
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert output.read_text(encoding="utf-8") == f"value={tag}\n"
        assert asked.read_text(encoding="utf-8") == (
            f"release view {tag} --repo an-owner/a-repository --json tagName --jq .tagName\n"
        )
    else:
        assert ran.returncode == 1, ran.stdout + ran.stderr
        assert "::error::" in ran.stdout and why in ran.stdout
        assert output.read_text(encoding="utf-8") == ""
        # Nothing is asked of GitHub about a tag that is no platform release's.
        assert asked.exists() == (why == "has no published release")


def test_the_downloads_have_no_gate_and_no_tag_of_their_own() -> None:
    """They go out with the platform's release, which whoever publishes it
    already deploys production with. So there is no environment to approve
    them in, no tag that publishes them, and nothing that makes or changes
    a release: the workflow reads one, and attaches files to it."""
    release = _workflow(RELEASE)
    attach = (ROOT / "scripts" / "attach_release_downloads.py").read_text(encoding="utf-8")

    for gone in (
        "environment:",
        "local-executor-v",
        "  push:",
        "tags:",
        "compare/",
        "required_reviewers",
        "--prerelease",
        "--latest",
        "--verify-tag",
    ):
        assert gone not in release, gone
    assert re.findall(r"\bgh (\w+ \w+)", release) == ["release view"]
    assert "gh api" not in release
    # The script's three commands, in the order it defines them: it reads
    # which files a release has, attaches files, and fetches the Windows
    # app's files from a release that keeps them.
    assert re.findall(r'"release",\s*"(\w+)"', attach) == ["view", "upload", "download"]
    for changes in ("--notes", "--title", "--latest", "--draft", "--prerelease", "--target"):
        assert changes not in attach, changes
    assert re.search(r"^cache-mode: none$", release, re.MULTILINE)


@pytest.mark.parametrize("name", [RELEASE, STANDALONE, CI])
def test_every_action_is_pinned_to_a_commit(name: str) -> None:
    """By its full ID, which a tag moved afterwards can't change. A
    workflow of this repository is called at the commit that is running."""
    used = re.findall(r"^\s*(?:- )?uses: (\S+)", _workflow(name), re.MULTILINE)

    assert used
    for action in used:
        assert action.startswith("$/.github/workflows/") or re.fullmatch(
            r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", action
        ), action


def test_the_install_is_proved_from_the_release_on_each_os() -> None:
    """A pull request can't prove the download from GitHub, which needs a
    release. Once the downloads are attached, the setup card's command
    installs them by the release's tag, on each OS a build is proved on."""
    release = _workflow(RELEASE)
    install = _job(release, "install")
    ci = _job(_workflow(CI), "install-script")

    assert "        runner: [ubuntu-24.04, macos-15, windows-2025]\n" in install
    assert sorted(re.findall(r"^          - runner: (\S+)$", ci, re.MULTILINE)) == sorted(
        ["ubuntu-24.04", "macos-15", "windows-2025"]
    )
    assert (
        '        run: python scripts/prove_install_script.py --release "$TAG" '
        '--sandbox "$RUNNER_TEMP/prove"\n'
    ) in install
    assert "          TAG: ${{ needs.check.outputs.tag }}\n" in install
    assert "contents: write" not in install
    # CI's own jobs depend on no release: none of them names one.
    assert "--release" not in _workflow(CI)
    assert "pinned" not in _workflow(CI)


# ── What goes into a build ───────────────────────────────────────────────────


def test_ci_and_the_release_run_the_same_build() -> None:
    """One workflow builds, and both call it: what a pull request proved is
    what a release builds. `$/` is this repository at the commit that is
    running, so a release runs the build of its own commit."""
    uses = f"    uses: $/.github/workflows/{STANDALONE}\n"
    ci = _workflow(CI)

    assert uses in _job(_workflow(RELEASE), "build")
    assert uses in _job(ci, "standalone")
    assert re.search(r"^on:\n  workflow_call:", _workflow(STANDALONE), re.MULTILINE)
    # A change to the build's workflow runs CI, under both of its triggers.
    assert ci.count(f'      - ".github/workflows/{STANDALONE}"') == 2


def test_a_build_is_made_for_every_target_the_script_knows() -> None:
    standalone = _workflow(STANDALONE)
    targets = sorted(_build_script().TARGETS)

    assert sorted(re.findall(r"^          - target: (\S+)$", standalone, re.MULTILINE)) == targets
    assert len(re.findall(r"^            runner: \S+$", standalone, re.MULTILINE)) == len(targets)


def test_the_build_installs_only_what_is_pinned_by_hash() -> None:
    """uv, and through it everything in the build: each at one version,
    each file checked against a hash, wheels only, and the package built
    with the pinned backend and not a newer one fetched for it."""
    build = _job(_workflow(STANDALONE), "build")
    script = (ROOT / "scripts" / "build_standalone.py").read_text(encoding="utf-8")
    tools = (PINS / "tools.txt").read_text(encoding="utf-8")

    assert build.count("pip install") == 1
    assert "pip install --require-hashes -r packaging/standalone/tools.txt" in build
    assert re.search(r"^uv==\S+ \\\n    --hash=sha256:", tools, re.MULTILINE)
    for option in ('"--require-hashes"', '"--only-binary"', '"--no-build-isolation"'):
        assert option in script
    # The driver's wheel as well, into a folder of its own.
    assert script.count('"--require-hashes"') == 2
    assert 'STANDALONE / "driver.txt"' in script
    # A Python uv downloads and checks, and no uv.toml of the machine's.
    assert script.count('"--no-config"') == 4
    assert '"--managed-python"' in script
    assert "cache:" not in build


@pytest.mark.parametrize(("pins", "at_least"), [("requirements.txt", 20), ("driver.txt", 1)])
def test_every_package_in_the_build_has_a_hash(pins: str, at_least: int) -> None:
    locked = (PINS / pins).read_text(encoding="utf-8")

    packages = re.findall(r"^[A-Za-z0-9._-]+==\S+.*\\$", locked, re.MULTILINE)
    hashed = re.findall(r"^[A-Za-z0-9._-]+==.*\\\n    --hash=sha256:", locked, re.MULTILINE)
    assert len(packages) >= at_least
    assert len(hashed) == len(packages)
    # Nothing named without a version, which --require-hashes would refuse
    # only when the build runs.
    for line in locked.splitlines():
        if line and not line.startswith(("#", " ")):
            assert re.match(r"^[A-Za-z0-9._-]+==\S+", line), line


def _pinned(pins: str = "requirements.txt") -> dict[str, str]:
    """Each package a pins file names, lower-cased, with its version."""
    locked = (PINS / pins).read_text(encoding="utf-8")
    return {
        name.lower(): version
        for name, version in re.findall(r"^([A-Za-z0-9._-]+)==(\S+)", locked, re.MULTILINE)
    }


def _locked_names() -> set[str]:
    return set(_pinned())


def test_the_build_holds_what_the_package_needs() -> None:
    """requirements.txt is resolved from pyproject.toml. A requirement added
    there and not here would be missing from the download, and found by a
    person, since the package is installed into the build without its
    requirements.

    By name only. Which of them a target gets is their markers' business,
    and each target's build is run (scripts/check_standalone.py)."""
    with (ROOT / "pyproject.toml").open("rb") as file:
        requirements = tomllib.load(file)["project"]["dependencies"]

    for requirement in requirements:
        name = re.match(r"[A-Za-z0-9._-]+", requirement)
        assert name and name.group(0).lower() in _locked_names(), requirement


def test_the_builds_notices_hold_the_licence_of_what_makes_the_programs(tmp_path: Path) -> None:
    """PyInstaller's bootloader is the start of every program it writes,
    and nothing the shim imports names PyInstaller, so its licence text
    was not among the notices. It is collected by name, and alone: what
    PyInstaller needs to run is no part of a build."""
    build = _build_script()
    assert build.BUILD_TOOLS == ("pyinstaller",)
    assert "pyinstaller" in _locked_names(), "the build pins it"

    # The environment's own report, with a package this environment holds
    # standing in for the build tool: its text, and none of what it needs.
    answer = subprocess.run(
        [sys.executable, "-I", "-c", build._DESCRIBE, "only:pytest"],
        check=True,
        capture_output=True,
        text=True,
    )
    licences = json.loads(answer.stdout)["licences"]
    packages = {name.rsplit("-", 1)[0] for name in licences}
    assert "pytest" in packages and not packages & {"pluggy", "iniconfig"}
    (texts,) = (files for name, files in licences.items() if name.startswith("pytest-"))
    assert texts and all(Path(text).is_file() for text in texts)

    # One that isn't there stops the build, where it would be left out.
    missing = subprocess.run(
        [sys.executable, "-I", "-c", build._DESCRIBE, "only:no-such-build-tool"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode != 0 and "PackageNotFoundError" in missing.stderr


def test_the_build_asks_for_the_build_tools_licence_on_every_os(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = _build_script()
    asked: list[list[str]] = []

    def run(command: list[str], **_options: object) -> subprocess.CompletedProcess[str]:
        asked.append(command)
        return subprocess.CompletedProcess(command, 0, '{"version": "0", "licences": {}}', "")

    monkeypatch.setattr(build.subprocess, "run", run)
    for system, target in (
        ("linux", "linux-x86_64"),
        ("darwin", "macos-x86_64"),
        ("win32", "windows-x86_64"),
        ("darwin", "macos-arm64"),
    ):
        monkeypatch.setattr(build.sys, "platform", system)
        build.describe(Path("python"), target)

    assert [command[-1] for command in asked] == ["only:pyinstaller"] * 4
    assert "velopack" in asked[2] and "only:velopack" not in asked[2]
    # A Mac's build that is also made into the app holds it as well, and
    # no other Mac's does.
    assert "velopack" in asked[3] and "velopack" not in asked[1]


def test_the_macos_build_holds_the_frameworks_computer_use_calls() -> None:
    """A standalone build can't have packages added to it later, so the
    macOS one brings what the computer-use extra lists for macOS."""
    asked_for = (PINS / "requirements.in").read_text(encoding="utf-8")

    for package in driver.COMPUTER_USE_PACKAGES_MACOS:
        assert f"{package}; sys_platform == 'darwin'\n" in asked_for
    names = [package.split(">=")[0] for package in driver.COMPUTER_USE_PACKAGES_MACOS]
    assert list(_build_script().MACOS_FRAMEWORKS) == names
    assert {name.lower() for name in names} <= _locked_names()


# ── Computer use's driver ────────────────────────────────────────────────────


def test_the_download_carries_the_driver_the_package_pins() -> None:
    """A standalone build can't have packages added to it later, so it
    comes with computer use's driver: the version the computer-use extra
    pins and the bridge is reviewed against, by hash, for every platform
    the driver has a wheel for."""
    assert [f"cua-driver=={version}" for version in _pinned("driver.txt").values()] == list(
        driver.COMPUTER_USE_PACKAGES
    )
    assert f"\n{driver.COMPUTER_USE_PACKAGES[0]}\n" in (PINS / "driver.in").read_text(
        encoding="utf-8"
    )
    locked = (PINS / "driver.txt").read_text(encoding="utf-8")
    hashes = re.findall(r"--hash=sha256:[0-9a-f]{64}", locked)
    assert len(hashes) >= 5


def test_the_drivers_python_package_stays_out_of_the_build() -> None:
    """The wheel is half a library for Python programs that load the driver
    into their own process. The shim starts the driver's program and never
    imports the package, so the build's environment doesn't hold it, and
    PyInstaller is told to leave it out should it ever."""
    assert "cua-driver" not in _locked_names()
    spec = (PINS / "autogpt-shim.spec").read_text(encoding="utf-8")
    assert re.search(r"excludes=\[[^\]]*\"cua_driver\"", spec)
    package = ROOT / "autogpt_local_executor"
    importing = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if re.search(
            r"^\s*(import|from) cua_driver\b", path.read_text(encoding="utf-8"), re.MULTILINE
        )
    ]
    assert importing == []


def _unpacked_wheel(folder: Path, programs: dict[str, bytes]) -> Path:
    """A folder as `uv pip install --target` leaves the driver's wheel."""
    package = folder / "cua_driver"
    (package / "bin").mkdir(parents=True)
    for name, data in programs.items():
        (package / "bin" / name).write_bytes(data)
    (package / "__init__.py").write_text("raise ImportError\n", encoding="utf-8")
    (package / "libcua_driver_sdk.so").write_bytes(b"\x7fELF a library the shim never loads")
    (folder / "cua_driver-9.8.7.dist-info").mkdir()
    return folder


def test_only_the_drivers_programs_go_into_the_build(tmp_path: Path) -> None:
    build = _build_script()
    unpacked = _unpacked_wheel(
        tmp_path / "wheel", {"cua-driver.exe": b"MZ driver", "cua-driver-uia.exe": b"MZ helper"}
    )
    folder = tmp_path / "autogpt-shim"
    (folder / "_internal").mkdir(parents=True)

    wheel, programs = build.add_driver(folder, unpacked, "windows-x86_64")

    assert wheel == "cua-driver-9.8.7"
    held = folder / build.DRIVER_FOLDER
    assert sorted(programs) == [held / "cua-driver-uia.exe", held / "cua-driver.exe"]
    assert (held / "cua-driver.exe").read_bytes() == b"MZ driver"
    assert (held / "cua-driver-uia.exe").read_bytes() == b"MZ helper"
    everything = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*"))
    assert everything == [
        "_internal",
        "_internal/cua_driver",
        "_internal/cua_driver/bin",
        "_internal/cua_driver/bin/cua-driver-uia.exe",
        "_internal/cua_driver/bin/cua-driver.exe",
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no execute bit")
def test_the_drivers_program_is_left_runnable(tmp_path: Path) -> None:
    """A wheel's program can come out of an install without its execute
    bit, and the archive keeps the modes it finds."""
    build = _build_script()
    unpacked = _unpacked_wheel(tmp_path / "wheel", {"cua-driver": b"\x7fELF driver"})
    (unpacked / "cua_driver" / "bin" / "cua-driver").chmod(0o644)
    folder = tmp_path / "autogpt-shim"
    (folder / "_internal").mkdir(parents=True)

    _wheel, (program,) = build.add_driver(folder, unpacked, "linux-x86_64")

    assert os.access(program, os.X_OK)
    assert program.read_bytes() == b"\x7fELF driver"


def test_a_wheel_without_the_driver_stops_the_build(tmp_path: Path) -> None:
    build = _build_script()
    unpacked = _unpacked_wheel(tmp_path / "wheel", {"something-else": b"?"})
    folder = tmp_path / "autogpt-shim"
    (folder / "_internal").mkdir(parents=True)

    with pytest.raises(SystemExit, match="holds no cua-driver"):
        build.add_driver(folder, unpacked, "linux-x86_64")


def test_the_shim_looks_for_the_driver_where_the_build_puts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build and the shim agree on the place by this test alone: the
    shim looks in each folder Python imports from, which in a build is the
    one PyInstaller keeps everything but the program in."""
    build = _build_script()
    assert build.DRIVER_FOLDER.parts[0] == "_internal"
    put = tmp_path / build.DRIVER_FOLDER / driver._executable_name()
    put.parent.mkdir(parents=True)
    put.write_bytes(b"driver")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "_internal" / "base_library.zip")])
    assert driver.bundled_binary() is None

    monkeypatch.setattr(sys, "path", [*sys.path, str(tmp_path / "_internal")])

    assert driver.bundled_binary() == put


def _one_architecture(cpu: int, body: bytes) -> bytes:
    return bytes.fromhex("cffaedfe") + struct.pack("<I", cpu) + body


def _universal(parts: list[tuple[int, bytes]]) -> bytes:
    """A macOS file for several architectures: the list, then each
    program where the list says it starts."""
    header = struct.pack(">II", 0xCAFEBABE, len(parts))
    offset = 4096
    table, bodies = b"", b""
    for cpu, program in parts:
        table += struct.pack(">IIIII", cpu, 3, offset, len(program), 12)
        bodies += program.ljust(4096, b"\0")
        offset += 4096
    return (header + table).ljust(4096, b"\0") + bodies


def test_a_macos_build_keeps_the_drivers_program_for_its_own_architecture() -> None:
    """The driver's wheel for macOS is one program built for both
    architectures. Each half is a whole program with its maker's signature
    in it, so the half is taken as it is: the download is 15 MB smaller,
    and the signature still holds (scripts/check_standalone.py asks macOS)."""
    build = _build_script()
    intel = _one_architecture(0x01000007, b"for Intel, signed")
    arm = _one_architecture(0x0100000C, b"for Apple silicon, signed")
    both = _universal([(0x01000007, intel), (0x0100000C, arm)])

    assert build.thin(both, "arm64") == arm
    assert build.thin(both, "x86_64") == intel
    # Already for one architecture, as a later wheel might be.
    assert build.thin(arm, "arm64") == arm


@pytest.mark.parametrize(
    ("program", "arch", "why"),
    [
        (_one_architecture(0x01000007, b"for Intel"), "arm64", "not arm64"),
        (_universal([(0x01000007, _one_architecture(0x01000007, b"x"))]), "arm64", "no part"),
        (b"\x7fELF and so on, which is no macOS program", "arm64", "not a macOS program"),
        (struct.pack(">II", 0xCAFEBABE, 400) + b"\0" * 64, "arm64", "not a macOS program"),
        (
            struct.pack(">II", 0xCAFEBABE, 1) + struct.pack(">IIIII", 0x0100000C, 0, 64, 9999, 0),
            "arm64",
            "not whole",
        ),
    ],
)
def test_a_drivers_program_the_build_cant_split_stops_it(
    program: bytes, arch: str, why: str
) -> None:
    with pytest.raises(SystemExit, match=why):
        _build_script().thin(program, arch)


def test_a_macos_build_takes_the_half_of_the_driver_it_is_for(tmp_path: Path) -> None:
    build = _build_script()
    arm = _one_architecture(0x0100000C, b"for Apple silicon")
    both = _universal(
        [(0x01000007, _one_architecture(0x01000007, b"for Intel")), (0x0100000C, arm)]
    )
    unpacked = _unpacked_wheel(tmp_path / "wheel", {"cua-driver": both})
    folder = tmp_path / "autogpt-shim"
    (folder / "_internal").mkdir(parents=True)

    _wheel, (program,) = build.add_driver(folder, unpacked, "macos-arm64")

    assert program.read_bytes() == arm


def test_a_package_with_no_licence_text_stops_the_build(tmp_path: Path) -> None:
    """The download hands every package on, and their licences ask for
    their notice to go with them. A wheel that ships none (cua-driver's,
    two of pyobjc's) has its text kept beside the pins; a package with
    neither must not go out with only its name."""
    build = _build_script()
    if not (ROOT.parent / "LICENSE").is_file():
        pytest.skip("this copy of the package has no repository around it")
    shipped = tmp_path / "LICENSE-of-a-wheel.txt"
    shipped.write_text("a wheel's own licence\n", encoding="utf-8")
    folder = tmp_path / "autogpt-shim"
    folder.mkdir()

    build.add_licences(folder, {"some-wheel-1.0": [str(shipped)], "pyobjc-core-13.1": []})

    assert (folder / "LICENSE").is_file()
    assert (folder / "licenses" / "some-wheel-1.0" / shipped.name).is_file()
    kept = (folder / "licenses" / "pyobjc-core-13.1" / "License.txt").read_text(encoding="utf-8")
    assert "Permission is hereby granted" in kept
    assert "Ronald Oussoren" in kept
    another = tmp_path / "another"
    another.mkdir()
    with pytest.raises(SystemExit, match="No licence text for unknown-wheel-2.0"):
        build.add_licences(another, {"unknown-wheel-2.0": []})


def test_two_licence_files_of_one_name_are_both_kept(tmp_path: Path) -> None:
    """A wheel can hold a licence file per part it bundles, in folders of
    its own .dist-info, each named LICENSE. The download keeps every one."""
    build = _build_script()
    if not (ROOT.parent / "LICENSE").is_file():
        pytest.skip("this copy of the package has no repository around it")
    described = tmp_path / "site-packages" / "some_wheel-1.0.dist-info" / "licenses"
    (described / "vendor").mkdir(parents=True)
    (described / "LICENSE").write_text("the wheel's own\n", encoding="utf-8")
    (described / "vendor" / "LICENSE").write_text("a part it bundles\n", encoding="utf-8")
    folder = tmp_path / "autogpt-shim"
    folder.mkdir()

    build.add_licences(
        folder,
        {"some-wheel-1.0": [str(described / "LICENSE"), str(described / "vendor" / "LICENSE")]},
    )

    kept = {
        path.name: path.read_text(encoding="utf-8")
        for path in (folder / "licenses" / "some-wheel-1.0").iterdir()
    }
    assert kept == {
        "LICENSE": "the wheel's own\n",
        "licenses-vendor-LICENSE": "a part it bundles\n",
    }
    with pytest.raises(SystemExit, match="would both be named LICENSE"):
        build.licence_name(tmp_path / "LICENSE", {"LICENSE"})


def test_each_kept_licence_text_is_for_a_version_the_build_pins() -> None:
    """Kept by name and version, so that a new version of the package has
    its licence looked at again and an old text isn't handed on with it."""
    pinned = {f"{name}-{version}" for name, version in (_pinned() | _pinned("driver.txt")).items()}
    kept = sorted(path.name for path in (PINS / "notices").iterdir())

    assert kept
    for package in kept:
        assert package in pinned, f"{package} is not a version the build pins"
        assert any((PINS / "notices" / package).iterdir()), package
    # The driver's wheel ships no licence file, so the build stops without this.
    (driver_pin,) = (f"cua-driver-{version}" for version in _pinned("driver.txt").values())
    assert driver_pin in kept
    licence = (PINS / "notices" / driver_pin / "LICENSE.md").read_text(encoding="utf-8")
    assert "Cua AI, Inc." in licence


def test_a_linux_build_is_run_where_there_is_no_python() -> None:
    """In images pinned by digest, the oldest C library the build supports
    among them."""
    build = _job(_workflow(STANDALONE), "build")

    images = re.findall(r"^      (\w+_LINUX): (\S+)$", build, re.MULTILINE)
    assert [name for name, _image in images] == ["OLDEST_LINUX", "CURRENT_LINUX"]
    for _name, image in images:
        assert re.search(r"@sha256:[0-9a-f]{64}$", image), image
    assert '--container "$OLDEST_LINUX" --container "$CURRENT_LINUX"' in build


# ── A build says which release it is for ─────────────────────────────────────

_A_TAG = "autogpt-platform-beta-v0.12.2"


def test_the_release_names_itself_to_the_builds_and_ci_names_none() -> None:
    """The package's version doesn't change from one weekly release to the
    next, so a release's builds record its tag. A build CI makes is for no
    release, and says its version alone."""
    release = _workflow(RELEASE)
    standalone = _workflow(STANDALONE)
    build = _job(standalone, "build")

    assert "      release: ${{ needs.check.outputs.tag }}\n" in _job(release, "build")
    assert re.search(
        r"^      release:\n        description: .+\n        type: string\n        default: \"\"\n",
        standalone,
        re.MULTILINE,
    )
    assert "with:" not in _job(_workflow(CI), "standalone")
    # Through the environment, to the build and to the check of it, on
    # Windows to the step that makes Setup and the one that proves it, and
    # on a Mac with Apple silicon to the step that opens the app, the one
    # that makes its installer and the one that proves that.
    assert build.count("          RELEASE: ${{ inputs.release }}\n") == 8
    assert "${{ inputs.release }}" not in build.replace("RELEASE: ${{ inputs.release }}", "")
    assert 'python scripts/build_standalone.py --out dist --release "$RELEASE"\n' in build
    assert "python scripts/build_standalone.py --out dist\n" in build
    assert build.count('made_for=(--release "$RELEASE")') == 7
    assert build.count('check_standalone.py "$ARCHIVE" "${made_for[@]}"') == 2
    assert build.count('check_macos_app.py dist/AutoGPT-macos-arm64.zip "${made_for[@]}"') == 1


def test_a_build_records_its_release_where_the_shim_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autogpt_local_executor import packaged

    build = _build_script()
    folder = tmp_path / "autogpt-shim"
    (folder / "_internal").mkdir(parents=True)

    build.add_release(folder, _A_TAG)

    assert build.RELEASE_FILE == Path("_internal", packaged.RELEASE_FILE)
    assert (folder / build.RELEASE_FILE).read_bytes() == f"{_A_TAG}\n".encode("ascii")
    # As the packaged shim finds it: beside the packages.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(folder / "_internal"), raising=False)
    assert packaged.release() == _A_TAG
    assert packaged.version_line("1.2.3") == f"1.2.3 ({_A_TAG})"


@pytest.mark.parametrize(
    "tag", ["", "two words", "../elsewhere", "-v1", ".v1", "v1/2", "v1\n", "v1;id", "vé"]
)
def test_a_build_records_only_a_plain_tag(tmp_path: Path, tag: str) -> None:
    """It is printed by `--version`, and the install scripts quote that."""
    build = _build_script()
    folder = tmp_path / "autogpt-shim"
    (folder / "_internal").mkdir(parents=True)

    with pytest.raises(SystemExit, match="is not a release's tag"):
        build.add_release(folder, tag)

    assert not (folder / build.RELEASE_FILE).exists()


def test_an_archive_is_named_for_its_target_alone() -> None:
    """No version in the name, so that the newest release's download is at
    one address: `releases/latest/download/<name>`. The workflows name the
    archives the same way."""
    build = _build_script()

    assert build.archive_name("linux-x86_64") == "autogpt-shim-linux-x86_64.tar.gz"
    assert build.archive_name("windows-x86_64") == "autogpt-shim-windows-x86_64.zip"
    for workflow, folder in ((STANDALONE, "dist"), (CI, "dist-standalone")):
        text = _workflow(workflow)
        assert f'="{folder}/autogpt-shim-$TARGET.zip"' in text, workflow
        assert f'="{folder}/autogpt-shim-$TARGET.tar.gz"' in text, workflow
        assert "autogpt-shim-*-" not in text, workflow


# ── What is attached is what was built ───────────────────────────────────────


def _attach_script() -> ModuleType:
    folder = str(ROOT / "scripts")
    spec = importlib.util.spec_from_file_location(
        "attach_release_downloads", ROOT / "scripts" / "attach_release_downloads.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # It imports the build script by name, as it does when it is run.
    sys.path.insert(0, folder)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    return module


def test_what_is_attached_is_what_the_build_jobs_hashed() -> None:
    """The job that attaches fetches the archives by an artifact's name. It
    holds them to the hashes the build jobs gave, each for its own archive,
    and stops for a file none of them hashed. Those lines are the list of
    checksums the install scripts hold a download to."""
    release = _workflow(RELEASE)
    standalone = _workflow(STANDALONE)
    build = _job(standalone, "build")
    attach = _job(release, "attach")
    sums = _attach_script().SUMS

    assert sums == "autogpt-shim-SHA256SUMS"
    for target in _build_script().TARGETS:
        assert f"        value: ${{{{ jobs.build.outputs.{target} }}}}" in standalone
        assert f"      {target}: ${{{{ steps.sum.outputs.{target} }}}}" in build
        assert f"${{{{ needs.build.outputs.{target} }}}}" in attach
    # Each build is run before its hash is given out or its file kept.
    ran = build.index("scripts/check_standalone.py")
    assert ran < build.index('>> "$GITHUB_OUTPUT"', ran) < build.index("actions/upload-artifact@")
    checked = attach.index(f"sha256sum --check --strict ../{sums}")
    assert attach.index("actions/download-artifact@") < checked
    assert "holds a file no build job hashed" in attach
    # Only then does anything go onto the release, through the one script.
    attaches = (
        '        run: python3 local_executor/scripts/attach_release_downloads.py "$TAG" '
        '--from dist --repository "$GITHUB_REPOSITORY"\n'
    )
    assert checked < attach.index(f"mv ../{sums} {sums}") < attach.index(attaches)
    assert attach.count("GH_TOKEN") == 1


# gh, for the script that attaches: a release is a folder ($STAND_IN_GH/release)
# and its files are what is attached to it. It writes down each call, with
# \037 after each argument. `upload` puts files there one by one, refuses
# one that is there unless --clobber is given, and stops at a file named in
# $STAND_IN_GH/fails-at, as an upload that fails part of the way does.
# `download` copies the files named with --pattern into the folder --dir
# names: as gh does, it fails where none of them is on the release, and
# gives the ones that are where only some are. It leaves out a file named
# in $STAND_IN_GH/download-leaves-out, and with $STAND_IN_GH/download-fails
# there it fails once the files are written, as a download does that
# breaks off part of the way through the last of them.
_STAND_IN_GH = r"""#!/bin/sh
state=$STAND_IN_GH
{ printf '%s\037' "$@"; printf '\n'; } >> "$state/calls"
if [ "$1" != release ]; then
    echo "gh: this stand-in knows only 'release'" >&2
    exit 2
fi
case "$2" in
    view)
        if [ ! -d "$state/release" ]; then
            echo "release not found" >&2
            exit 1
        fi
        draft=false
        if [ -e "$state/draft" ]; then
            draft=true
        fi
        printf '{"isDraft":%s,"assets":[' "$draft"
        between=''
        for file in "$state/release"/*; do
            if [ -e "$file" ]; then
                printf '%s{"name":"%s"}' "$between" "${file##*/}"
                between=,
            fi
        done
        printf ']}\n'
        ;;
    upload)
        shift 3
        clobber=no
        for argument in "$@"; do
            if [ "$argument" = --clobber ]; then
                clobber=yes
            fi
        done
        skip=no
        for argument in "$@"; do
            if [ "$skip" = yes ]; then
                skip=no
                continue
            fi
            case "$argument" in
                --repo) skip=yes; continue ;;
                --clobber) continue ;;
            esac
            name=${argument##*/}
            if [ -e "$state/fails-at" ] && [ "$(cat "$state/fails-at")" = "$name" ]; then
                echo "HTTP 502: Bad Gateway" >&2
                exit 1
            fi
            if [ -e "$state/release/$name" ] && [ "$clobber" != yes ]; then
                echo "asset under the same name already exists: [$name]" >&2
                exit 1
            fi
            cp "$argument" "$state/release/$name" || exit 1
        done
        ;;
    download)
        shift 3
        into=.
        wanted=''
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --repo) shift 2 ;;
                --dir) into=$2; shift 2 ;;
                --pattern) wanted="$wanted $2"; shift 2 ;;
                *)
                    echo "gh: this stand-in's download knows --pattern, --dir and --repo" >&2
                    exit 2
                    ;;
            esac
        done
        found=no
        for name in $wanted; do
            if [ -e "$state/download-leaves-out" ] &&
                [ "$(cat "$state/download-leaves-out")" = "$name" ]; then
                continue
            fi
            if [ -e "$state/release/$name" ]; then
                cp "$state/release/$name" "$into/$name" || exit 1
                found=yes
            fi
        done
        if [ "$found" != yes ]; then
            echo "no assets match the file pattern" >&2
            exit 1
        fi
        if [ -e "$state/download-fails" ]; then
            echo "HTTP 502: Bad Gateway" >&2
            exit 1
        fi
        ;;
    *)
        echo "gh: this stand-in knows only 'release view', 'upload' and 'download'" >&2
        exit 2
        ;;
esac
"""


class Release:
    """A release on a GitHub of stand-ins, and the builds to attach to it."""

    def __init__(self, folder: Path) -> None:
        self.state = folder / "github"
        self.files = self.state / "release"
        self.files.mkdir(parents=True)
        self.stand_ins = folder / "stand-ins"
        self.stand_ins.mkdir()
        gh = self.stand_ins / "gh"
        gh.write_text(_STAND_IN_GH, encoding="utf-8")
        gh.chmod(0o755)
        self.dist = folder / "dist"
        attach = _attach_script()
        self.archives = [_build_script().archive_name(target) for target in _build_script().TARGETS]
        # The Windows app's files: Setup and the package go up with the
        # archives, and the feed after them.
        self.setup, self.package, self.feed = attach.windows_app(_A_TAG)
        self.windows = [self.setup, self.package, self.feed]
        self.version = attach.version_of_release(_A_TAG)
        self.names = [*self.archives, self.setup, self.package]
        self.sums = attach.SUMS
        self.build("this run")

    def feed_of(self, what: str, **changed: object) -> bytes:
        """The feed of the run `what`, as vpk writes one: it names that
        run's package, with its SHA-256 and its size. (`BuiltBy` is these
        tests' own, to tell one run's feed from another's.)"""
        package = self.content(self.package, what)
        entry: dict[str, object] = {
            "PackageId": "AutoGPTLocalPC",
            "Version": self.version,
            "Type": "Full",
            "FileName": self.package,
            "SHA256": hashlib.sha256(package).hexdigest().upper(),
            "Size": len(package),
        }
        entry.update(changed)
        return json.dumps({"Assets": [entry], "BuiltBy": what}).encode()

    def content(self, name: str, what: str) -> bytes:
        """A file as the run `what` built it."""
        if name == self.feed:
            return self.feed_of(what)
        return f"{name}, built by {what}\n".encode()

    def build(self, what: str) -> None:
        """The files of a run, and the list of their checksums."""
        shutil.rmtree(self.dist, ignore_errors=True)
        self.dist.mkdir()
        lines = []
        for name in (*self.names, self.feed):
            content = self.content(name, what)
            (self.dist / name).write_bytes(content)
            lines.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
        (self.dist / self.sums).write_text("".join(lines), encoding="ascii", newline="\n")

    def has(self, name: str, what: str) -> None:
        """Put a file on the release, as `what` left it."""
        (self.files / name).write_bytes(self.content(name, what))

    def stops_before_the_list(self) -> dict[str, bytes]:
        """A first run that attaches everything but the list, which fails
        to go up: the release has its feed, and what an installed app
        reads is all there. The release's files, as that run left them."""
        (self.state / "fails-at").write_text(self.sums, encoding="utf-8")
        failed = self.attach()
        assert failed.returncode != 0, failed.stdout + failed.stderr
        (self.state / "fails-at").unlink()
        (self.state / "calls").unlink()
        return self.held()

    def held(self) -> dict[str, bytes]:
        """Every file on the release, with its bytes."""
        return {path.name: path.read_bytes() for path in sorted(self.files.iterdir())}

    def attach(
        self, tag: str = _A_TAG, *, summary: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = {
            name: value
            for name, value in os.environ.items()
            if name not in ("GITHUB_STEP_SUMMARY", "GITHUB_REPOSITORY")
        }
        env.update(PATH=f"{self.stand_ins}{os.pathsep}/usr/bin{os.pathsep}/bin")
        env.update(STAND_IN_GH=str(self.state))
        if summary is not None:
            env.update(GITHUB_STEP_SUMMARY=str(summary))
        script = ROOT / "scripts" / "attach_release_downloads.py"
        return subprocess.run(
            [sys.executable, str(script), tag, "--from", str(self.dist)]
            + ["--repository", "an-owner/a-repository"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )

    def calls(self) -> list[list[str]]:
        log = self.state / "calls"
        if not log.exists():
            return []
        return [line.split("\x1f")[:-1] for line in log.read_text(encoding="utf-8").splitlines()]

    def attached(self) -> dict[str, str]:
        """Each file on the release, and which run's it is. A list of
        checksums is the run's whose archives, as the release holds them,
        it lists."""
        whose = {}
        for path in sorted(self.files.iterdir()):
            text = path.read_text(encoding="utf-8")
            if path.name == self.feed:
                try:
                    whose[path.name] = json.loads(text)["BuiltBy"]
                except (ValueError, TypeError, KeyError):
                    whose[path.name] = "no run"
            elif "built by " in text:
                whose[path.name] = text.strip().rsplit("built by ", 1)[-1]
        if (self.files / self.sums).is_file() and self.sums not in whose:
            listed = set()
            for line in (self.files / self.sums).read_text(encoding="ascii").splitlines():
                digest, name = line.split("  ")
                there = self.files / name
                holds = there.is_file() and hashlib.sha256(there.read_bytes()).hexdigest() == digest
                listed.add(whose[name] if holds else "no archive that is there")
            whose[self.sums] = " and ".join(sorted(listed))
        return dict(sorted(whose.items()))


@pytest.fixture
def a_release(tmp_path: Path) -> Release:
    return Release(tmp_path)


@posix
def test_the_archives_are_attached_and_the_list_of_checksums_last(a_release: Release) -> None:
    """The install scripts read the list first. While it is not there they
    install nothing from the release, so it goes up once every archive it
    lists is there. An installed Windows app reads the feed first, and
    fetches the package it names: the feed goes up after the package."""
    ran = a_release.attach()

    assert ran.returncode == 0, ran.stdout + ran.stderr
    on = ["--repo", "an-owner/a-repository"]
    files = [str(a_release.dist / name) for name in a_release.names]
    assert a_release.calls() == [
        ["release", "view", _A_TAG, *on, "--json", "assets,isDraft"],
        ["release", "upload", _A_TAG, *files, *on, "--clobber"],
        ["release", "upload", _A_TAG, str(a_release.dist / a_release.feed), *on, "--clobber"],
        ["release", "upload", _A_TAG, str(a_release.dist / a_release.sums), *on, "--clobber"],
    ]
    assert a_release.names[-2:] == [
        "AutoGPTLocalPC-win-x64-Setup.exe",
        "AutoGPTLocalPC-0.12.2-win-x64-full.nupkg",
    ]
    assert a_release.feed == "releases.win-x64.json"
    assert list(a_release.attached()) == sorted([*a_release.names, a_release.feed, a_release.sums])
    # The list as the build jobs' lines gave it, byte for byte.
    assert (a_release.files / a_release.sums).read_bytes() == (
        a_release.dist / a_release.sums
    ).read_bytes()


@posix
def test_a_release_that_has_the_list_is_left_as_it_is(a_release: Release) -> None:
    """A second run for the same release. Its downloads are there, and
    someone may be installing them: none is replaced."""
    for name in (*a_release.names, a_release.feed, a_release.sums):
        a_release.has(name, "the first run")

    ran = a_release.attach()

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "Nothing was attached" in ran.stdout
    assert [call[:2] for call in a_release.calls()] == [["release", "view"]]
    assert set(a_release.attached().values()) == {"the first run"}


@posix
def test_what_a_run_that_did_not_finish_left_is_replaced(a_release: Release) -> None:
    """Archives and no list: the install scripts take nothing from them,
    and they may be of a build that was since fixed. Setup and the package
    likewise, on a release with no feed: an installed app reads the feed
    first, and fetches nothing without it."""
    for name in (*a_release.names[:3], a_release.setup, a_release.package):
        a_release.has(name, "a run that failed")
    a_release.has("some-other-file.zip", "the platform")

    ran = a_release.attach()

    assert ran.returncode == 0, ran.stdout + ran.stderr
    (replaced,) = (
        line
        for line in ran.stdout.splitlines()
        if line.startswith("Replacing what a run that did not finish left")
    )
    for name in (*a_release.names[:3], a_release.setup, a_release.package):
        assert name in replaced
    # No file of the release was fetched: with no feed, none is kept.
    assert "download" not in [call[1] for call in a_release.calls()]
    there = a_release.attached()
    assert {there[name] for name in (*a_release.names, a_release.feed, a_release.sums)} == {
        "this run"
    }
    # What else the release holds is not this workflow's.
    assert there["some-other-file.zip"] == "the platform"


@posix
def test_a_run_that_fails_while_attaching_leaves_no_list(a_release: Release) -> None:
    (a_release.state / "fails-at").write_text(a_release.names[2], encoding="utf-8")

    failed = a_release.attach()

    assert failed.returncode != 0
    assert "Could not attach" in failed.stderr
    there = a_release.attached()
    assert sorted(there) == sorted(a_release.names[:2])
    assert a_release.sums not in there

    # The next run, for the same release, with builds of its own.
    (a_release.state / "fails-at").unlink()
    a_release.build("the next run")
    again = a_release.attach()

    assert again.returncode == 0, again.stdout + again.stderr
    there = a_release.attached()
    assert sorted(there) == sorted([*a_release.names, a_release.feed, a_release.sums])
    assert set(there.values()) == {"the next run"}


@posix
def test_a_package_that_fails_to_attach_leaves_the_release_without_a_feed(
    a_release: Release,
) -> None:
    """An installed Windows app reads the feed first. A feed on a release
    without the package it names would send every app to a file that is
    not there."""
    (a_release.state / "fails-at").write_text(a_release.names[-1], encoding="utf-8")

    failed = a_release.attach()

    assert failed.returncode != 0
    there = a_release.attached()
    assert a_release.feed not in there and a_release.sums not in there


@posix
def test_a_list_that_fails_to_attach_leaves_the_release_without_one(a_release: Release) -> None:
    (a_release.state / "fails-at").write_text(a_release.sums, encoding="utf-8")

    failed = a_release.attach()

    assert failed.returncode != 0
    assert sorted(a_release.attached()) == sorted([*a_release.names, a_release.feed])


def _listed(sums: Path) -> dict[str, str]:
    """A list of checksums: each file's name, with the SHA-256 it gives."""
    lines = sums.read_text(encoding="ascii").splitlines()
    return {name: digest for digest, name in (line.split("  ") for line in lines)}


@posix
def test_a_release_that_has_its_feed_keeps_its_windows_files(a_release: Release) -> None:
    """A run put everything up but the list. An installed Windows app reads
    the feed and never the list, so computers can have updated to that
    package already, and they take a release for newer by its version
    alone. A second run, whose builds are other bytes under the same
    version, replaces none of the Windows app's three files: it attaches
    its archives beside them, and a list that gives each file the release
    holds."""
    first = a_release.stops_before_the_list()
    a_release.build("the next run")

    again = a_release.attach()

    assert again.returncode == 0, again.stdout + again.stderr
    there = a_release.attached()
    assert {name: there[name] for name in a_release.windows} == dict.fromkeys(
        a_release.windows, "this run"
    )
    assert {there[name] for name in a_release.archives} == {"the next run"}
    now = a_release.held()
    for name in a_release.windows:
        assert now[name] == first[name], name
        assert now[name] != (a_release.dist / name).read_bytes(), name
    # The list gives each of the eight as the release holds it, in the
    # order this run's list has them.
    assert _listed(a_release.files / a_release.sums) == {
        name: hashlib.sha256(now[name]).hexdigest() for name in (*a_release.names, a_release.feed)
    }
    assert list(_listed(a_release.files / a_release.sums)) == list(
        _listed(a_release.dist / a_release.sums)
    )
    assert there[a_release.sums] == "the next run and this run"

    # The three are fetched from the release, into a folder that is not the
    # builds'. Then the archives go up, and the list last. Nothing else.
    on = ["--repo", "an-owner/a-repository"]
    view, fetch, archives, the_list = a_release.calls()
    assert view[:2] == ["release", "view"]
    patterns = [part for name in a_release.windows for part in ("--pattern", name)]
    assert fetch[:-3] == ["release", "download", _A_TAG, *patterns, "--dir"]
    assert fetch[-2:] == on and Path(fetch[-3]) != a_release.dist
    assert archives == [
        "release",
        "upload",
        _A_TAG,
        *(str(a_release.dist / name) for name in a_release.archives),
        *on,
        "--clobber",
    ]
    assert the_list[:3] == ["release", "upload", _A_TAG] and the_list[4:] == [*on, "--clobber"]
    assert Path(the_list[3]).name == a_release.sums
    assert Path(the_list[3]).parent != a_release.dist
    assert "are kept as they are" in again.stdout
    assert "another build under the same version, are not attached" in again.stdout


@posix
def test_the_job_run_again_with_the_same_builds_finishes_the_release(a_release: Release) -> None:
    """The job that attaches, run again by itself: its builds are the ones
    the first try put up. The Windows app's files are not sent again, and
    the list is this run's own, byte for byte."""
    first = a_release.stops_before_the_list()

    again = a_release.attach()

    assert again.returncode == 0, again.stdout + again.stderr
    now = a_release.held()
    assert now.pop(a_release.sums) == (a_release.dist / a_release.sums).read_bytes()
    assert now == first
    sent = [Path(part).name for call in a_release.calls() if call[1] == "upload" for part in call]
    assert not set(sent) & set(a_release.windows)
    assert "are this run's own files" in again.stdout


@posix
def test_archives_a_failed_run_left_beside_the_feed_are_replaced(a_release: Release) -> None:
    """The install scripts read the list first, and there is none: an
    archive that is there was never installed from, so it is this run's
    that the list gives."""
    a_release.stops_before_the_list()
    a_release.build("the next run")
    (a_release.files / a_release.archives[4]).unlink()

    again = a_release.attach()

    assert again.returncode == 0, again.stdout + again.stderr
    (replaced,) = (
        line
        for line in again.stdout.splitlines()
        if line.startswith("Replacing what a run that did not finish left")
    )
    assert all(name in replaced for name in a_release.archives[:4])
    assert not any(name in replaced for name in (a_release.archives[4], *a_release.windows))
    there = a_release.attached()
    assert {there[name] for name in a_release.archives} == {"the next run"}


@posix
def test_the_runs_summary_says_which_of_the_three_it_did(
    a_release: Release, tmp_path: Path
) -> None:
    """On the run's page: everything attached, nothing attached, or the
    archives and the list beside Windows files that were kept."""
    summary = tmp_path / "summary.md"

    first = a_release.attach(summary=summary)
    second = a_release.attach(summary=summary)
    (a_release.files / a_release.sums).unlink()
    third = a_release.attach(summary=summary)

    for ran in (first, second, third):
        assert ran.returncode == 0, ran.stdout + ran.stderr
    assert summary.read_text(encoding="utf-8").split("\n\n")[:3] == [
        f"Attached the downloads and `{a_release.sums}` to `{_A_TAG}`.",
        f"`{_A_TAG}` had its `{a_release.sums}` already. Nothing was attached.",
        f"`{_A_TAG}` had its Windows feed already, so Setup, the package and the feed were "
        f"kept as they are. Attached the archives and `{a_release.sums}`.",
    ]


def _the_package_gone(release: Release) -> str:
    (release.files / release.package).unlink()
    return f"and not {release.package}"


def _setup_gone(release: Release) -> str:
    (release.files / release.setup).unlink()
    return f"and not {release.setup}"


def _the_package_of_another_build(release: Release) -> str:
    release.has(release.package, "a third run")
    return "is not the file its releases.win-x64.json names"


def _a_package_of_another_size(release: Release) -> str:
    """The SHA-256 the feed gives, and another size than the file has."""
    package = (release.files / release.package).read_bytes()
    (release.files / release.feed).write_bytes(release.feed_of("this run", Size=len(package) + 1))
    return "is not the file its releases.win-x64.json names"


def _a_feed_that_is_no_feed(release: Release) -> str:
    (release.files / release.feed).write_bytes(b"\xff not a feed\n")
    return "does not list the one whole package"


def _a_feed_that_is_a_list(release: Release) -> str:
    (release.files / release.feed).write_bytes(b"[1, 2]")
    return "does not list the one whole package"


def _a_feed_of_another_version(release: Release) -> str:
    (release.files / release.feed).write_bytes(release.feed_of("this run", Version="0.12.3"))
    return "does not list the one whole package"


def _a_feed_that_names_another_file(release: Release) -> str:
    (release.files / release.feed).write_bytes(
        release.feed_of("this run", FileName=release.archives[4])
    )
    return "does not list the one whole package"


def _a_feed_of_a_part_package(release: Release) -> str:
    (release.files / release.feed).write_bytes(release.feed_of("this run", Type="Delta"))
    return "does not list the one whole package"


def _a_feed_with_no_sha256(release: Release) -> str:
    (release.files / release.feed).write_bytes(release.feed_of("this run", SHA256=None))
    return "does not list the one whole package"


def _a_feed_whose_size_is_no_number(release: Release) -> str:
    (release.files / release.feed).write_bytes(release.feed_of("this run", Size=True))
    return "does not list the one whole package"


def _a_feed_with_two_packages(release: Release) -> str:
    feed = json.loads(release.feed_of("this run"))
    feed["Assets"] *= 2
    (release.files / release.feed).write_bytes(json.dumps(feed).encode())
    return "does not list the one whole package"


def _a_download_that_breaks_off(release: Release) -> str:
    """Every file is written, and gh says the download failed: one of them
    may be cut short, and nothing but that says so of Setup."""
    (release.state / "download-fails").write_text("", encoding="utf-8")
    return "Could not fetch"


def _a_download_that_leaves_setup_out(release: Release) -> str:
    """gh ends with 0 where one of the names it was given matched no file."""
    (release.state / "download-leaves-out").write_text(release.setup, encoding="utf-8")
    return "Could not fetch"


@posix
@pytest.mark.parametrize(
    "change",
    [
        _the_package_gone,
        _setup_gone,
        _the_package_of_another_build,
        _a_package_of_another_size,
        _a_feed_that_is_no_feed,
        _a_feed_that_is_a_list,
        _a_feed_of_another_version,
        _a_feed_that_names_another_file,
        _a_feed_of_a_part_package,
        _a_feed_with_no_sha256,
        _a_feed_whose_size_is_no_number,
        _a_feed_with_two_packages,
        _a_download_that_breaks_off,
        _a_download_that_leaves_setup_out,
    ],
    ids=lambda change: change.__name__.strip("_"),
)
def test_windows_files_that_cannot_be_held_to_each_other_stop_the_run(
    a_release: Release, change
) -> None:
    """The release has its feed, and what is there besides is not what a
    run leaves: the package the feed names is gone, or is another file, or
    the feed is none this build makes. Putting this run's files beside a
    feed computers may have read would give them a second build under one
    version, so the run stops, says which, and changes nothing."""
    a_release.stops_before_the_list()
    says = change(a_release)
    before = a_release.held()
    a_release.build("the next run")

    ran = a_release.attach()

    assert ran.returncode != 0, ran.stdout
    assert says in ran.stderr, ran.stderr
    assert "Nothing was attached, and nothing on the release was replaced." in ran.stderr
    assert "upload" not in [call[1] for call in a_release.calls()]
    assert a_release.held() == before


@posix
@pytest.mark.parametrize("state", ["not there", "a draft"])
def test_nothing_is_attached_to_a_release_that_cannot_be_downloaded_from(
    a_release: Release, state: str
) -> None:
    if state == "not there":
        a_release.files.rmdir()
    else:
        (a_release.state / "draft").write_text("", encoding="utf-8")

    ran = a_release.attach()

    assert ran.returncode != 0
    assert ("has no release" if state == "not there" else "is still a draft") in ran.stderr
    assert [call[:2] for call in a_release.calls()] == [["release", "view"]]


def _another_file(release: Release) -> None:
    (release.dist / "notes.txt").write_text("not a build\n", encoding="utf-8")


def _an_archive_missing(release: Release) -> None:
    # An archive, and not the last of the names: that is the Windows app's
    # package since the release has one.
    (release.dist / release.archives[-1]).unlink()


def _the_package_missing(release: Release) -> None:
    (release.dist / release.package).unlink()


def _an_archive_changed(release: Release) -> None:
    (release.dist / release.names[1]).write_bytes(b"not what was hashed\n")


def _a_list_with_a_line_too_many(release: Release) -> None:
    with (release.dist / release.sums).open("a", encoding="ascii") as file:
        file.write(f"{'0' * 64}  something-else.tar.gz\n")


def _a_list_with_a_name_twice(release: Release) -> None:
    lines = (release.dist / release.sums).read_text(encoding="ascii").splitlines(True)
    (release.dist / release.sums).write_text("".join([*lines, lines[0]]), encoding="ascii")


def _no_list(release: Release) -> None:
    (release.dist / release.sums).unlink()


def _the_feed_missing(release: Release) -> None:
    (release.dist / release.feed).unlink()


def _the_feed_changed(release: Release) -> None:
    (release.dist / release.feed).write_bytes(b"not what was hashed\n")


def _setup_missing(release: Release) -> None:
    (release.dist / "AutoGPTLocalPC-win-x64-Setup.exe").unlink()


def _a_package_of_another_version(release: Release) -> None:
    """The package is named for the release's version: one built as
    another version is not this release's."""
    package = release.dist / release.package
    other = package.with_name(package.name.replace("0.12.2", "0.12.3"))
    package.rename(other)
    sums = release.dist / release.sums
    sums.write_text(
        sums.read_text(encoding="ascii").replace(package.name, other.name), encoding="ascii"
    )


@posix
@pytest.mark.parametrize(
    "change",
    [
        _another_file,
        _an_archive_missing,
        _an_archive_changed,
        _a_list_with_a_line_too_many,
        _a_list_with_a_name_twice,
        _no_list,
        _the_feed_missing,
        _the_feed_changed,
        _setup_missing,
        _the_package_missing,
        _a_package_of_another_version,
    ],
    ids=lambda change: change.__name__.strip("_"),
)
def test_builds_that_are_not_the_five_the_list_names_are_not_attached(
    a_release: Release, change
) -> None:
    """Before GitHub is asked anything: the folder holds the five archives,
    the Windows app's three files and the list of their checksums, each is
    the file the list says it is, and there is nothing else."""
    change(a_release)

    ran = a_release.attach()

    assert ran.returncode != 0
    assert a_release.calls() == []
    assert a_release.attached() == {}


@posix
@pytest.mark.parametrize("tag", ["../elsewhere", "two words", ".v1", "v1;id"])
def test_a_tag_that_is_no_plain_name_is_not_attached_to(a_release: Release, tag: str) -> None:
    ran = a_release.attach(tag)

    assert ran.returncode != 0
    assert "is not a release's tag" in ran.stderr
    assert a_release.calls() == []


@posix
def test_a_tag_that_gives_no_version_is_not_attached_to(a_release: Release) -> None:
    """The Windows app's package is named for the release's version, and
    an installed app takes a release for newer by that version alone."""
    ran = a_release.attach("autogpt-platform-beta-v0.12")

    assert ran.returncode != 0
    assert "gives no version for the Windows app" in ran.stderr
    assert a_release.calls() == []


# ── The Windows app ──────────────────────────────────────────────────────────


def _pack_script() -> ModuleType:
    folder = str(ROOT / "scripts")
    sys.path.insert(0, folder)
    try:
        return importlib.import_module("pack_windows_setup")
    finally:
        sys.path.remove(folder)


def test_the_first_job_and_the_build_agree_on_which_tags_give_a_version() -> None:
    """The first job stops a release whose tag gives no version before
    anything is built, in bash; the build takes the version from the tag,
    in Python. One pattern, written twice: held to each other here."""
    check = _job(_workflow(RELEASE), "check")
    (in_bash,) = re.findall(r"^\s+version='(\^.+\$)'$", check, re.MULTILINE)
    in_python = _pack_script()._RELEASE_VERSION.pattern

    # Bash's pattern has no (?:...) and no fullmatch: the same without them.
    assert (
        in_bash
        == "^"
        + in_python.replace("(?:", "(").replace(
            "((0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*))",
            "(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)",
        )
        + "$"
    )
    for tag, gives in (
        ("autogpt-platform-beta-v0.12.1", True),
        ("autogpt-platform-v1.0.0", True),
        ("autogpt-platform-beta-v0.12", False),
        ("autogpt-platform-beta-v0.12.1-rc1", False),
        ("autogpt-platform-beta-v01.2.3", False),
    ):
        assert bool(re.fullmatch(in_python, tag)) is gives, tag
        assert bool(re.search(in_bash, tag)) is gives, tag


def test_the_windows_build_is_made_into_setup_after_it_was_run() -> None:
    """Setup is made from the archive that was checked, then opened on the
    machine that made it, and only then are its files' hashes given out
    and the files kept. No other OS has an app yet."""
    build = _job(_workflow(STANDALONE), "build")

    # The step that runs the build on Windows is the one for every OS but
    # Linux, which has a step of its own.
    assert "      - name: Run the build\n        if: runner.os != 'Linux'\n" in build
    ran = build.index("scripts/check_standalone.py")
    packed = build.index('scripts/pack_windows_setup.py "$ARCHIVE" --out dist/setup')
    proved = build.index('scripts/check_windows_setup.py "$ARCHIVE" --setup dist/setup')
    given = build.index("id: setup-sum")
    kept = build.index("name: local-executor-standalone-${{ matrix.target }}-setup")
    assert ran < packed < proved < given < kept
    for step in (
        "Make the Windows Setup",
        "Install, update and remove the app with Setup (Windows)",
        "Give the hashes of Setup, the package and the feed to the workflow that called",
        "Keep Setup, the package and the feed (Windows)",
    ):
        after = build[build.index(f"      - name: {step}\n") :]
        after = after[: after.index("\n\n") if "\n\n" in after else len(after)]
        assert "        if: runner.os == 'Windows'" in after, step
    # A release's build takes the release's version, and any other build one
    # that is no release's, in the step that makes Setup and the one that
    # proves it alike, and so does the Mac's installer in its two steps.
    # (The other three are the two that run a build and the one that
    # opens the Mac's app.)
    assert build.count('made_for=(--release "$RELEASE")') == 7
    assert build.count('--build-number "$BUILD_NUMBER"') == 4


def _gives_out(script: str, folder: Path, **variables: str) -> tuple[int, str]:
    """Run a step that gives hashes to the workflow that called, as bash
    runs it, in `folder`: how it ended, and what it gave out."""
    output = folder / "output"
    output.write_text("", encoding="utf-8")
    ran = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        env={"PATH": "/usr/bin:/bin", "GITHUB_OUTPUT": str(output), **variables},
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    return ran.returncode, output.read_text(encoding="utf-8")


@posix
@pytest.mark.parametrize("left_out", [None, "Setup.exe", "full.nupkg", ".json", "an empty one"])
def test_a_hash_that_cant_be_read_stops_the_build_and_is_not_given_out_as_nothing(
    tmp_path: Path, left_out: str | None
) -> None:
    """Read inside the echo that gives it out, a hash that could not be
    read left the echo to succeed: the build went on, and the workflow
    that called was given nothing as the hash of a file."""
    if shutil.which("bash") is None:
        pytest.skip("this computer has no bash")
    build = _job(_workflow(STANDALONE), "build")
    setup = tmp_path / "dist" / "setup"
    setup.mkdir(parents=True)
    held = {
        "AutoGPTLocalPC-win-x64-Setup.exe.sha256": "a" * 64,
        "AutoGPTLocalPC-0.12.2-win-x64-full.nupkg.sha256": "b" * 64,
        "releases.win-x64.json.sha256": "c" * 64,
    }
    for name, digest in held.items():
        if left_out is None or not name.endswith(f"{left_out}.sha256"):
            (setup / name).write_text(
                "" if left_out == "an empty one" else f"{digest}\n", encoding="ascii"
            )
    archive = tmp_path / "autogpt-shim-windows-x86_64.zip"
    if left_out is None:
        Path(f"{archive}.sha256").write_text(f"{'d' * 64}\n", encoding="ascii")
    elif left_out == "an empty one":
        Path(f"{archive}.sha256").write_text("", encoding="ascii")

    setups = _gives_out(
        _step_script(
            build, "Give the hashes of Setup, the package and the feed to the workflow that called"
        ),
        tmp_path,
    )
    archives = _gives_out(
        _step_script(build, "Give the archive's hash to the workflow that called"),
        tmp_path,
        ARCHIVE=str(archive),
        TARGET="windows-x86_64",
    )

    if left_out is None:
        assert setups == (0, f"setup={'a' * 64}\npackage={'b' * 64}\nfeed={'c' * 64}\n")
        assert archives == (0, f"windows-x86_64={'d' * 64}\n")
    else:
        assert setups[0] != 0 and setups[1] == ""
        assert archives[0] != 0 and archives[1] == ""


class _Expression:
    """What a workflow's `${{ ... }}` comes to for a run: the part of
    GitHub's expressions the signing condition is written in. Names are
    looked up in the run's contexts, `==` and `!=` compare text without
    regard to case, `&&` and `||` give one of their sides as GitHub's do,
    and `format` fills `{0}`."""

    _TOKEN = re.compile(r"\s*(?:('(?:[^']|'')*')|(==|!=|&&|\|\||[(),!])|([A-Za-z_][\w.-]*))")

    def __init__(self, text: str, contexts: dict[str, object]) -> None:
        self._contexts = contexts
        self._tokens: list[tuple[str, str]] = []
        at = 0
        while at < len(text.rstrip()):
            found = self._TOKEN.match(text, at)
            assert found, f"not an expression these tests read: {text[at:]!r}"
            at = found.end()
            kind = "text" if found[1] is not None else "sign" if found[2] else "name"
            self._tokens.append((kind, found[1] or found[2] or found[3]))
        self._at = 0

    @classmethod
    def value(cls, text: str, contexts: dict[str, object]) -> object:
        read = cls(text, contexts)
        value = read._either()
        assert read._at == len(read._tokens), f"something follows the expression: {text!r}"
        return value

    def _next(self, sign: str | None = None) -> tuple[str, str] | None:
        if self._at >= len(self._tokens):
            return None
        token = self._tokens[self._at]
        if sign is not None and token != ("sign", sign):
            return None
        self._at += 1
        return token

    def _either(self) -> object:
        value = self._both()
        while self._next("||"):
            other = self._both()
            value = value if self._true(value) else other
        return value

    def _both(self) -> object:
        value = self._compared()
        while self._next("&&"):
            other = self._compared()
            value = other if self._true(value) else value
        return value

    def _compared(self) -> object:
        value = self._one()
        for sign, same in (("==", True), ("!=", False)):
            if self._next(sign):
                return (self._text(value).lower() == self._text(self._one()).lower()) is same
        return value

    def _one(self) -> object:
        if self._next("!"):
            return not self._true(self._one())
        if self._next("("):
            value = self._either()
            assert self._next(")"), "a bracket is not closed"
            return value
        token = self._next()
        assert token is not None, "the expression ends too soon"
        kind, word = token
        if kind == "text":
            return word[1:-1].replace("''", "'")
        assert kind == "name", f"unexpected {word!r}"
        if self._next("("):
            assert word == "format", f"a function these tests don't read: {word}"
            given = [self._either()]
            while self._next(","):
                given.append(self._either())
            assert self._next(")"), "a bracket is not closed"
            said = self._text(given[0])
            for place, one in enumerate(given[1:]):
                said = said.replace("{%d}" % place, self._text(one))
            return said
        value: object = self._contexts
        for part in word.split("."):
            # A name a run doesn't have is null, as GitHub has it.
            value = value.get(part) if isinstance(value, dict) else None
        return value

    @staticmethod
    def _true(value: object) -> bool:
        return value not in (None, False, "", 0)

    @staticmethod
    def _text(value: object) -> str:
        if value is None:
            return ""
        return str(value).lower() if isinstance(value, bool) else str(value)


def _a_run(event: str, *, ref: str = "refs/heads/master", release: str = "") -> dict[str, object]:
    """The contexts of a build job: who called the workflow and how, and
    the repository's signing variables, each set."""
    return {
        "inputs": {"release": release},
        "github": {
            "event_name": event,
            "ref": ref,
            "event": {"repository": {"default_branch": "master"}},
        },
        "vars": {
            "LOCAL_EXECUTOR_WINDOWS_SIGN_PARAMS": "/a /fd SHA256",
            "LOCAL_EXECUTOR_WINDOWS_SIGN_TEMPLATE": "sign {{file}}",
            "LOCAL_EXECUTOR_WINDOWS_TRUSTED_SIGNING_FILE": "metadata.json",
        },
    }


def _the_steps_environment(run: dict[str, object], names: list[str]) -> dict[str, object]:
    """What the step that makes Setup is handed under each of `names` in
    `run`, by the workflow's own expressions."""
    standalone = _workflow(STANDALONE)
    build = _job(standalone, "build")
    (signs,) = re.findall(r"^      SIGNS: \$\{\{ (.+) \}\}$", build, re.MULTILINE)
    # A job's `env` is text by the time a step reads it.
    said = _Expression._text(_Expression.value(signs, run))
    step = dict(run, env={"SIGNS": said})
    made = standalone[standalone.index("      - name: Make the Windows Setup\n") :]
    made = made[: made.index("\n\n")]
    handed = {}
    for name in names:
        (expression,) = re.findall(rf"^\s+{name}: \$\{{\{{ (.+) \}}\}}$", made, re.MULTILINE)
        handed[name] = _Expression.value(expression, step)
    return handed


def _handed_to_the_build(run: dict[str, object]) -> dict[str, object]:
    """The signing settings the step that makes Setup is handed in `run`,
    by the workflow's own expressions."""
    return _the_steps_environment(run, list(_pack_script().SIGNING))


_A_RELEASE = "autogpt-platform-beta-v0.12.1"


@pytest.mark.parametrize(
    ("run", "signs", "why"),
    [
        (_a_run("release", ref=f"refs/tags/{_A_RELEASE}", release=_A_RELEASE), True, "a release"),
        (
            _a_run("workflow_dispatch", release=_A_RELEASE),
            True,
            "started by hand on the default branch, for a release that exists",
        ),
        (
            _a_run("workflow_dispatch", ref="refs/heads/a-fix", release=_A_RELEASE),
            False,
            "started by hand on another branch, whose code is not the default branch's",
        ),
        (
            _a_run("workflow_dispatch", ref="refs/tags/master", release=_A_RELEASE),
            False,
            "started by hand on a tag that is named as the default branch is",
        ),
        (
            _a_run("pull_request", ref="refs/pull/17659/merge", release=_A_RELEASE),
            False,
            "a pull request that changed its caller to pass a release",
        ),
        (
            _a_run("pull_request", ref="refs/pull/17659/merge", release="anything"),
            False,
            "a pull request that passes any text for one",
        ),
        (
            _a_run("pull_request_target", release=_A_RELEASE),
            False,
            "a pull request's run on the base branch",
        ),
        (_a_run("push", release=_A_RELEASE), False, "a push that passes a release"),
        (_a_run("merge_group", release=_A_RELEASE), False, "the merge queue"),
        (_a_run("schedule", release=_A_RELEASE), False, "a run on a timer"),
        (_a_run("pull_request", ref="refs/pull/17659/merge"), False, "a pull request"),
        (_a_run("push"), False, "a push to a branch"),
        (_a_run("workflow_dispatch"), False, "started by hand, for no release"),
        (_a_run("release", ref=f"refs/tags/{_A_RELEASE}"), False, "a release, with no tag passed"),
    ],
)
def test_only_a_releases_own_build_is_handed_the_signing_settings(
    run: dict[str, object], signs: bool, why: str
) -> None:
    """Signing is a setting of the repository, handed to a build by the
    event that started the run and not by what its caller passes: a
    published release, or a run started by hand on the default branch.
    Any other build runs a pull request's code, or a branch's, which must
    not get to sign as this project. This reads the workflow's own
    expressions and works them out for each kind of run."""
    handed = _handed_to_the_build(run)
    settings = run["vars"]
    assert isinstance(settings, dict)

    if signs:
        assert list(handed.values()) == list(settings.values()), why
    else:
        assert set(handed.values()) == {""}, why


def test_a_build_that_may_sign_is_handed_nothing_where_no_setting_is_made() -> None:
    run = _a_run("release", ref=f"refs/tags/{_A_RELEASE}", release=_A_RELEASE)
    run["vars"] = {}

    assert set(_handed_to_the_build(run).values()) == {""}


def test_the_signing_settings_are_variables_and_reach_one_step() -> None:
    """And no secret is handed to a build job."""
    standalone = _workflow(STANDALONE)
    pack = _pack_script()

    assert "secrets." not in standalone
    for setting in pack.SIGNING:
        assert standalone.count(f"{setting}:") == 1
    made = standalone[standalone.index("      - name: Make the Windows Setup\n") :]
    made = made[: made.index("\n\n")]
    assert all(f"{setting}:" in made for setting in pack.SIGNING)
    # What a signing variable holds is read in one place each: where it is
    # handed over, to a build that may sign. Anywhere else it is only asked
    # whether it is set (the next test), and that in the same step.
    variables = [
        f"LOCAL_EXECUTOR{setting.removeprefix('AUTOGPT_SHIM')}" for setting in pack.SIGNING
    ]
    for setting, variable in zip(pack.SIGNING, variables):
        assert (
            f"          {setting}: ${{{{ env.SIGNS == 'true' && vars.{variable} || '' }}}}\n"
            in made
        )
        assert standalone.count(f"vars.{variable}") == made.count(f"vars.{variable}") == 2
        assert made.count(f"vars.{variable} != ''") == 1
    # The step that proves Setup packs later versions of its own, unsigned:
    # it is handed none of that, and not whether signing is set up. The one
    # variable it reads names the signer to expect, which is no secret and
    # signs nothing.
    proves = standalone[standalone.index("Install, update and remove the app with Setup") :]
    proves = proves[: proves.index("\n\n")]
    assert not [setting for setting in (*pack.SIGNING, pack.SIGNING_SET_UP) if setting in proves]
    assert not [variable for variable in variables if variable in proves]
    assert re.findall(r"vars\.(\w+)", proves) == ["LOCAL_EXECUTOR_WINDOWS_SIGNER_THUMBPRINT"]
    assert standalone.count("vars.") == 2 * len(pack.SIGNING) + 1
    # Neither workflow that calls this one passes anything but the release.
    for caller in (CI, RELEASE):
        called = _workflow(caller)
        assert "SIGN" not in called and "vars." not in called


def _told_to_the_build(run: dict[str, object]) -> dict[str, str]:
    """What the step that makes Setup is told in `run` besides the signing
    settings: whether signing is set up, and the default branch's name. As
    text, which is what a step's environment holds."""
    pack = _pack_script()
    told = _the_steps_environment(run, [pack.SIGNING_SET_UP, pack.DEFAULT_BRANCH])
    return {name: _Expression._text(value) for name, value in told.items()}


@pytest.mark.parametrize(
    ("variables", "set_up"),
    [
        ({}, "false"),
        ({"LOCAL_EXECUTOR_WINDOWS_SIGN_PARAMS": ""}, "false"),
        ({"LOCAL_EXECUTOR_WINDOWS_SIGN_PARAMS": "/a /fd SHA256"}, "true"),
        ({"LOCAL_EXECUTOR_WINDOWS_SIGN_TEMPLATE": "sign {{file}}"}, "true"),
        ({"LOCAL_EXECUTOR_WINDOWS_TRUSTED_SIGNING_FILE": "metadata.json"}, "true"),
        # Not a signing setting: it names who is expected to have signed.
        ({"LOCAL_EXECUTOR_WINDOWS_SIGNER_THUMBPRINT": "A1" * 20}, "false"),
    ],
)
def test_every_build_is_told_whether_signing_is_set_up_and_never_how(
    variables: dict[str, str], set_up: str
) -> None:
    """True or false, whichever kind of run it is: a pull request's build
    is told as much as a release's, and from that word alone nothing can
    be signed."""
    pack = _pack_script()
    for event, ref, release in (
        ("release", f"refs/tags/{_A_RELEASE}", _A_RELEASE),
        ("workflow_dispatch", "refs/heads/dev", _A_RELEASE),
        ("pull_request", "refs/pull/17659/merge", ""),
    ):
        run = _a_run(event, ref=ref, release=release)
        run["vars"] = variables

        told = _told_to_the_build(run)

        assert told == {pack.SIGNING_SET_UP: set_up, pack.DEFAULT_BRANCH: "master"}, event
        assert not [held for held in variables.values() if held and held in told.values()]


@pytest.mark.parametrize(
    ("run", "made", "why"),
    [
        (_a_run("release", ref=f"refs/tags/{_A_RELEASE}", release=_A_RELEASE), True, "a release"),
        (
            _a_run("workflow_dispatch", release=_A_RELEASE),
            True,
            "started by hand on the default branch, for a release that exists",
        ),
        (
            _a_run("workflow_dispatch", ref="refs/heads/dev", release=_A_RELEASE),
            False,
            "started by hand on dev, as the runbook's recovery once said to",
        ),
        (
            _a_run("workflow_dispatch", ref="refs/heads/a-fix", release=_A_RELEASE),
            False,
            "started by hand on a branch with a fix",
        ),
        (
            _a_run("pull_request", ref="refs/pull/17659/merge", release=_A_RELEASE),
            False,
            "a pull request that changed its caller to pass a release",
        ),
        (_a_run("pull_request", ref="refs/pull/17659/merge"), True, "a pull request"),
        (_a_run("push", ref="refs/heads/dev"), True, "a push to a branch"),
        (_a_run("workflow_dispatch", ref="refs/heads/dev"), True, "CI started by hand"),
    ],
)
def test_a_build_for_a_release_that_is_handed_no_signing_settings_stops_at_the_pack_step(
    run: dict[str, object], made: bool, why: str
) -> None:
    """With the repository set up to sign. The step's environment is worked
    out from the workflow's own expressions for each kind of run, and the
    pack script is asked what it does with it: a build that would attach
    an unsigned Setup, package and feed to a release is not made, and is
    told to start on the default branch."""
    pack = _pack_script()
    environ = {
        name: _Expression._text(value)
        for name, value in {**_handed_to_the_build(run), **_told_to_the_build(run)}.items()
    }
    inputs = run["inputs"]
    assert isinstance(inputs, dict)
    release = inputs["release"] or None

    refused = pack.unsigned_release(release, pack.signing_options(environ), environ)

    assert (refused is None) is made, why
    if refused is not None:
        assert f"--ref master -f tag={release}" in refused
    # The step runs the script, which asks before it does anything else.
    script = (ROOT / "scripts" / "pack_windows_setup.py").read_text(encoding="utf-8")
    main = script[script.index("def main() -> None:") :]
    asks = main.index("    refused = unsigned_release(args.release, signing)\n")
    assert asks < main.index("shutil.rmtree(work)") < main.index("fetch_vpk(work)")
    assert "        raise SystemExit(refused)\n" in main[asks:]


def test_with_nothing_set_up_to_sign_with_a_run_by_hand_on_any_branch_is_built() -> None:
    """As every build is so far: unsigned, and attached."""
    pack = _pack_script()
    run = _a_run("workflow_dispatch", ref="refs/heads/dev", release=_A_RELEASE)
    run["vars"] = {}
    environ = {
        name: _Expression._text(value)
        for name, value in {**_handed_to_the_build(run), **_told_to_the_build(run)}.items()
    }

    assert pack.unsigned_release(_A_RELEASE, pack.signing_options(environ), environ) is None


def test_the_expressions_are_read_as_github_reads_them() -> None:
    """The reader above, held to what GitHub documents of its
    expressions."""
    contexts = {"github": {"event_name": "Release", "ref": "refs/heads/master"}, "inputs": {}}

    def value(text: str) -> object:
        return _Expression.value(text, contexts)

    assert value("github.event_name == 'release'") is True, "without regard to case"
    assert value("github.event_name != 'release'") is False
    assert value("inputs.release != ''") is False, "a name that isn't there is null, as ''"
    assert value("'a' && 'b'") == "b" and value("'' && 'b'") == ""
    assert value("'a' || 'b'") == "a" and value("'' || 'b'") == "b"
    assert value("'' && 'b' || 'c'") == "c", "&& binds before ||"
    assert value("'a' == 'a' && ('' || 'd')") == "d"
    assert value("github.ref == format('refs/heads/{0}', 'master')") is True
    assert value("format('{0}-{1}', 'it''s', github.ref)") == "it's-refs/heads/master"
    assert value("!github.nothing") is True
    with pytest.raises(AssertionError):
        value("github.ref ==")
    with pytest.raises(AssertionError):
        value("contains(github.ref, 'x')")


def test_the_later_version_for_trying_an_update_never_reaches_a_release() -> None:
    """It is kept for a build that is for no release, under a name the job
    that attaches doesn't fetch."""
    standalone = _workflow(STANDALONE)
    release = _workflow(RELEASE)

    kept = standalone[standalone.index("Keep a later version to try an update with") :]
    assert "        if: runner.os == 'Windows' && inputs.release == ''\n" in kept
    assert "          name: local-executor-try-an-update-${{ matrix.target }}\n" in kept
    assert "pattern: local-executor-standalone-*" in _job(release, "attach")
    assert "try-an-update" not in release


def test_the_windows_apps_files_are_held_to_the_build_jobs_hashes_too() -> None:
    release = _workflow(RELEASE)
    standalone = _workflow(STANDALONE)
    build = _job(standalone, "build")
    attach = _job(release, "attach")

    for what in ("setup", "package", "feed"):
        name = f"windows-x86_64-{what}"
        assert f"        value: ${{{{ jobs.build.outputs.{name} }}}}" in standalone
        assert f"      {name}: ${{{{ steps.setup-sum.outputs.{what} }}}}" in build
        assert f"${{{{ needs.build.outputs.{name} }}}}" in attach
        assert f'"$WINDOWS_X86_64_{what.upper()}"' in attach
    pack = _pack_script()
    assert f"cat {pack.SETUP}.sha256" in build and f"cat {pack.FEED}.sha256" in build
    assert f"{pack.PACK_ID}-*-{pack.CHANNEL}-full.nupkg.sha256" in build
