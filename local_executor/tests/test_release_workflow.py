"""The release workflow, the build it runs and the runbook stay in step.

A release puts programs on people's computers, so what the workflows may
do, and in which order, is held here: a change to one of them that drops a
check, widens a permission or lets something unpinned into a build fails a
test and is seen in review.

The builds themselves are proven where they are made: every change to the
companion builds each download and runs it
(.github/workflows/local-executor-standalone.yml, scripts/check_standalone.py).
"""

from __future__ import annotations

import importlib.util
import os
import re
import struct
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
RUNBOOK = ROOT / "docs" / "RELEASE_RUNBOOK.md"
PINS = ROOT / "packaging" / "standalone"
ENVIRONMENT = "local-executor-release"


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


# ── Who may release, and when ────────────────────────────────────────────────


def test_only_the_release_job_can_write_to_the_repository() -> None:
    """Making a release takes `contents: write`. The jobs that build run
    PyInstaller and the programs it made, so none of them may hold it,
    however the permission is spelled, and no job proves itself to another
    service."""
    release = _workflow(RELEASE)
    standalone = _workflow(STANDALONE)

    assert re.search(r"^      contents: write\b", _job(release, "release"), re.MULTILINE)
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
    assert "secrets" not in standalone


def test_only_a_pushed_tag_publishes() -> None:
    """A run started by hand is a rehearsal. Publishing from one would skip
    the check of the tag: whatever version pyproject.toml has on a branch
    (a `.dev0`, say) would go out with no tag naming it."""
    release = _workflow(RELEASE)

    assert re.search(r'^  push:\n    tags:\n      - "local-executor-v\*"$', release, re.MULTILINE)
    assert re.search(r"^    if: github\.event_name == 'push'$", _job(release, "release"), re.M)
    assert "inputs." not in release
    assert re.search(r"^  workflow_dispatch:\n\n", release, re.MULTILINE)


def test_the_release_waits_for_the_environments_reviewers() -> None:
    """The environment is what decides whether a release goes out, and the
    runbook sets it up before the first tag: GitHub makes an environment a
    job names when there is none, with no reviewers."""
    release = _workflow(RELEASE)
    runbook = RUNBOOK.read_text(encoding="utf-8")

    job = _job(release, "release")
    assert re.search(rf"^    environment:\n      name: {ENVIRONMENT}$", job, re.MULTILINE)
    assert f"`{ENVIRONMENT}`" in runbook
    reviewers = runbook.index("**Required reviewers:**")
    tag_rule = runbook.index("add a tag ruleset")
    assert max(reviewers, tag_rule) < runbook.index("git push origin local-executor-v")
    assert not re.search(r"git (tag|push origin) v\d", runbook)


def test_the_tag_the_commit_and_the_environment_are_checked_before_anything_is_built() -> None:
    """A tag that names another version, a commit on neither branch, or an
    environment with nobody to approve stops the run before a build starts,
    and so before the release job could make the environment itself."""
    release = _workflow(RELEASE)
    check = _job(release, "check")

    tag_check = check.index('"$GITHUB_REF_NAME" != "local-executor-v$VERSION"')
    branch_check = check.index("compare/$branch...$GITHUB_SHA")
    environment_check = check.index(f"environments/{ENVIRONMENT}")
    assert tag_check < branch_check < environment_check
    assert "required_reviewers" in check[environment_check:]
    # On the branch already, or behind its head: nothing ahead of it or apart.
    assert re.findall(r'"\$status" = "(\w+)"', check) == ["identical", "behind"]
    assert "for branch in dev master; do" in check
    assert re.search(r"^    needs: check$", _job(release, "build"), re.MULTILINE)
    assert re.search(r"^    needs: \[check, build\]$", _job(release, "release"), re.MULTILINE)


def test_the_release_is_a_prerelease_for_the_pushed_tag_and_never_the_latest() -> None:
    """The repository's "latest" release is the platform's, which its own
    workflows and the version bump read. The companion's is a pre-release
    under its own prefix, made for a tag that exists, and one that is there
    already is never replaced."""
    publish = _job(_workflow(RELEASE), "release")

    command = publish[publish.index('gh release create "$GITHUB_REF_NAME"') :]
    for option in ("--verify-tag", "--prerelease", "--latest=false"):
        assert option in command
    for replaces in ("--clobber", "gh release upload", "gh release edit", "gh release delete"):
        assert replaces not in publish


# ── What goes into a build ───────────────────────────────────────────────────


def test_ci_and_the_release_run_the_same_build() -> None:
    """One workflow builds, and both call it: what a pull request proved is
    what a tag builds. `$/` is this repository at the commit that is
    running, so a tag's release runs the build of the tagged commit."""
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


# ── What is released is what was built ───────────────────────────────────────


def test_what_is_released_is_what_the_build_jobs_hashed() -> None:
    """The release job fetches the archives by an artifact's name. It holds
    them to the hashes the build jobs gave, each for its own archive, and
    stops for a file none of them hashed."""
    release = _workflow(RELEASE)
    standalone = _workflow(STANDALONE)
    build = _job(standalone, "build")
    publish = _job(release, "release")

    for target in _build_script().TARGETS:
        assert f"        value: ${{{{ jobs.build.outputs.{target} }}}}" in standalone
        assert f"      {target}: ${{{{ steps.sum.outputs.{target} }}}}" in build
        assert f"${{{{ needs.build.outputs.{target} }}}}" in publish
    # Each build is run before its hash is given out or its file kept.
    ran = build.index("scripts/check_standalone.py")
    assert ran < build.index('>> "$GITHUB_OUTPUT"', ran) < build.index("actions/upload-artifact@")
    checked = publish.index("sha256sum --check --strict")
    assert publish.index("actions/download-artifact@") < checked
    assert checked < publish.index("gh release create")
    assert "holds a file no build job hashed" in publish
