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
import re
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
    for workflow in (release, standalone):
        top_level = re.search(r"^permissions:\n((?:  .*\n)+)", workflow, re.MULTILINE)
        assert top_level and top_level.group(1).split() == ["contents:", "read"]
        assert not re.search(r"^\s*id-token\s*:", workflow, re.MULTILINE)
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
    # A Python uv downloads and checks, and no uv.toml of the machine's.
    assert script.count('"--no-config"') == 3
    assert '"--managed-python"' in script
    assert "cache:" not in build


def test_every_package_in_the_build_has_a_hash() -> None:
    locked = (PINS / "requirements.txt").read_text(encoding="utf-8")

    packages = re.findall(r"^[A-Za-z0-9._-]+==\S+.*\\$", locked, re.MULTILINE)
    hashed = re.findall(r"^[A-Za-z0-9._-]+==.*\\\n    --hash=sha256:", locked, re.MULTILINE)
    assert len(packages) > 20
    assert len(hashed) == len(packages)
    # Nothing named without a version, which --require-hashes would refuse
    # only when the build runs.
    for line in locked.splitlines():
        if line and not line.startswith(("#", " ")):
            assert re.match(r"^[A-Za-z0-9._-]+==\S+", line), line


def _locked_names() -> set[str]:
    locked = (PINS / "requirements.txt").read_text(encoding="utf-8")
    return {name.lower() for name in re.findall(r"^([A-Za-z0-9._-]+)==", locked, re.MULTILINE)}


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


def test_the_download_does_not_carry_computer_uses_driver() -> None:
    """cua-driver is larger than the rest of the download put together, and
    only computer use, which is off unless a person turns it on, needs it."""
    assert "cua-driver" not in _locked_names()
    assert "cua_driver" not in (PINS / "autogpt-shim.spec").read_text(encoding="utf-8")


def test_a_package_with_no_licence_text_stops_the_build(tmp_path: Path) -> None:
    """The download hands every package on, and their licences ask for
    their notice to go with them. A wheel that ships none (two of pyobjc's)
    has its text kept beside the pins; a package with neither must not go
    out with only its name."""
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


def test_each_kept_licence_text_is_for_a_version_the_build_pins() -> None:
    """Kept by name and version, so that a new version of the package has
    its licence looked at again and an old text isn't handed on with it."""
    locked = (PINS / "requirements.txt").read_text(encoding="utf-8")
    pinned = {
        f"{name.lower()}-{version}"
        for name, version in re.findall(r"^([A-Za-z0-9._-]+)==(\S+)", locked, re.MULTILINE)
    }
    kept = sorted(path.name for path in (PINS / "notices").iterdir())

    assert kept
    for package in kept:
        assert package in pinned, f"{package} is not a version requirements.txt pins"
        assert any((PINS / "notices" / package).iterdir()), package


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
