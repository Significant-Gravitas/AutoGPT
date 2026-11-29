"""The release workflow and the runbook that describes it stay in step.

PyPI's trusted publishing trusts one workflow file, in one repository,
running in one environment. Those three names are typed into PyPI once, from
the runbook, and nothing else checks them: a renamed file or environment
publishes nothing until somebody works out why.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_NAME = "local-executor-release.yml"
WORKFLOWS = ROOT.parent / ".github" / "workflows"
RUNBOOK = ROOT / "docs" / "RELEASE_RUNBOOK.md"


def _workflow() -> str:
    """The workflow's text. It lives in the repository around the package,
    which an sdist or a copy of local_executor/ alone doesn't have: only
    then is there nothing to check. In the repository, a workflow that
    isn't under this name is the very break these tests are for."""
    if not WORKFLOWS.is_dir():
        pytest.skip("this copy of the package has no repository around it")
    assert (WORKFLOWS / WORKFLOW_NAME).is_file(), (
        f"{WORKFLOW_NAME} is gone or renamed: PyPI trusts the workflow under that name"
    )
    return (WORKFLOWS / WORKFLOW_NAME).read_text(encoding="utf-8")


def _job(workflow: str, name: str) -> str:
    """One job's lines, from its key to the next job's."""
    found = re.search(rf"^  {re.escape(name)}:\n(?:(?:    .*)?\n)+", workflow, re.MULTILINE)
    assert found, f"no job named {name}"
    return found.group(0)


def _publisher_field(runbook: str, field: str) -> str:
    """What the runbook says to type into one field of PyPI's publisher form."""
    found = re.search(rf"\*\*{re.escape(field)}:\*\* `([^`]+)`", runbook)
    assert found, f"the runbook names no {field}"
    return found.group(1)


def test_the_runbook_gives_pypi_the_names_the_workflow_has() -> None:
    workflow = _workflow()
    runbook = RUNBOOK.read_text(encoding="utf-8")

    assert _publisher_field(runbook, "PyPI project name") == "autogpt-local-executor"
    assert _publisher_field(runbook, "Owner") == "Significant-Gravitas"
    assert _publisher_field(runbook, "Repository name") == "AutoGPT"
    assert _publisher_field(runbook, "Workflow filename") == WORKFLOW_NAME

    environment = _publisher_field(runbook, "Environment name")
    publish = _job(workflow, "publish")
    assert re.search(rf"^    environment:\n      name: {re.escape(environment)}$", publish, re.M)


def test_only_the_publish_job_can_prove_itself_to_pypi() -> None:
    """`id-token: write` is what PyPI trusts. The build job runs the
    package's build backend, so it must not hold it."""
    workflow = _workflow()

    assert "id-token: write" in _job(workflow, "publish")
    assert workflow.count("id-token: write") == 1
    top_level = re.search(r"^permissions:\n((?:  .*\n)+)", workflow, re.MULTILINE)
    assert top_level and top_level.group(1).split() == ["contents:", "read"]


def test_a_release_is_a_tag_and_never_a_github_release() -> None:
    """A published release in the repository notifies everyone watching it
    and starts the platform's release workflows. The companion's tag has a
    prefix of its own, which those workflows read as "not ours"."""
    workflow = _workflow()
    runbook = RUNBOOK.read_text(encoding="utf-8")

    assert re.search(r'^  push:\n    tags:\n      - "local-executor-v\*"$', workflow, re.MULTILINE)
    for creates_a_release in ("gh release", "action-gh-release", "contents: write"):
        assert creates_a_release not in workflow
    assert not re.search(r"^ +release:", workflow, re.MULTILINE)
    assert "git push origin local-executor-v0.0.1" in runbook
    assert not re.search(r"git (tag|push origin) v\d", runbook)


def test_only_a_pushed_tag_publishes() -> None:
    """A run started by hand is a rehearsal. It could publish when asked,
    which skipped the check of the tag: whatever version pyproject.toml had
    on a branch (a `.dev0`, say) went out with no tag naming it."""
    workflow = _workflow()

    assert re.search(r"^    if: github\.event_name == 'push'$", _job(workflow, "publish"), re.M)
    assert "inputs." not in workflow
    assert re.search(r"^  workflow_dispatch:\n\n", workflow, re.MULTILINE)


def test_the_tag_and_the_commit_are_checked_before_anything_is_built() -> None:
    """A tag that names another version, or a commit on neither branch,
    stops the run before the build backend runs, and long before PyPI."""
    build = _job(_workflow(), "build")

    tag_check = build.index('"$GITHUB_REF_NAME" != "local-executor-v$VERSION"')
    branch_check = build.index("compare/$branch...$GITHUB_SHA")
    assert tag_check < branch_check < build.index("python -m build")
    # On the branch already, or behind its head: nothing ahead of it or apart.
    assert re.findall(r'"\$status" = "(\w+)"', build) == ["identical", "behind"]
    assert "for branch in dev master; do" in build


def test_the_build_runs_on_tools_pinned_by_hash() -> None:
    """The tools that make the files PyPI gets, the build backend with
    them: each at one version, each file checked against a hash, and the
    build made with those and not with a newer backend fetched for it."""
    build = _job(_workflow(), "build")
    locked = (ROOT / "release-requirements.txt").read_text(encoding="utf-8")
    asked_for = (ROOT / "release-requirements.in").read_text(encoding="utf-8")

    assert "pip install --require-hashes -r release-requirements.txt" in build
    assert "python -m build --no-isolation" in build
    assert build.count("pip install") == 2  # the tools, and the smoke test's wheel
    pins = re.findall(r"^([a-z0-9-]+)==\S+$", asked_for, re.MULTILINE)
    assert pins == ["build", "hatchling", "twine"]
    for line in re.findall(r"^[a-z0-9-]+==\S+$", asked_for, re.MULTILINE):
        assert re.search(rf"^{re.escape(line)} \\\n    --hash=sha256:", locked, re.MULTILINE), line
    # Every package in the resolved file has a hash, not only those three.
    packages = re.findall(r"^[A-Za-z0-9._-]+==\S+.*\\$", locked, re.MULTILINE)
    assert len(packages) > len(pins)
    assert len(re.findall(r"^[A-Za-z0-9._-]+==.*\\\n    --hash=sha256:", locked, re.M)) == len(
        packages
    )


def test_what_is_published_is_kept_before_anything_else_is_installed() -> None:
    """The smoke test installs the package's dependencies at whatever
    versions PyPI has. The files are hashed and handed to the publish job
    before that runs beside them."""
    build = _job(_workflow(), "build")

    kept = build.index("actions/upload-artifact@")
    assert build.index("sha256sum") < kept < build.index('"$RUNNER_TEMP/smoke"')
