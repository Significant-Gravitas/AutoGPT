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
WORKFLOW = ROOT.parent / ".github" / "workflows" / WORKFLOW_NAME
RUNBOOK = ROOT / "docs" / "RELEASE_RUNBOOK.md"


def _workflow() -> str:
    """The workflow's text. It lives in the repository around the package,
    which an sdist or a copy of local_executor/ alone doesn't have."""
    if not WORKFLOW.is_file():
        pytest.skip("this copy of the package has no repository around it")
    return WORKFLOW.read_text(encoding="utf-8")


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


def test_the_tag_and_the_commit_are_checked_before_anything_is_built() -> None:
    """A tag that names another version, or a commit no branch reviewed,
    stops the run before the build backend runs, and long before PyPI."""
    build = _job(_workflow(), "build")

    tag_check = build.index('"$GITHUB_REF_NAME" != "local-executor-v$VERSION"')
    branch_check = build.index("compare/$branch...$GITHUB_SHA")
    assert tag_check < branch_check < build.index("python -m build")
