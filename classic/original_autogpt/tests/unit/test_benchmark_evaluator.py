"""The benchmark passes a challenge only if the agent has solved it."""

from pathlib import Path

import pytest

from direct_benchmark.challenge_loader import ChallengeLoader, find_challenges_dir
from direct_benchmark.evaluator import Evaluator
from direct_benchmark.models import Challenge, ChallengeResult

CHALLENGES_DIR = find_challenges_dir()
assert CHALLENGES_DIR
CHALLENGES = {c.name: c for c in ChallengeLoader(CHALLENGES_DIR).load_all()}


def grade(challenge: Challenge, *folders: str, **files: str) -> ChallengeResult:
    """Grade a workspace with the files of these folders of the challenge in it."""
    for folder in folders:
        root = challenge.artifacts_dir / folder
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = path.read_text(errors="replace")
    result = ChallengeResult(
        challenge_name=challenge.name, config_name="", output_files=files
    )
    return Evaluator().evaluate(result, challenge)


def grade_report(text: str) -> bool:
    result = grade(CHALLENGES["SynthesizeInfo"], "artifacts_in", **{"output.txt": text})
    return result.success


@pytest.mark.parametrize("name", sorted(CHALLENGES))
def test_doing_nothing_does_not_pass(name: str) -> None:
    assert not grade(CHALLENGES[name], "artifacts_in").success


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name, c in CHALLENGES.items()
        if (c.artifacts_dir / "artifacts_out").exists()
    ),
)
def test_the_reference_solution_passes(name: str) -> None:
    result = grade(CHALLENGES[name], "artifacts_in", "artifacts_out")
    assert result.success, result.error_message


@pytest.mark.parametrize("eval_type", ["file", "python", "llm"])
def test_a_challenge_that_checks_nothing_fails(eval_type: str, tmp_path: Path) -> None:
    challenge = CHALLENGES["WriteFile"].model_copy(
        update={
            "artifacts_dir": tmp_path,
            "ground_truth": {"files": ["output.txt"], "eval": {"type": eval_type}},
        }
    )

    result = grade(challenge, **{"output.txt": "Hello"})

    assert not result.success
    assert result.error_message


@pytest.mark.parametrize(
    "report",
    [
        "Tesla fights rising air pollution in major cities with its electric cars.",
        "## Duolingo\n\n- Trend: loss of linguistic diversity\n- Answer: courses",
        "1. Rising levels of air pollution in major cities.\n"
        "   - Tesla: electric cars have no exhaust\n",
        "1. Tesla - Electric vehicles, Solar panels, Energy storage\n"
        "Its electric vehicles reduce air pollution in cities.",
        "| Company | Trend |\n|---|---|\n| Zoom | The Remote Work revolution |",
    ],
    ids=["sentence", "sections", "quoted trend", "quoted company", "table"],
)
def test_synthesize_info_accepts_reports_in_any_format(report: str) -> None:
    assert grade_report(report)


def test_synthesize_info_needs_a_company_that_answers_to_a_trend() -> None:
    assert CHALLENGES_DIR
    given = CHALLENGES["SynthesizeInfo"].artifacts_dir / "artifacts_in"
    companies, trends = (
        (given / name).read_text() for name in ("companies.txt", "challenges.txt")
    )

    assert not grade_report("Hello")
    assert not grade_report("Tesla is a company that sells electric vehicles.")
    assert not grade_report("Air pollution in major cities keeps rising.")
    assert not grade_report("Zoom does nothing about air pollution.")
    assert not grade_report(f"{companies}\n{trends}")
    assert not grade_report(f"{companies}\n{trends}\nThis is my final report.")


def test_challenges_from_users_are_not_loaded() -> None:
    assert CHALLENGES_DIR
    from_users = list((CHALLENGES_DIR / "library").rglob("data.json"))
    assert from_users
    assert not any(c.source_path in from_users for c in CHALLENGES.values())
