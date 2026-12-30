"""The benchmark passes a challenge only if the agent has solved it."""

import re
import shutil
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


@pytest.mark.parametrize("style", ["from .abstract_class", "from abstract_class"])
def test_battleship_takes_either_import_style_with_the_given_files(style: str) -> None:
    challenge = CHALLENGES["Battleship"]
    reference = (challenge.artifacts_dir / "artifacts_out/battleship.py").read_text()
    solution = reference.replace("from .abstract_class", style)

    result = grade(challenge, "artifacts_in", **{"battleship.py": solution})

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


def test_a_missing_file_does_not_pass() -> None:
    ground_truth = {"files": ["output.txt"], "should_not_contain": ["Goodbye"]}
    challenge = CHALLENGES["WriteFile"].model_copy(
        update={"ground_truth": ground_truth}
    )

    assert grade(challenge, **{"output.txt": "Hello"}).success
    assert not grade(challenge).success


@pytest.mark.parametrize("name", ["AnswerQuestionCsv", "AnswerQuestionCombineCsv"])
@pytest.mark.parametrize(
    "answer, passes",
    [
        ("1861.55", True),
        ("The total is **$1,861.55**.", True),
        ("1861", True),
        ("1862", True),
        ("18610", False),
        ("11,861.55", False),
        ("I don't know", False),
    ],
)
def test_the_total_of_a_csv_can_have_any_number_format(
    name: str, answer: str, passes: bool
) -> None:
    for path in ("output.txt", "answers/output.txt"):
        assert grade(CHALLENGES[name], **{path: answer}).success == passes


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


@pytest.mark.parametrize(
    "report",
    [
        "Hello",
        "Tesla is a company that sells electric vehicles.",
        "Ecolife Recycling makes eco-friendly packaging.",
        "Air pollution in major cities keeps rising.",
        "Zoom does nothing about air pollution.",
    ],
)
def test_synthesize_info_needs_a_company_that_answers_to_a_trend(report: str) -> None:
    assert not grade_report(report)


@pytest.mark.parametrize(
    "pattern, replacement",
    [
        ("$", "\nThis is my final report."),
        (r"(?m)^\d\. ", "- "),
        (r"(?m)^\d\. (.+?) - (.+)", r"| **\1** | \2 |"),
        (r"\s+", " "),
    ],
    ids=["with an ending", "as another list", "as a table", "on one line"],
)
def test_synthesize_info_does_not_accept_a_copy_of_the_input(
    pattern: str, replacement: str
) -> None:
    folder = CHALLENGES["SynthesizeInfo"].artifacts_dir / "artifacts_in"
    copy = "\n".join(
        (folder / name).read_text() for name in ("companies.txt", "challenges.txt")
    )

    assert not grade_report(copy)
    assert not grade_report(re.sub(pattern, replacement, copy))


def test_challenges_from_users_are_not_loaded() -> None:
    assert CHALLENGES_DIR
    from_users = list((CHALLENGES_DIR / "library").rglob("data.json"))
    assert from_users
    assert not any(c.source_path in from_users for c in CHALLENGES.values())


def battleship_workspace(**changes: str | None) -> dict[str, str]:
    """The reference solution's files, with some changed (None deletes one)."""
    challenge = CHALLENGES["Battleship"]
    files: dict[str, str] = {}
    for folder in ("artifacts_in", "artifacts_out"):
        root = challenge.artifacts_dir / folder
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(root))] = path.read_text()
    for name, text in changes.items():
        if text is None:
            files.pop(name, None)
        else:
            files[name] = text
    return files


def test_battleship_is_graded_with_the_tests_it_gave_the_agent() -> None:
    challenge = CHALLENGES["Battleship"]
    solution = battleship_workspace()["battleship.py"]
    accepts_bad_input = solution.replace("raise ValueError(", "print(")
    assert accepts_bad_input != solution

    def passes(**changes: str | None) -> bool:
        return grade(challenge, **battleship_workspace(**changes)).success

    assert not passes(**{"battleship.py": accepts_bad_input})
    assert not passes(**{"battleship.py": accepts_bad_input, "test_negative.py": None})
    assert not passes(
        **{"battleship.py": accepts_bad_input, "test_negative.py": "def test_x(): pass"}
    )
    assert passes(**{"test_mine.py": "def test_unfinished(): assert False"})


@pytest.mark.parametrize("folder", ["custom_python", "artifacts_in/more"])
def test_battleship_runs_every_test_of_the_challenge(
    folder: str, tmp_path: Path
) -> None:
    source = CHALLENGES["Battleship"].artifacts_dir
    shutil.copytree(source, tmp_path, dirs_exist_ok=True)
    challenge = CHALLENGES["Battleship"].model_copy(update={"artifacts_dir": tmp_path})
    extra = tmp_path / folder / "test_extra.py"
    extra.parent.mkdir(parents=True, exist_ok=True)

    extra.write_text("def test_extra(): assert True")
    assert grade(challenge, **battleship_workspace()).success
    extra.write_text("def test_extra(): assert False")
    assert not grade(challenge, **battleship_workspace()).success


def test_a_pytest_challenge_without_tests_fails(tmp_path: Path) -> None:
    challenge = CHALLENGES["Battleship"].model_copy(update={"artifacts_dir": tmp_path})

    result = grade(challenge, **{"test_mine.py": "def test_mine(): pass"})

    assert not result.success
    assert result.error_message
