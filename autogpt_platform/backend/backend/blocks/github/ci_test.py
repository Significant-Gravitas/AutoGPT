from itertools import chain, repeat
from unittest import mock

import pytest

from backend.blocks.github import ci
from backend.blocks.github._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.github.ci import (
    MAX_MATCHED_LINE_LENGTH,
    MAX_MATCHED_LINES,
    SEARCH_TIMEOUT_SECONDS,
    GithubGetCIResultsBlock,
)
from backend.util.user_regex import MAX_PATTERN_LENGTH

CHECK_RUNS = [
    {"name": "lint", "output_text": "starting\nerror: unused import\ndone"},
    {"name": "test", "output_text": ""},
]


class _RecordingPattern:
    """Stands in for a compiled pattern: records each search's timeout and
    advances the test's clock by ``seconds_per_search``."""

    def __init__(
        self,
        clock: "_Clock | None" = None,
        seconds_per_search: float = 0.0,
        raises: type[Exception] | None = None,
    ):
        self.timeouts: list[float] = []
        self.clock = clock
        self.seconds_per_search = seconds_per_search
        self.raises = raises

    def search(self, line: str, *, timeout: float) -> None:
        self.timeouts.append(timeout)
        if self.clock:
            self.clock.now += self.seconds_per_search
        if self.raises:
            raise self.raises


class _Clock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now


@pytest.mark.asyncio
async def test_search_in_logs_finds_matching_lines_with_context():
    matched, truncated = await GithubGetCIResultsBlock.search_in_logs(
        CHECK_RUNS, r"ERROR:"
    )

    assert matched == [
        {
            "check_name": "lint",
            "line_number": 2,
            "line": "error: unused import",
            "context": ["starting", "error: unused import", "done"],
        }
    ]
    assert not truncated


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lines_per_run, last_match, cut",
    [
        ([MAX_MATCHED_LINES], ("run-0", MAX_MATCHED_LINES), False),
        ([MAX_MATCHED_LINES + 1], ("run-0", MAX_MATCHED_LINES), True),
        ([MAX_MATCHED_LINES - 3, 10], ("run-1", 3), True),
    ],
)
async def test_search_in_logs_stops_at_the_maximum_number_of_matches(
    mocker, lines_per_run, last_match, cut
):
    mocker.patch("backend.blocks.github.ci.monotonic", _Clock().monotonic)
    check_runs = [
        {"name": f"run-{i}", "output_text": "\n".join(["a"] * count)}
        for i, count in enumerate(lines_per_run)
    ]

    matched, truncated = await GithubGetCIResultsBlock.search_in_logs(check_runs, ".")

    assert len(matched) == MAX_MATCHED_LINES
    assert (matched[-1]["check_name"], matched[-1]["line_number"]) == last_match
    assert truncated is cut


@pytest.mark.asyncio
async def test_search_in_logs_running_out_of_time_past_the_cap_flags_the_capped_result(
    mocker,
):
    # The deadline read and the first MAX_MATCHED_LINES searches see time left.
    mocker.patch(
        "backend.blocks.github.ci.monotonic",
        side_effect=chain(
            [0.0] * (MAX_MATCHED_LINES + 1), repeat(SEARCH_TIMEOUT_SECONDS)
        ),
    )
    check_run = {
        "name": "lint",
        "output_text": "\n".join(["a"] * (MAX_MATCHED_LINES + 2)),
    }

    matched, truncated = await GithubGetCIResultsBlock.search_in_logs([check_run], ".")

    assert len(matched) == MAX_MATCHED_LINES
    assert truncated


@pytest.mark.asyncio
@pytest.mark.parametrize("extra, cut", [(0, False), (1, True)])
async def test_search_in_logs_truncates_long_lines_and_their_context(
    mocker, extra, cut
):
    mocker.patch("backend.blocks.github.ci.monotonic", _Clock().monotonic)
    line = "x" * (MAX_MATCHED_LINE_LENGTH + extra)
    check_run = {"name": "lint", "output_text": "\n".join([line] * 3)}

    matched, truncated = await GithubGetCIResultsBlock.search_in_logs([check_run], "x")

    capped = "x" * MAX_MATCHED_LINE_LENGTH
    assert [match["line"] for match in matched] == [capped] * 3
    assert matched[1]["context"] == [capped] * 3
    assert truncated is cut


@pytest.mark.asyncio
async def test_search_in_logs_flags_a_cut_context_line(mocker):
    mocker.patch("backend.blocks.github.ci.monotonic", _Clock().monotonic)
    long_line = "x" * (MAX_MATCHED_LINE_LENGTH + 1)
    check_run = {"name": "lint", "output_text": "\n".join([long_line, "error"])}

    matched, truncated = await GithubGetCIResultsBlock.search_in_logs(
        [check_run], "error"
    )

    assert [match["line"] for match in matched] == ["error"]
    assert truncated


@pytest.mark.asyncio
async def test_search_in_logs_shares_one_time_budget_across_the_lines(mocker):
    clock = _Clock()
    mocker.patch("backend.blocks.github.ci.monotonic", clock.monotonic)
    pattern = _RecordingPattern(clock, seconds_per_search=SEARCH_TIMEOUT_SECONDS / 2)
    mocker.patch("backend.blocks.github.ci.compile_user_regex", return_value=pattern)

    # The lint check has three lines: each search gets what the last left,
    # and the third is refused before it's searched
    with pytest.raises(ValueError, match="timed out"):
        await GithubGetCIResultsBlock.search_in_logs(CHECK_RUNS[:1], "error")

    assert pattern.timeouts == [SEARCH_TIMEOUT_SECONDS, SEARCH_TIMEOUT_SECONDS / 2]


@pytest.mark.asyncio
async def test_search_in_logs_stops_once_the_time_is_used_up(mocker):
    mocker.patch.object(ci, "SEARCH_TIMEOUT_SECONDS", 0)

    with pytest.raises(ValueError, match="timed out"):
        await GithubGetCIResultsBlock.search_in_logs(CHECK_RUNS, "error")


@pytest.mark.asyncio
async def test_search_in_logs_surfaces_a_regex_timeout_as_an_input_error(mocker):
    mocker.patch(
        "backend.blocks.github.ci.compile_user_regex",
        return_value=_RecordingPattern(raises=TimeoutError),
    )

    with pytest.raises(ValueError, match="timed out"):
        await GithubGetCIResultsBlock.search_in_logs(CHECK_RUNS, "error")


@pytest.mark.asyncio
async def test_search_in_logs_reports_an_invalid_pattern():
    with pytest.raises(ValueError, match="Invalid search pattern"):
        await GithubGetCIResultsBlock.search_in_logs(CHECK_RUNS, "(")


@pytest.mark.asyncio
async def test_search_in_logs_rejects_an_oversized_pattern_before_compiling(mocker):
    compile_pattern = mocker.patch("backend.util.user_regex.regex.compile")

    with pytest.raises(ValueError, match="too large"):
        await GithubGetCIResultsBlock.search_in_logs(
            CHECK_RUNS, "a" * (MAX_PATTERN_LENGTH + 1)
        )

    compile_pattern.assert_not_called()


def _run(conclusion: str | None, status: str = "completed") -> dict:
    return {"id": 1, "name": "check", "status": status, "conclusion": conclusion}


async def _outputs(check_runs: list[dict], search_pattern: str = "") -> dict:
    block = GithubGetCIResultsBlock()
    with mock.patch.object(
        GithubGetCIResultsBlock,
        "get_ci_results",
        mock.AsyncMock(
            return_value={"check_runs": check_runs, "total_count": len(check_runs)}
        ),
    ):
        input_data = block.Input(
            repo="owner/repo",
            target="abc123def",
            credentials=TEST_CREDENTIALS_INPUT,
            search_pattern=search_pattern,
        )
        return {
            name: value
            async for name, value in block.run(input_data, credentials=TEST_CREDENTIALS)
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conclusions",
    [
        ["cancelled"],
        ["success", "cancelled"],
        ["success", "stale"],
        ["success", "startup_failure"],
        ["success", "action_required"],
        ["success", "timed_out"],
        ["success", "failure"],
        ["success", None],
    ],
)
async def test_non_passing_conclusion_is_failure(conclusions):
    out = await _outputs([_run(c) for c in conclusions])
    assert out["overall_status"] == "completed"
    assert out["overall_conclusion"] == "failure"
    assert out["failed_checks"] == 1
    assert out["passed_checks"] + out["failed_checks"] == out["total_checks"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conclusions",
    [["success"], ["success", "skipped"], ["success", "neutral"]],
)
async def test_passing_conclusions_are_success(conclusions):
    out = await _outputs([_run(c) for c in conclusions])
    assert out["overall_conclusion"] == "success"
    assert out["failed_checks"] == 0
    assert out["passed_checks"] == len(conclusions)


@pytest.mark.asyncio
async def test_in_progress_run_is_pending_and_not_counted_as_failed():
    out = await _outputs([_run("success"), _run(None, status="in_progress")])
    assert out["overall_status"] == "pending"
    assert out["overall_conclusion"] == "pending"
    assert out["failed_checks"] == 0
    assert out["passed_checks"] == 1


@pytest.mark.asyncio
async def test_run_reports_a_deeply_nested_log_search_as_an_input_error():
    with pytest.raises(ValueError, match="Invalid search pattern: .*nested too deeply"):
        await _outputs([], "(" * 3000)
