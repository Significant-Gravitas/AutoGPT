import logging
import re
from enum import Enum
from time import monotonic
from typing import Optional

import regex
from typing_extensions import TypedDict

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.request import HTTPClientError
from backend.util.user_regex import compile_user_regex

from ._api import get_api
from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GithubCredentials,
    GithubCredentialsField,
    GithubCredentialsInput,
)

logger = logging.getLogger(__name__)

# The search timeout is shared by every line searched in one run.
SEARCH_TIMEOUT_SECONDS = 5.0
SEARCH_TIMED_OUT = "Searching the CI logs timed out."

# Every match carries up to five context lines, so both the number of matches
# and the length of each returned line are capped.
MAX_MATCHED_LINES = 1000
MAX_MATCHED_LINE_LENGTH = 1000

# GitHub check-run conclusions that count as a pass. Everything else that is
# completed (failure, timed_out, action_required, cancelled, stale,
# startup_failure, or a missing conclusion) counts as a failure.
PASSING_CONCLUSIONS = frozenset({"success", "neutral", "skipped"})


def _is_passing(run: dict) -> bool:
    return run.get("conclusion") in PASSING_CONCLUSIONS


def _is_not_found(error: HTTPClientError) -> bool:
    # GitHub answers an unknown commit ref with 422 "No commit found for SHA";
    # any other 422 is a real validation error.
    if error.status_code == 404:
        return True
    return error.status_code == 422 and "No commit found" in str(error)


class CheckRunStatus(Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class CheckRunConclusion(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    NEUTRAL = "neutral"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    TIMED_OUT = "timed_out"
    ACTION_REQUIRED = "action_required"


class GithubGetCIResultsBlock(Block):
    class Input(BlockSchemaInput):
        credentials: GithubCredentialsInput = GithubCredentialsField("repo")
        repo: str = SchemaField(
            description="GitHub repository",
            placeholder="owner/repo",
        )
        target: str | int = SchemaField(
            description="Commit SHA or PR number to get CI results for",
            placeholder="abc123def or 123",
        )
        search_pattern: Optional[str] = SchemaField(
            description="Optional regex pattern to search for in CI logs (e.g., error messages, file names)",
            placeholder=".*error.*|.*warning.*",
            default=None,
            advanced=True,
        )
        check_name_filter: Optional[str] = SchemaField(
            description="Optional filter for specific check names (supports wildcards)",
            placeholder="*lint* or build-*",
            default=None,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        class CheckRunItem(TypedDict, total=False):
            id: int
            name: str
            status: str
            conclusion: Optional[str]
            started_at: Optional[str]
            completed_at: Optional[str]
            html_url: str
            details_url: Optional[str]
            output_title: Optional[str]
            output_summary: Optional[str]
            output_text: Optional[str]
            annotations: list[dict]

        class MatchedLine(TypedDict):
            check_name: str
            line_number: int
            line: str
            context: list[str]

        check_run: CheckRunItem = SchemaField(
            title="Check Run",
            description="Individual CI check run with details",
        )
        check_runs: list[CheckRunItem] = SchemaField(
            description="List of all CI check runs"
        )
        matched_line: MatchedLine = SchemaField(
            title="Matched Line",
            description="Line matching the search pattern with context",
        )
        matched_lines: list[MatchedLine] = SchemaField(
            description=f"The first {MAX_MATCHED_LINES:,} lines matching the search pattern across all checks, each line and context line cut to {MAX_MATCHED_LINE_LENGTH:,} characters"
        )
        truncated: bool = SchemaField(
            description="Whether a cap cut the search result, or may have: more lines matched than it returns, a returned line or context line was cut short, or the search ran out of time past the match cap before it could tell. A search that runs out of time before the cap fails with an error instead"
        )
        overall_status: str = SchemaField(
            description="Overall CI status (pending, success, failure)"
        )
        overall_conclusion: str = SchemaField(
            description="Overall CI conclusion if completed"
        )
        total_checks: int = SchemaField(description="Total number of CI checks")
        passed_checks: int = SchemaField(description="Number of passed checks")
        failed_checks: int = SchemaField(description="Number of failed checks")

    def __init__(self):
        super().__init__(
            id="8ad9e103-78f2-4fdb-ba12-3571f2c95e98",
            description="This block gets CI results for a commit or PR, with optional search for specific errors/warnings in logs.",
            categories={BlockCategory.DEVELOPER_TOOLS},
            input_schema=GithubGetCIResultsBlock.Input,
            output_schema=GithubGetCIResultsBlock.Output,
            test_input={
                "repo": "owner/repo",
                "target": "abc123def456",
                "search_pattern": "log",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("overall_status", "completed"),
                ("overall_conclusion", "success"),
                ("total_checks", 1),
                ("passed_checks", 1),
                ("failed_checks", 0),
                (
                    "check_runs",
                    [
                        {
                            "id": 123456,
                            "name": "build",
                            "status": "completed",
                            "conclusion": "success",
                            "started_at": "2024-01-01T00:00:00Z",
                            "completed_at": "2024-01-01T00:05:00Z",
                            "html_url": "https://github.com/owner/repo/runs/123456",
                            "details_url": None,
                            "output_title": "Build passed",
                            "output_summary": "All tests passed",
                            "output_text": "Build log output...",
                            "annotations": [],
                        }
                    ],
                ),
                (
                    "matched_lines",
                    [
                        {
                            "check_name": "build",
                            "line_number": 1,
                            "line": "Build log output...",
                            "context": ["Build log output..."],
                        }
                    ],
                ),
                ("truncated", False),
            ],
            test_mock={
                "get_ci_results": lambda *args, **kwargs: {
                    "check_runs": [
                        {
                            "id": 123456,
                            "name": "build",
                            "status": "completed",
                            "conclusion": "success",
                            "started_at": "2024-01-01T00:00:00Z",
                            "completed_at": "2024-01-01T00:05:00Z",
                            "html_url": "https://github.com/owner/repo/runs/123456",
                            "details_url": None,
                            "output_title": "Build passed",
                            "output_summary": "All tests passed",
                            "output_text": "Build log output...",
                            "annotations": [],
                        }
                    ],
                    "total_count": 1,
                }
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def _pr_head_sha(api, repo: str, number: int | str) -> str:
        response = await api.get(f"https://api.github.com/repos/{repo}/pulls/{number}")
        return response.json()["head"]["sha"]

    @staticmethod
    async def _resolve_commit_sha(api, repo: str, ref: str) -> str:
        response = await api.get(f"https://api.github.com/repos/{repo}/commits/{ref}")
        return response.json()["sha"]

    @staticmethod
    async def get_commit_sha(api, repo: str, target: str | int) -> str:
        """Get commit SHA from either a commit SHA or a PR number."""
        cls = GithubGetCIResultsBlock

        if isinstance(target, int):
            return await cls._pr_head_sha(api, repo, target)

        target = target.strip()
        if re.fullmatch(r"#[0-9]+", target):
            return await cls._pr_head_sha(api, repo, target[1:])

        if re.fullmatch(r"[0-9]+", target):
            # All-digit input is ambiguous: an abbreviated SHA can be all
            # digits. Try the likelier reading first and fall back only when
            # it doesn't exist.
            lookups = [cls._resolve_commit_sha, cls._pr_head_sha]
            if len(target) < 7:
                lookups.reverse()
            try:
                return await lookups[0](api, repo, target)
            except HTTPClientError as e:
                if not _is_not_found(e):
                    raise
            return await lookups[1](api, repo, target)

        # If it's already a SHA, return it
        if re.match(r"^[0-9a-f]{6,40}$", target, re.IGNORECASE):
            return target

        raise ValueError("Target must be a commit SHA or PR number")

    @staticmethod
    async def search_in_logs(
        check_runs: list,
        pattern: str,
    ) -> tuple[list[Output.MatchedLine], bool]:
        """Search for pattern in check run logs, and say whether a cap cut the result."""
        if not pattern:
            return [], False

        matched_lines = []
        truncated = False
        compiled = _compile_search_pattern(pattern)
        deadline = monotonic() + SEARCH_TIMEOUT_SECONDS

        try:
            for check in check_runs:
                output_text = check.get("output_text", "") or ""
                if not output_text:
                    continue

                lines = output_text.split("\n")
                for i, line in enumerate(lines):
                    if not _line_matches(compiled, line, deadline):
                        continue
                    # Only a match past the cap shows the cap left matches out.
                    if len(matched_lines) == MAX_MATCHED_LINES:
                        return matched_lines, True

                    # Get context (2 lines before and after)
                    context = lines[max(0, i - 2) : min(len(lines), i + 3)]
                    truncated = truncated or any(
                        len(text) > MAX_MATCHED_LINE_LENGTH for text in context
                    )
                    matched_lines.append(
                        {
                            "check_name": check["name"],
                            "line_number": i + 1,
                            "line": line[:MAX_MATCHED_LINE_LENGTH],
                            "context": [
                                text[:MAX_MATCHED_LINE_LENGTH] for text in context
                            ],
                        }
                    )
        except ValueError:
            # Out of time looking past the cap: more lines may match, so the capped
            # result stands, flagged as cut.
            if len(matched_lines) < MAX_MATCHED_LINES:
                raise
            return matched_lines, True

        return matched_lines, truncated

    @staticmethod
    async def get_ci_results(
        credentials: GithubCredentials,
        repo: str,
        target: str | int,
        search_pattern: Optional[str] = None,
        check_name_filter: Optional[str] = None,
    ) -> dict:
        api = get_api(credentials, convert_urls=False)

        # Get the commit SHA
        commit_sha = await GithubGetCIResultsBlock.get_commit_sha(api, repo, target)

        # Get check runs for the commit
        check_runs_url = (
            f"https://api.github.com/repos/{repo}/commits/{commit_sha}/check-runs"
        )

        # Get all pages of check runs
        all_check_runs = []
        page = 1
        per_page = 100

        while True:
            response = await api.get(
                check_runs_url, params={"per_page": per_page, "page": page}
            )
            data = response.json()

            check_runs = data.get("check_runs", [])
            all_check_runs.extend(check_runs)

            if len(check_runs) < per_page:
                break
            page += 1

        # Filter by check name if specified
        if check_name_filter:
            import fnmatch

            filtered_runs = []
            for run in all_check_runs:
                if fnmatch.fnmatch(run["name"].lower(), check_name_filter.lower()):
                    filtered_runs.append(run)
            all_check_runs = filtered_runs

        # Get check run details with logs
        detailed_runs = []
        for run in all_check_runs:
            # Get detailed output including logs
            if run.get("output", {}).get("text"):
                # Already has output
                detailed_run = {
                    "id": run["id"],
                    "name": run["name"],
                    "status": run["status"],
                    "conclusion": run.get("conclusion"),
                    "started_at": run.get("started_at"),
                    "completed_at": run.get("completed_at"),
                    "html_url": run["html_url"],
                    "details_url": run.get("details_url"),
                    "output_title": run.get("output", {}).get("title"),
                    "output_summary": run.get("output", {}).get("summary"),
                    "output_text": run.get("output", {}).get("text"),
                    "annotations": [],
                }
            else:
                # Try to get logs from the check run
                detailed_run = {
                    "id": run["id"],
                    "name": run["name"],
                    "status": run["status"],
                    "conclusion": run.get("conclusion"),
                    "started_at": run.get("started_at"),
                    "completed_at": run.get("completed_at"),
                    "html_url": run["html_url"],
                    "details_url": run.get("details_url"),
                    "output_title": run.get("output", {}).get("title"),
                    "output_summary": run.get("output", {}).get("summary"),
                    "output_text": None,
                    "annotations": [],
                }

            # Get annotations if available
            if run.get("output", {}).get("annotations_count", 0) > 0:
                annotations_url = f"https://api.github.com/repos/{repo}/check-runs/{run['id']}/annotations"
                try:
                    ann_response = await api.get(annotations_url)
                    detailed_run["annotations"] = ann_response.json()
                except Exception:
                    pass

            detailed_runs.append(detailed_run)

        return {
            "check_runs": detailed_runs,
            "total_count": len(detailed_runs),
        }

    async def run(
        self,
        input_data: Input,
        *,
        credentials: GithubCredentials,
        **kwargs,
    ) -> BlockOutput:

        result = await self.get_ci_results(
            credentials,
            input_data.repo,
            input_data.target,
            input_data.search_pattern,
            input_data.check_name_filter,
        )

        check_runs = result["check_runs"]

        # Calculate overall status
        if not check_runs:
            yield "overall_status", "no_checks"
            yield "overall_conclusion", "no_checks"
        else:
            all_completed = all(run["status"] == "completed" for run in check_runs)
            if all_completed:
                yield "overall_status", "completed"
                # Allow-list: any other completed conclusion (cancelled, stale,
                # startup_failure, action_required, ...) is not a pass.
                has_failure = any(not _is_passing(run) for run in check_runs)
                if has_failure:
                    yield "overall_conclusion", "failure"
                else:
                    yield "overall_conclusion", "success"
            else:
                yield "overall_status", "pending"
                yield "overall_conclusion", "pending"

        # Count checks
        total = len(check_runs)
        passed = sum(1 for run in check_runs if _is_passing(run))
        failed = sum(
            1
            for run in check_runs
            if run.get("status") == "completed" and not _is_passing(run)
        )

        yield "total_checks", total
        yield "passed_checks", passed
        yield "failed_checks", failed

        # Output check runs
        yield "check_runs", check_runs

        # Search for patterns if specified
        if input_data.search_pattern:
            matched_lines, truncated = await self.search_in_logs(
                check_runs, input_data.search_pattern
            )
            if matched_lines:
                yield "matched_lines", matched_lines
            yield "truncated", truncated


def _compile_search_pattern(pattern: str) -> regex.Pattern[str]:
    try:
        return compile_user_regex(pattern, regex.IGNORECASE | regex.MULTILINE)
    except (regex.error, ValueError) as error:
        raise ValueError(f"Invalid search pattern: {error}") from error


def _line_matches(pattern: regex.Pattern[str], line: str, deadline: float) -> bool:
    """Search one line with whatever is left of the run's search time."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ValueError(SEARCH_TIMED_OUT)
    try:
        return pattern.search(line, timeout=remaining) is not None
    except TimeoutError as error:
        raise ValueError(SEARCH_TIMED_OUT) from error
