"""The PR overlap check reports only the conflicts that a pull request causes.

It runs here against a small repository on disk instead of GitHub.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts/detect_overlaps.py"
spec = importlib.util.spec_from_file_location("detect_overlaps", SCRIPT)
assert spec and spec.loader
detect_overlaps = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = detect_overlaps
spec.loader.exec_module(detect_overlaps)

LINES = [f"line {number}" for number in range(1, 41)]


def text(**changes: str) -> str:
    """The lines of the file, with some of them changed: text(line_1="new")."""
    lines = LINES.copy()
    for name, value in changes.items():
        lines[int(name.removeprefix("line_")) - 1] = value
    return "\n".join(lines) + "\n"


def pull_request(number: int):
    return detect_overlaps.PullRequest(
        number=number,
        title="",
        author="someone",
        url="",
        head_ref="",
        base_ref="dev",
        files=["file.txt"],
        changed_ranges={},
    )


class OverlapCheck(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = pathlib.Path(folder.name)
        self.work = root / "work"
        github = root / "github/owner/repo.git"
        settings = {
            "url.file://" + str(root / "github") + "/.insteadOf": "https://github.com/",
            "user.name": "someone",
            "user.email": "someone@example.invalid",
            "init.defaultBranch": "dev",
        }
        environment = {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_CONFIG_COUNT": str(len(settings)),
        }
        for index, (key, value) in enumerate(settings.items()):
            environment[f"GIT_CONFIG_KEY_{index}"] = key
            environment[f"GIT_CONFIG_VALUE_{index}"] = value
        patch = mock.patch.dict(os.environ, environment)
        patch.start()
        self.addCleanup(patch.stop)

        subprocess.run(["git", "init", "-q", "--bare", str(github)], check=True)
        for setting in ("allowFilter", "allowAnySHA1InWant"):
            subprocess.run(
                ["git", "-C", str(github), "config", f"uploadpack.{setting}", "true"],
                check=True,
            )
        subprocess.run(["git", "init", "-q", str(self.work)], check=True)
        self.git("remote", "add", "origin", "https://github.com/owner/repo.git")
        (self.work / "file.txt").write_text(text())
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "first")
        self.first = self.git("rev-parse", "HEAD")

    def git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=self.work,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def push(
        self, ref: str, content: str, commits: int = 1, picture: bytes = b""
    ) -> None:
        """Push commits on top of the first one, with this content of the file."""
        self.git("checkout", "-q", "--detach", self.first)
        (self.work / "file.txt").write_text(content)
        if picture:
            (self.work / "picture.png").write_bytes(picture)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "change")
        for _ in range(commits - 1):
            self.git("commit", "-q", "--allow-empty", "-m", "more")
        self.git("push", "-q", "origin", f"HEAD:{ref}")

    def check(self, *others: int):
        """Test pull request 1 against the others in one go. Returns the overlaps."""
        current = pull_request(1)
        overlaps = [
            detect_overlaps.Overlap(current, pull_request(other), ["file.txt"], {})
            for other in others
        ]
        self.output = io.StringIO()
        with (
            contextlib.redirect_stdout(self.output),
            contextlib.redirect_stderr(self.output),
        ):
            detect_overlaps.run_batch_merge_tests(
                "owner", "repo", "dev", current, overlaps
            )
        self.report = detect_overlaps.format_comment(overlaps, 1, {}, {})
        return overlaps

    def find(self, diffs: dict[int, str], files: list[str]):
        """Look for overlaps between pull requests 1 and 2. Returns the overlap."""
        current = pull_request(1)
        current.files = files
        current.changed_ranges = detect_overlaps.parse_diff_ranges(diffs[1])
        fields = ("title", "url", "author", "head_ref", "base_ref")
        other = dict.fromkeys(fields, "") | {"number": 2, "files": files}
        self.output = io.StringIO()
        with (
            mock.patch.object(detect_overlaps, "query_open_prs", return_value=[other]),
            contextlib.redirect_stdout(self.output),
            contextlib.redirect_stderr(self.output),
        ):
            [overlap], _ = detect_overlaps.find_overlapping_prs(
                "owner", "repo", "dev", current, 1, skip_merge_test=False
            )
        return overlap

    def diffs(self) -> dict[int, str]:
        """What GitHub sends as the diffs of pull requests 1 and 2."""
        self.git("fetch", "-q", "origin", "refs/pull/*:refs/pull/*")
        return {
            number: self.git("diff", self.first, f"refs/pull/{number}/head")
            for number in (1, 2)
        }

    def test_no_conflict_between_old_branches_that_merge_cleanly(self) -> None:
        self.push("refs/heads/dev", text(line_20="dev"), commits=60)
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_40="two"))

        [overlap] = self.check(2)

        self.assertFalse(overlap.has_merge_conflict, self.output.getvalue())
        self.assertIsNone(overlap.conflict_type)
        self.assertIn(
            "0 conflict(s), 0 medium risk, 1 low risk, 0 not tested", self.report
        )

    def test_conflict_between_old_branches(self) -> None:
        self.push("refs/heads/dev", text(line_20="dev"), commits=60)
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_1="two"))

        [overlap] = self.check(2)

        self.assertTrue(overlap.has_merge_conflict)
        self.assertEqual(overlap.conflict_type, "conflict")
        self.assertEqual(overlap.conflict_files, ["file.txt"])

    def test_conflict_says_who_deleted_the_file(self) -> None:
        self.push("refs/heads/dev", text())
        self.push("refs/pull/1/head", text(line_1="one"))
        self.git("checkout", "-q", "--detach", self.first)
        self.git("rm", "-q", "file.txt")
        self.git("commit", "-q", "-m", "delete")
        self.git("push", "-q", "origin", "HEAD:refs/pull/2/head")

        [overlap] = self.check(2)

        self.assertEqual(overlap.conflict_type, "conflict", self.output.getvalue())
        [detail] = overlap.conflict_details
        self.assertEqual(
            detect_overlaps.format_conflict_size(detail),
            " (modified here, deleted there)",
        )

    def test_conflict_with_the_base_branch(self) -> None:
        self.push("refs/heads/dev", text(line_1="dev"))
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_40="two"))

        [overlap] = self.check(2)

        self.assertTrue(overlap.has_merge_conflict)
        self.assertEqual(overlap.conflict_type, "pr_a_conflicts_base")
        self.assertEqual(overlap.conflict_files, ["file.txt"])
        self.assertIn("This PR has conflicts with the base branch", self.report)
        self.assertIn("- #2 (someone): this PR conflicts with `dev`", self.report)
        self.assertIn(
            "0 conflict(s), 0 medium risk, 0 low risk, 1 not tested", self.report
        )

    def test_conflict_that_the_other_pull_request_has_by_itself(self) -> None:
        self.push("refs/heads/dev", text(line_40="dev"))
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_40="two"))

        [overlap] = self.check(2)

        self.assertFalse(overlap.has_merge_conflict)
        reason = "- #2 (someone): it conflicts with `dev` by itself"
        self.assertIn(reason, self.report)

    def test_several_pull_requests_do_not_affect_each_other(self) -> None:
        self.push("refs/heads/dev", text(line_40="dev"))
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_1="two"))
        self.push("refs/pull/3/head", text(line_40="three"))
        self.push("refs/pull/4/head", text(line_20="four"))

        overlaps = self.check(2, 3, 4, 2)

        conflicts = [overlap.has_merge_conflict for overlap in overlaps]
        self.assertEqual(conflicts, [True, False, False, True])
        self.assertIn(
            "2 conflict(s), 0 medium risk, 1 low risk, 1 not tested", self.report
        )

    def test_a_merge_that_fails_for_another_reason_is_no_conflict(self) -> None:
        self.push("refs/heads/dev", text(line_20="dev"))
        self.push("refs/pull/1/head", text(line_1="one"))
        self.git("checkout", "-q", "--orphan", "unrelated")
        self.git("commit", "-q", "-m", "unrelated")
        self.git("push", "-q", "origin", "HEAD:refs/pull/2/head")

        [overlap] = self.check(2)

        self.assertFalse(overlap.has_merge_conflict)
        self.assertIn("Merge with PR #2 not tested", self.output.getvalue())
        self.assertIn("refusing to merge unrelated", self.output.getvalue())
        self.assertIn("### ⚪ Not Tested", self.report)
        self.assertIn("- #2 (someone): the test merge didn't work", self.report)
        self.assertNotIn("Low Risk", self.report)

    def test_a_branch_that_cannot_be_fetched_is_reported(self) -> None:
        self.push("refs/heads/dev", text())
        self.push("refs/pull/1/head", text(line_1="one"))

        self.check(2)

        self.assertIn("- #2 (someone): its branch couldn't be fetched", self.report)

    def test_a_diff_that_is_too_large_is_left_to_the_merge_test(self) -> None:
        self.push("refs/heads/dev", text(line_20="dev"))
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_1="two"))
        commands = self.work.parent / "bin"
        commands.mkdir()
        gh = commands / "gh"
        gh.write_text('#!/bin/sh\necho "HTTP 406: the diff is too large" >&2\nexit 1\n')
        gh.chmod(0o755)

        with mock.patch.dict(os.environ, PATH=f"{commands}:{os.environ['PATH']}"):
            overlap = self.find(self.diffs(), ["file.txt"])

        self.assertIn("the diff is too large", self.output.getvalue())
        self.assertEqual(overlap.conflict_type, "conflict")

    def test_a_file_without_line_numbers_is_left_to_the_merge_test(self) -> None:
        self.push("refs/heads/dev", text())
        self.push("refs/pull/1/head", text(line_1="one"), picture=b"\0one")
        self.push("refs/pull/2/head", text(line_40="two"), picture=b"\0two")
        diffs = self.diffs()

        with mock.patch.object(detect_overlaps, "get_pr_diff", diffs.get):
            overlap = self.find(diffs, ["file.txt", "picture.png"])

        self.assertEqual(overlap.line_overlaps, {})
        self.assertEqual(overlap.conflict_files, ["picture.png"])

    def test_changes_to_different_lines_need_no_merge_test(self) -> None:
        self.push("refs/heads/dev", text())
        self.push("refs/pull/1/head", text(line_1="one"))
        self.push("refs/pull/2/head", text(line_40="two"))
        diffs = self.diffs()

        with (
            mock.patch.object(detect_overlaps, "get_pr_diff", diffs.get),
            mock.patch.object(detect_overlaps, "run_batch_merge_tests") as merge_tests,
        ):
            overlap = self.find(diffs, ["file.txt"])

        merge_tests.assert_not_called()
        self.assertEqual(overlap.line_overlaps, {})


class OtherParts(unittest.TestCase):
    def test_all_files_of_a_large_pull_request_are_compared(self) -> None:
        paths = [f"file-{number}.txt" for number in range(250)]
        details = {"number": 1, "title": "", "url": "", "author": None}
        details |= {"headRefName": "", "baseRefName": "dev"}
        details["files"] = [{"path": path} for path in paths[:100]]
        files = "repos/owner/repo/pulls/1/files?per_page=100"

        def run_gh(arguments: list[str], check: bool = True):
            output = ""
            if arguments[:3] == ["pr", "view", "1"]:
                output = json.dumps(details)
            elif arguments == ["api", "--paginate", files, "--jq", ".[].filename"]:
                output = "\n".join(paths) + "\n"
            return subprocess.CompletedProcess(arguments, 0, output, "")

        with mock.patch.object(detect_overlaps, "run_gh", run_gh):
            current = detect_overlaps.fetch_pr_details("owner", "repo", 1)

        self.assertEqual(current.files, paths)

    def test_a_backtick_in_a_path_stays_in_the_code(self) -> None:
        overlap = detect_overlaps.Overlap(
            pull_request(1), pull_request(2), ["a`b.txt"], {}
        )

        report = detect_overlaps.format_comment([overlap], 1, {}, {})

        self.assertIn("  - Shared files: `ab.txt`\n", report)


if __name__ == "__main__":
    unittest.main()
