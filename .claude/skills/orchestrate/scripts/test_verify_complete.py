"""Offline tests for the review-thread check in verify-complete.sh.

Run from this directory with ``python3 -m unittest test_verify_complete``. A
stub ``gh`` on PATH stands in for GitHub, so nothing real is called.
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

VERIFY = Path(__file__).resolve().parent / "verify-complete.sh"

# Green CI, no reviews, and the threads in $THREADS (true = resolved) served in
# pages of the size the query asks for. Like gh, it follows pages only with
# --paginate and applies --jq to each page. $FAIL_PAGE makes that page fail.
STUB_GH = """#!/usr/bin/env python3
import json, os, re, subprocess, sys
args = sys.argv[1:]
if args[:2] == ["pr", "checks"]:
    print('[{"bucket": "pass", "name": "test"}]')
elif args[:2] == ["pr", "view"]:
    print('{"commits": [], "latestReviews": []}')
elif args[:2] == ["api", "graphql"]:
    threads = json.loads(os.environ["THREADS"])
    size = int(re.search(r"reviewThreads\\(first: (\\d+)", " ".join(args)).group(1))
    pages = [threads[i:i + size] for i in range(0, len(threads), size)] or [[]]
    for number, page in enumerate(pages if "--paginate" in args else pages[:1], 1):
        if str(number) == os.environ.get("FAIL_PAGE"):
            sys.exit(1)
        nodes = [{"isResolved": resolved} for resolved in page]
        data = {"repository": {"pullRequest": {"reviewThreads": {"nodes": nodes}}}}
        subprocess.run(
            ["jq", "-r", args[args.index("--jq") + 1]],
            input=json.dumps({"data": data}), text=True, check=True,
        )
else:
    sys.exit(f"unexpected gh call: {args}")
"""


class VerifyCompleteTest(unittest.TestCase):
    def verify(self, threads, **env):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        stub = tmp / "gh"
        stub.write_text(STUB_GH)
        stub.chmod(0o755)
        state = tmp / "state.json"
        agent = {"window": "fleet:1", "pr_number": 1}
        state.write_text(json.dumps({"repo": "owner/repo", "agents": [agent]}))
        return subprocess.run(
            ["bash", str(VERIFY), "fleet:1"],
            env={
                "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}",
                "HOME": str(tmp),
                "ORCHESTRATOR_STATE_FILE": str(state),
                "THREADS": json.dumps(threads),
                **env,
            },
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_all_threads_resolved(self):
        for count in (0, 250):
            with self.subTest(count=count):
                result = self.verify([True] * count)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_open_threads_on_later_pages_are_counted(self):
        for resolved in (50, 100, 249):
            with self.subTest(resolved=resolved):
                result = self.verify([True] * resolved + [False] * 2)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("2 unresolved review threads", result.stderr)

    def test_open_threads_on_different_pages_are_added_up(self):
        result = self.verify([False] + [True] * 150 + [False] * 2)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("3 unresolved review threads", result.stderr)

    def test_failed_thread_query_is_not_complete(self):
        for page in ("1", "2"):
            with self.subTest(page=page):
                result = self.verify([True] * 150, FAIL_PAGE=page)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("unable to fetch review threads", result.stderr)


if __name__ == "__main__":
    unittest.main()
