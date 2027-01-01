import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from run_playwright_suite import run
from test_validate_playwright_json import PINNED, known_failure_report, valid_report

SCRIPT = Path(__file__).with_name("run_playwright_suite.py")
# A suite that does what it is told: writes a report, then exits or stays.
SUITE = """
import os, sys, time
report, text, code = sys.argv[1:4]
print("the suite's pid is", os.getpid(), flush=True)
if text:
    open(report, "w").write(text)
time.sleep(0 if code else 600)
sys.exit(int(code or 0))
"""


def with_tests(count: int) -> dict[str, object]:
    report = valid_report()
    specs = report["suites"][0]["specs"]
    specs[0]["tests"] = [copy.deepcopy(specs[0]["tests"][0]) for _ in range(count)]
    report["stats"]["expected"] = count
    return report


def with_failure() -> dict[str, object]:
    report = with_tests(2)
    test = report["suites"][0]["specs"][0]["tests"][1]
    test["status"] = "unexpected"
    test["results"][0]["status"] = "failed"
    report["stats"].update(expected=1, unexpected=1)
    return report


def with_skip() -> dict[str, object]:
    report = with_tests(2)
    test = report["suites"][0]["specs"][0]["tests"][1]
    test.update(status="skipped", results=[])
    report["stats"].update(expected=1, skipped=1)
    return report


def stopped_by_playwright() -> dict[str, object]:
    """Its own time limit was reached after every test had passed."""
    report = with_tests(2)
    report["errors"] = [{"message": "Timed out waiting 720s for the test suite to run"}]
    return report


class RunPlaywrightSuiteTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.report = Path(directory.name) / "results.json"

    def command(self, *suite: str, options: tuple[str, ...] = ()) -> list[str]:
        return [
            *(sys.executable, str(SCRIPT), "--report", str(self.report)),
            *("--min-tests", "2", "--exit-seconds", "1", *options, "--", *suite),
        ]

    def suite(self, report: object, code: str) -> list[str]:
        text = report if isinstance(report, str) else json.dumps(report)
        return [sys.executable, "-c", SUITE, str(self.report), text, code]

    def run_suite(
        self, report: object, code: str = "", options: tuple[str, ...] = ()
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(*self.suite(report, code), options=options),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def assert_ended(self, output: str) -> None:
        pid = int(output.split("the suite's pid is ")[1].split()[0])
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_one_that_passed_and_stays_is_ended_and_passes_with_a_warning(self):
        ran = self.run_suite(with_tests(2))

        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertIn("::warning title=Playwright didn't exit::", ran.stdout)
        self.assertIn("all 2 tests had passed", ran.stdout)
        self.assertIn("--- its processes", ran.stdout)
        self.assert_ended(ran.stdout)

    def test_one_that_did_not_pass_and_stays_is_ended_and_fails(self):
        for name, report in {
            "a failure": with_failure(),
            "a test that never ran": with_skip(),
            "fewer tests than expected": with_tests(1),
            "no tests": with_tests(0),
            "its own time limit": stopped_by_playwright(),
            "something that isn't a report": [],
            "a known failure where none is allowed": known_failure_report(PINNED),
        }.items():
            with self.subTest(name):
                ran = self.run_suite(report)
                self.assertEqual(ran.returncode, 1, ran.stdout + ran.stderr)
                self.assertIn("::error title=Playwright didn't exit::", ran.stdout)
                self.assertNotIn("::warning", ran.stdout)
                self.assert_ended(ran.stdout)

    def test_a_known_failure_passes_only_where_it_may(self):
        report = known_failure_report(f"Error: {PINNED}")
        options = ("--allow-known-failures", "--min-tests", "1")

        self.assertEqual(self.run_suite(report, options=options).returncode, 0)
        self.assertEqual(self.run_suite(report, options=options[1:]).returncode, 1)

    def test_an_exit_code_of_its_own_stands_whatever_the_report_says(self):
        for report in (with_tests(2), with_failure(), ""):
            for code in ("0", "1", "3"):
                with self.subTest(code=code):
                    ran = self.run_suite(report, code)
                    self.assertEqual(ran.returncode, int(code))
                    self.assertNotIn("didn't exit", ran.stdout)

    def test_one_that_stays_without_a_finished_report_is_left_to_the_step(self):
        whole = json.dumps(with_tests(2))
        # A report of an earlier run, a clean one, is there too.
        for name, text in {"none": "", "half of one": whole[:-5]}.items():
            with self.subTest(name):
                self.report.write_text(whole, encoding="utf-8")
                with subprocess.Popen(
                    self.command(*self.suite(text, "")),
                    stdout=subprocess.PIPE,
                    text=True,
                ) as runner:
                    with self.assertRaises(subprocess.TimeoutExpired):
                        runner.wait(timeout=4)
                    # What a cancelled or overdue step sends.
                    runner.send_signal(signal.SIGTERM)
                    output = runner.communicate(timeout=30)[0]
                self.assertEqual(runner.returncode, 128 + signal.SIGTERM)
                self.assertNotIn("::warning", output)
                self.assert_ended(output)

    def test_its_own_exit_code_stands_while_the_log_is_being_written(self):
        # `ss` runs for the log: this one lets the suite exit, and waits for it.
        leave = self.report.with_name("leave")
        ss = self.report.with_name("ss")
        ss.write_text(f"#!/bin/sh\ntouch {leave}\nsleep 1\n", encoding="utf-8")
        ss.chmod(0o755)
        for code in (0, 1, 3):
            with self.subTest(code=code):
                leave.unlink(missing_ok=True)
                ran = subprocess.run(
                    self.command(*self.leaving_suite(leave, code)),
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env={**os.environ, "PATH": f"{ss.parent}:{os.environ['PATH']}"},
                )
                self.assertIn("--- its connections", ran.stdout)
                self.assertEqual(ran.returncode, code, ran.stdout + ran.stderr)
                self.assertNotIn("::warning", ran.stdout)

    def test_its_own_exit_code_stands_right_before_it_would_be_ended(self):
        leave = self.report.with_name("leave")
        end = os.killpg

        def leave_first(group: int, number: int) -> None:
            leave.touch()
            time.sleep(1)
            end(group, number)

        for number in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, number, signal.getsignal(number))
        for code in (0, 1, 3):
            with self.subTest(code=code):
                leave.unlink(missing_ok=True)
                with mock.patch.object(os, "killpg", leave_first):
                    ended = run(
                        self.leaving_suite(leave, code),
                        self.report,
                        min_tests=2,
                        allow_known_failures=False,
                        exit_seconds=0.5,
                    )
                self.assertEqual(ended, code)

    def leaving_suite(self, leave: Path, code: int) -> list[str]:
        """Writes a clean report, and exits once the file *leave* is there."""
        script = (
            "import os, sys, time\n"
            "open(sys.argv[1], 'w').write(sys.argv[2])\n"
            "while not os.path.exists(sys.argv[3]): time.sleep(0.05)\n"
            "sys.exit(int(sys.argv[4]))"
        )
        report = json.dumps(with_tests(2))
        return [
            *(sys.executable, "-c", script),
            *(str(self.report), report, str(leave), str(code)),
        ]

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_it_says_what_node_still_holds_open_and_no_secret(self):
        script = (
            "const server = require('net').createServer().listen(0, '127.0.0.1');"
            "console.log(`the suite's pid is ${process.pid} `);"
            "require('fs').writeFileSync(process.argv[1], process.argv[2]);"
        )
        started = time.monotonic()
        ran = subprocess.run(
            self.command(
                "node", "-e", script, str(self.report), json.dumps(with_tests(2))
            ),
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "SOME_TOKEN": "not-for-the-log"},
        )

        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertRegex(
            ran.stdout, r'keeps it alive: .*"localEndpoint".*"type": "tcp"'
        )
        self.assertNotIn("not-for-the-log", ran.stdout + ran.stderr)
        self.assert_ended(ran.stdout)
        self.assertLess(time.monotonic() - started, 30)


if __name__ == "__main__":
    unittest.main()
