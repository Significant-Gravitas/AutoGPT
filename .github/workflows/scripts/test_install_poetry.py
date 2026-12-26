"""Tests for install_poetry.sh, and that the platform's workflows install Poetry with it."""

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parent
SCRIPT = SCRIPTS / "install_poetry.sh"
GITHUB_DIR = SCRIPTS.parent.parent
REPO_ROOT = GITHUB_DIR.parent
INSTALLER_HOST = "install.python-" + "poetry.org"
SCRIPT_PATH = ".github/workflows/scripts/install_poetry.sh"
# Where a job whose main checkout isn't the workflow's own commit checks out
# the workflow's own scripts.
SIDE_DIR = ".workflow-scripts"
OWN_COMMIT_REFS = (None, "${{ github.sha }}", "${{ github.workflow_sha }}")


def script_call(directory: str = "") -> re.Pattern:
    prefix = f"$GITHUB_WORKSPACE/{directory}/" if directory else "$GITHUB_WORKSPACE/"
    return re.compile(r'bash "' + re.escape(prefix + SCRIPT_PATH) + r'" "\$\w+"')


def is_classic_workflow(path: Path) -> bool:
    """The classic/ project's own CI, which installs Poetry its own way."""
    return path.parent == GITHUB_DIR / "workflows" and path.name.startswith("classic-")


def platform_workflows() -> list[Path]:
    workflows = sorted((GITHUB_DIR / "workflows").glob("*.y*ml"))
    return [path for path in workflows if not is_classic_workflow(path)]


def install_steps():
    """Each platform step named Install Poetry, with its job's steps."""
    for path in platform_workflows():
        workflow = yaml.safe_load(path.read_text()) or {}
        for job_name, job in (workflow.get("jobs") or {}).items():
            steps = job.get("steps") or []
            for index, step in enumerate(steps):
                if "Install Poetry" in str(step.get("name", "")):
                    yield f"{path.name}: {job_name}", steps[:index], step


def checkouts(steps: list) -> list[dict]:
    return [
        step.get("with") or {}
        for step in steps
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]


class WorkflowsInstallPoetryWithTheScriptTests(unittest.TestCase):
    def test_nothing_else_runs_the_installer_itself(self):
        offenders = []
        for path in sorted(GITHUB_DIR.rglob("*")):
            if not path.is_file() or path in (SCRIPT, Path(__file__).resolve()):
                continue
            if is_classic_workflow(path):
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            if INSTALLER_HOST in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(
            offenders,
            [],
            "These files download Poetry's installer themselves. Call "
            ".github/workflows/scripts/install_poetry.sh instead, which tries "
            "again when the download or PyPI drops the connection.",
        )

    def test_every_install_poetry_step_calls_the_script_with_a_version(self):
        steps = list(install_steps())

        self.assertGreater(len(steps), 0, "no workflow step is named 'Install Poetry'")
        for where, _before, step in steps:
            with self.subTest(where):
                run = step.get("run") or ""
                self.assertTrue(
                    script_call().search(run) or script_call(SIDE_DIR).search(run),
                    f"doesn't call {SCRIPT_PATH} with a version:\n{run}",
                )

    def test_a_job_on_another_commit_runs_the_script_from_its_own_commit(self):
        """A deploy of an older git_ref, or a job that always checks out dev,
        may lack the script or have it somewhere else."""
        elsewhere = 0
        for where, before, step in install_steps():
            main = [c for c in checkouts(before) if not c.get("path")]
            if not main or main[0].get("ref") in OWN_COMMIT_REFS:
                with self.subTest(where):
                    self.assertRegex(step.get("run") or "", script_call())
                continue

            elsewhere += 1
            with self.subTest(where):
                own = [
                    c
                    for c in checkouts(before)
                    if c.get("path") == SIDE_DIR and c.get("ref") in OWN_COMMIT_REFS
                ]
                self.assertTrue(
                    own,
                    f"checks out {main[0].get('ref')}, so it needs a checkout "
                    f"of this workflow's own commit at {SIDE_DIR} before it "
                    "installs Poetry",
                )
                self.assertRegex(step.get("run") or "", script_call(SIDE_DIR))

        # Proves the check above ran. If no such job is left, drop this line.
        self.assertGreater(elsewhere, 0, "found no job that checks out another commit")

    def test_a_pull_request_that_changes_the_script_runs_its_workflows(self):
        """A workflow that runs on pull requests and filters them by path must
        list the script, or a broken script merges with those workflows unrun.
        Deploys and publishes don't run on pull requests, and a script change
        shouldn't start one."""
        checked = 0
        for path in platform_workflows():
            text = path.read_text()
            if SCRIPT_PATH not in text:
                continue
            workflow = yaml.safe_load(text) or {}
            triggers = workflow.get(True, workflow.get("on")) or {}
            if not isinstance(triggers, dict) or "pull_request" not in triggers:
                continue
            for trigger in ("push", "pull_request"):
                paths = (triggers.get(trigger) or {}).get("paths")
                if paths is None:
                    continue
                checked += 1
                with self.subTest(f"{path.name}: {trigger}"):
                    self.assertIn(SCRIPT_PATH, paths)

        self.assertGreater(checked, 0, "found no path filter to check")


class InstallPoetryScriptTests(unittest.TestCase):
    """Runs the script against stand-ins for curl, python3 and sleep."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.log = self.tmp / "log"
        self.bin.mkdir()
        self.log.mkdir()
        self.stub(
            "curl",
            r"""
            # Records its arguments, then answers as $FAKE_CURL says: ok, down
            # (no connection) or http-error (a 503 page, which only --fail
            # turns into an error).
            printf '%s\n' "$@" > "$STUB_LOG/curl.args"
            out=""
            fail=0
            while [ $# -gt 0 ]; do
              case "$1" in
                --output|-o) out="$2"; shift 2 ;;
                --fail) fail=1; shift ;;
                --*) shift ;;
                -*f*) fail=1; shift ;;
                *) shift ;;
              esac
            done
            case "${FAKE_CURL:-ok}" in
              ok) body='print("the installer")' ;;
              down) exit 7 ;;
              http-error)
                [ "$fail" = 1 ] && exit 22
                body='<html>503 Service Unavailable</html>' ;;
            esac
            if [ -n "$out" ]; then printf '%s\n' "$body" > "$out"; else printf '%s\n' "$body"; fi
            """,
        )
        self.stub(
            "python3",
            r"""
            # Records each run, then hangs in the first $FAKE_HANGS of them
            # and fails the first $FAKE_FAILURES.
            n=$(( $(cat "$STUB_LOG/python3.count" 2>/dev/null || echo 0) + 1 ))
            echo "$n" > "$STUB_LOG/python3.count"
            if [ -z "${1:-}" ] || [ "$1" = "-" ]; then body=$(cat); else body=$(cat "$1"); fi
            printf '%s|%s|%s\n' "${POETRY_VERSION:-}" "${1:-}" "$body" >> "$STUB_LOG/python3.runs"
            if [ "$n" -le "${FAKE_HANGS:-0}" ]; then exec /bin/sleep 40; fi
            [ "$n" -gt "${FAKE_FAILURES:-0}" ]
            """,
        )
        self.stub("sleep", r"""printf '%s\n' "$1" >> "$STUB_LOG/sleep.args" """)

    def stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body).strip() + "\n")
        path.chmod(0o755)

    def run_script(self, *args: str, **fake: str) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "STUB_LOG": str(self.log),
            "TMPDIR": str(self.tmp),
            **fake,
        }
        env.pop("POETRY_VERSION", None)
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def runs(self) -> list[list[str]]:
        path = self.log / "python3.runs"
        if not path.exists():
            return []
        return [line.split("|", 2) for line in path.read_text().splitlines()]

    def delays(self) -> list[str]:
        path = self.log / "sleep.args"
        return path.read_text().split() if path.exists() else []

    def test_installs_the_version_it_is_given(self):
        result = self.run_script("2.1.3")

        self.assertEqual(result.returncode, 0, result.stderr)
        runs = self.runs()
        self.assertEqual(len(runs), 1)
        version, installer, body = runs[0]
        self.assertEqual(version, "2.1.3")
        self.assertEqual(body, 'print("the installer")')
        self.assertEqual(self.delays(), [])
        # Python puts the installer's directory first on sys.path, so it gets
        # a directory of its own, never the shared temp directory.
        self.assertNotEqual(Path(installer).parent, self.tmp)
        self.assertFalse(
            Path(installer).parent.exists(), "the installer's directory was left behind"
        )

    def test_the_download_retries_and_has_time_limits(self):
        result = self.run_script("2.1.3")

        self.assertEqual(result.returncode, 0, result.stderr)
        args = (self.log / "curl.args").read_text().splitlines()
        for flag in (
            "--fail",
            "--retry",
            "--retry-all-errors",
            "--connect-timeout",
            "--max-time",
        ):
            with self.subTest(flag):
                self.assertIn(flag, args)
        self.assertEqual(args[args.index("--proto") + 1], "=https")

    @unittest.skipUnless(shutil.which("timeout"), "needs the timeout command")
    def test_a_run_that_stalls_is_cut_off_and_tried_again(self):
        started = time.monotonic()
        result = self.run_script(
            "2.1.3", FAKE_HANGS="1", POETRY_INSTALL_ATTEMPT_SECONDS="1"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        # A pause on the runner can push any run past the 1 s limit, even
        # before it records itself, so this checks for a retry, not a count.
        self.assertNotEqual(self.delays(), [], "the stalled run wasn't tried again")
        # The stalled run would hold for 40 s without its 1 s limit.
        self.assertLess(time.monotonic() - started, 25)

    def test_tries_again_after_the_installer_fails(self):
        result = self.run_script("2.1.3", FAKE_FAILURES="2")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([run[0] for run in self.runs()], ["2.1.3"] * 3)
        self.assertEqual(self.delays(), ["10", "30"])
        self.assertIn("Trying again in 10 seconds", result.stdout)

    def test_fails_once_every_attempt_has_failed(self):
        result = self.run_script("2.1.3", FAKE_FAILURES="99")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.runs()), 4)
        self.assertEqual(self.delays(), ["10", "30", "60"])

    def test_a_download_that_fails_installs_nothing_and_fails(self):
        result = self.run_script("2.1.3", FAKE_CURL="down")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(
            self.runs(), [], "something ran without a downloaded installer"
        )

    def test_an_error_page_never_runs_as_the_installer(self):
        result = self.run_script("2.1.3", FAKE_CURL="http-error")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.runs(), [], "the error page ran as the installer")

    def test_refuses_to_run_without_a_version(self):
        result = self.run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("usage: install_poetry.sh", result.stderr)
        self.assertEqual(self.runs(), [])


if __name__ == "__main__":
    unittest.main()
