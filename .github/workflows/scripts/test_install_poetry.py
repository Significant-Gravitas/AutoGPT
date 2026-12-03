"""Tests for install_poetry.sh, platform Poetry installation, and preview-seed separation."""

import os
import re
import shutil
import subprocess
import sys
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
BACKEND_LOCKFILE = REPO_ROOT / "autogpt_platform" / "backend" / "poetry.lock"
PREVIEW_SEED_WORKFLOW = GITHUB_DIR / "workflows" / "platform-preview-seed-fixture.yml"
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
        workflow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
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
    def test_no_platform_file_uses_the_remote_poetry_installer(self):
        offenders = []
        self_path = Path(__file__).resolve()
        for path in sorted(GITHUB_DIR.rglob("*")):
            if not path.is_file() or path == self_path:
                continue
            if is_classic_workflow(path):
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if INSTALLER_HOST in text:
                offenders.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(
            offenders,
            [],
            "These files reference the unverified remote Poetry installer. Use "
            ".github/workflows/scripts/install_poetry.sh (hash-pinned wheels) instead.",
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
            text = path.read_text(encoding="utf-8")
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


class PreviewSeedWorkflowTests(unittest.TestCase):
    def test_bake_and_publish_are_separated_with_checksum_verification(self):
        workflow = yaml.safe_load(PREVIEW_SEED_WORKFLOW.read_text(encoding="utf-8"))
        self.assertEqual(workflow.get("permissions"), {"contents": "read"})

        jobs = workflow.get("jobs") or {}
        self.assertEqual(set(jobs), {"bake", "publish"})

        bake = jobs["bake"]
        self.assertEqual(bake.get("permissions"), {"contents": "read"})
        bake_outputs = bake.get("outputs") or {}
        for output in (
            "fixture_sha256",
            "manifest_sha256",
            "preamble_sha256",
            "dev_sha",
            "migration_head",
        ):
            self.assertIn(output, bake_outputs)
        bake_text = yaml.safe_dump(bake)
        self.assertNotIn("gh release", bake_text)
        self.assertIn("upload-artifact@", bake_text)

        publish = jobs["publish"]
        needs = publish.get("needs")
        self.assertEqual([needs] if isinstance(needs, str) else needs, ["bake"])
        self.assertEqual(publish.get("permissions"), {"contents": "write"})
        publish_steps = publish.get("steps") or []
        for step in publish_steps:
            uses = str(step.get("uses", ""))
            self.assertFalse(uses.startswith("actions/checkout@"), uses)
            run = step.get("run") or ""
            self.assertNotIn("${{", run)
            self.assertNotIn("poetry", run.lower())
        publish_text = yaml.safe_dump(publish)
        self.assertIn("download-artifact@", publish_text)
        self.assertIn("sha256sum --check --strict", publish_text)


class InstallPoetryScriptTests(unittest.TestCase):
    """Runs install_poetry.sh against stand-ins for python3, pip, and sleep."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.log = self.tmp / "log"
        self.venv = self.tmp / "venv"
        self.install_bin = self.tmp / "install-bin"
        self.lockfile = self.tmp / "poetry.lock"
        self.lockfile.write_text("# fake lockfile\n", encoding="utf-8")
        self.bin.mkdir()
        self.log.mkdir()
        self.stub(
            "python3",
            f"""
            # Handles:
            # 1) python3 - <version> <lockfile> [fallback]
            # 2) python3 -m venv <venv_dir>
            if [ "${{1:-}}" = "-" ]; then
              if [ "${{REAL_RESOLVER:-0}}" = "1" ]; then
                exec "{sys.executable}" "$@"
              fi
              cat >/dev/null
              printf '%s|%s\\n' "${{2:-}}" "${{3:-}}" >> "$STUB_LOG/resolve.calls"
              if [ "${{FAKE_RESOLVE_FAIL:-0}}" = "1" ]; then
                echo "Error: poetry==${{2:-}} not found" >&2
                exit 1
              fi
              printf 'poetry==%s \\\\\\n    --hash=sha256:%064d\\n' "${{2:-}}" 0
              exit 0
            fi
            if [ "${{1:-}}" = "-m" ] && [ "${{2:-}}" = "venv" ]; then
              target="$3"
              printf '%s\\n' "$target" >> "$STUB_LOG/venv.calls"
              mkdir -p "$target/bin"
              cat > "$target/bin/python" <<'VENV_PY'
            #!/usr/bin/env bash
            set -euo pipefail
            n=$(( $(cat "$STUB_LOG/pip.count" 2>/dev/null || echo 0) + 1 ))
            echo "$n" > "$STUB_LOG/pip.count"
            printf '%s\\n' "$*" >> "$STUB_LOG/pip.args"
            req_path=""
            prev=""
            for arg in "$@"; do
              if [ "$prev" = "-r" ]; then req_path="$arg"; fi
              prev="$arg"
            done
            if [ -n "$req_path" ]; then
              cat "$req_path" > "$STUB_LOG/pip.requirements.$n"
            fi
            if [ "$n" -le "${{FAKE_HANGS:-0}}" ]; then exec /bin/sleep 40; fi
            if [ "$n" -le "${{FAKE_FAILURES:-0}}" ]; then exit 1; fi
            printf '#!/usr/bin/env bash\\necho Poetry\\n' > "$(dirname "$0")/poetry"
            chmod +x "$(dirname "$0")/poetry"
            VENV_PY
              chmod +x "$target/bin/python"
              exit 0
            fi
            echo "unexpected python3 invocation: $*" >&2
            exit 99
            """,
        )
        self.stub("sleep", r"""printf '%s\n' "$1" >> "$STUB_LOG/sleep.args" """)

    def stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body).strip() + "\n")
        path.chmod(0o755)

    def run_script(
        self, *args: str, keep_lockfile: bool = True, **fake: str
    ) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "STUB_LOG": str(self.log),
            "TMPDIR": str(self.tmp),
            "POETRY_VENV_DIR": str(self.venv),
            "POETRY_BIN_DIR": str(self.install_bin),
        }
        if keep_lockfile:
            env["POETRY_LOCKFILE"] = str(self.lockfile)
        else:
            env.pop("POETRY_LOCKFILE", None)
        env.update(fake)
        env.pop("POETRY_VERSION", None)
        env.pop("GITHUB_PATH", None)
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def pip_calls(self) -> list[str]:
        path = self.log / "pip.args"
        return path.read_text().splitlines() if path.exists() else []

    def delays(self) -> list[str]:
        path = self.log / "sleep.args"
        return path.read_text().split() if path.exists() else []

    def test_installs_the_version_with_require_hashes_and_binary_only(self):
        github_path = self.tmp / "github_path"
        result = self.run_script("2.2.1", GITHUB_PATH=str(github_path))

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.pip_calls()
        self.assertEqual(len(calls), 1)
        for flag in (
            "-m pip install",
            "--no-cache-dir",
            "--no-input",
            "--require-hashes",
            "--only-binary :all:",
            "--retries 5",
            "--timeout 30",
        ):
            self.assertIn(flag, calls[0])
        req_text = (self.log / "pip.requirements.1").read_text()
        self.assertIn("poetry==2.2.1", req_text)
        self.assertIn("--hash=sha256:", req_text)
        self.assertEqual(self.delays(), [])
        link = self.install_bin / "poetry"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), str(self.venv / "bin" / "poetry"))
        self.assertEqual(github_path.read_text().splitlines(), [str(self.install_bin)])

    @unittest.skipUnless(shutil.which("timeout"), "needs the timeout command")
    def test_a_run_that_stalls_is_cut_off_and_tried_again(self):
        started = time.monotonic()
        result = self.run_script(
            "2.2.1", FAKE_HANGS="1", POETRY_INSTALL_ATTEMPT_SECONDS="1"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.pip_calls()), 2)
        self.assertEqual(self.delays(), ["10"])
        self.assertLess(time.monotonic() - started, 25)

    def test_tries_again_after_pip_install_fails(self):
        result = self.run_script("2.2.1", FAKE_FAILURES="2")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.pip_calls()), 3)
        self.assertEqual(self.delays(), ["10", "30"])
        self.assertIn("Trying again in 10 seconds", result.stdout)
        self.assertTrue((self.install_bin / "poetry").is_symlink())

    def test_fails_once_every_attempt_has_failed_and_cleans_partial_venv_and_link(self):
        self.install_bin.mkdir(parents=True)
        (self.install_bin / "poetry").symlink_to(self.venv / "bin" / "poetry")

        result = self.run_script("2.2.1", FAKE_FAILURES="99")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.pip_calls()), 4)
        self.assertEqual(self.delays(), ["10", "30", "60"])
        self.assertFalse(self.venv.exists())
        self.assertFalse((self.install_bin / "poetry").is_symlink())

    def test_lockfile_resolution_failure_stops_without_retrying(self):
        result = self.run_script("2.2.1", FAKE_RESOLVE_FAIL="1")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.pip_calls(), [])
        self.assertEqual(self.delays(), [])
        self.assertFalse(self.venv.exists())

    def test_refuses_missing_lockfile(self):
        result = self.run_script("2.2.1", POETRY_LOCKFILE=str(self.tmp / "missing.lock"))

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("lockfile not found", result.stderr)
        self.assertEqual(self.pip_calls(), [])

    def test_refuses_to_run_without_a_version(self):
        result = self.run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("usage: install_poetry.sh", result.stderr)
        self.assertEqual(self.pip_calls(), [])

    @unittest.skipIf(sys.version_info < (3, 11), "needs Python 3.11+ tomllib")
    def test_resolves_backend_lockfile_with_wheel_hashes_only(self):
        import tomllib

        data = tomllib.loads(BACKEND_LOCKFILE.read_text(encoding="utf-8"))
        poetry_version = next(
            p["version"] for p in data["package"] if p["name"].lower() == "poetry"
        )
        result = self.run_script(
            poetry_version, POETRY_LOCKFILE=str(BACKEND_LOCKFILE), REAL_RESOLVER="1"
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        reqs = (self.log / "pip.requirements.1").read_text(encoding="utf-8")
        self.assertIn(f"poetry=={poetry_version} \\", reqs)
        for dep in ("cachecontrol==", "filelock==", "httpx==", "zstandard=="):
            self.assertIn(dep, reqs)
        self.assertRegex(reqs, r'(?m)^xattr==\S+ ; \(sys_platform == "darwin"\) \\$')
        self.assertNotIn("socksio==", reqs)
        self.assertNotIn("\nh2==", reqs)
        pkg_lines = [line for line in reqs.splitlines() if line and not line.startswith(" ")]
        self.assertGreaterEqual(len(pkg_lines), 45)
        for line in pkg_lines:
            self.assertTrue(line.endswith("\\"), line)
        pip_args = (self.log / "pip.args").read_text()
        self.assertIn("--require-hashes", pip_args)
        self.assertIn("--only-binary :all:", pip_args)

    @unittest.skipIf(sys.version_info < (3, 11), "needs Python 3.11+ tomllib")
    def test_falls_back_to_pinned_requirements_when_workspace_lockfile_differs(self):
        workspace = self.tmp / "workspace"
        backend_lock = workspace / "autogpt_platform" / "backend" / "poetry.lock"
        backend_lock.parent.mkdir(parents=True)
        backend_lock.write_text(
            '[[package]]\nname = "poetry"\nversion = "9.9.9"\nfiles = []\n',
            encoding="utf-8",
        )
        result = self.run_script(
            "2.2.1",
            keep_lockfile=False,
            GITHUB_WORKSPACE=str(workspace),
            REAL_RESOLVER="1",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        reqs = (self.log / "pip.requirements.1").read_text(encoding="utf-8")
        self.assertIn("poetry==2.2.1 \\", reqs)
        self.assertIn("--require-hashes", (self.log / "pip.args").read_text())

    @unittest.skipIf(sys.version_info < (3, 11), "needs Python 3.11+ tomllib")
    def test_rejects_mismatched_poetry_version(self):
        result = self.run_script(
            "9.9.9", POETRY_LOCKFILE=str(BACKEND_LOCKFILE), REAL_RESOLVER="1"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("poetry==9.9.9 not found", result.stderr)
        self.assertFalse(self.venv.exists())

    @unittest.skipIf(sys.version_info < (3, 11), "needs Python 3.11+ tomllib")
    def test_rejects_package_without_wheel_hash(self):
        bad_lock = self.tmp / "bad.lock"
        bad_lock.write_text(
            textwrap.dedent(
                """\
                [[package]]
                name = "poetry"
                version = "2.2.1"
                files = [
                    {file = "poetry-2.2.1.tar.gz", hash = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
                ]
                """
            ),
            encoding="utf-8",
        )
        result = self.run_script("2.2.1", POETRY_LOCKFILE=str(bad_lock), REAL_RESOLVER="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no .whl sha256 hashes", result.stderr)


if __name__ == "__main__":
    unittest.main()
