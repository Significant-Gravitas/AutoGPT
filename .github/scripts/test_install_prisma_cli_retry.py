import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("install-prisma-cli-with-retry.sh")
BASH = (
    str(Path("C:/Program Files/Git/bin/bash.exe"))
    if sys.platform == "win32"
    else shutil.which("bash")
)


class InstallPrismaCLIRetryTests(unittest.TestCase):
    def run_install(self, failures, hangs=0):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            poetry = root / "poetry"
            poetry.write_text(
                "#!/usr/bin/env bash\n"
                '[[ "$*" == "run prisma --version" ]] || exit 90\n'
                'count=0; [[ ! -f "$COUNTER" ]] || read -r count < "$COUNTER"\n'
                'count=$((count + 1)); echo "$count" > "$COUNTER"\n'
                # A stalled install, which only the attempt's time limit ends.
                # `command -p` skips the `sleep` stub below.
                "if ((count <= HANGS)); then command -p sleep 60; exit 0; fi\n"
                "((count > FAILURES))\n",
                newline="\n",
            )
            sleep = root / "sleep"
            sleep.write_text(
                '#!/usr/bin/env bash\necho "$1" >> "$DELAYS"\n', newline="\n"
            )
            script = root / "install.sh"
            script.write_text(SCRIPT.read_text(), newline="\n")
            poetry.chmod(0o755)
            sleep.chmod(0o755)
            result = subprocess.run(
                [
                    BASH,
                    "-c",
                    'export PATH="$(cd "$STUB_BIN" && pwd):$PATH"; exec bash "$@"',
                    "bash",
                    str(script),
                ],
                env={
                    **os.environ,
                    "STUB_BIN": directory,
                    "COUNTER": str(root / "counter"),
                    "DELAYS": str(root / "delays"),
                    "FAILURES": str(failures),
                    "HANGS": str(hangs),
                    "PRISMA_CLI_ATTEMPT_TIMEOUT": "1",
                },
                timeout=50,
                capture_output=True,
                text=True,
            )
            count = (
                int((root / "counter").read_text())
                if (root / "counter").exists()
                else 0
            )
            delays = (
                (root / "delays").read_text().splitlines()
                if (root / "delays").exists()
                else []
            )
            return result, count, delays

    def test_success_after_zero_one_or_two_failures(self):
        for failures in (0, 1, 2):
            with self.subTest(failures=failures):
                result, count, delays = self.run_install(failures)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(count, failures + 1)
                self.assertEqual(delays, ["15", "30"][:failures])

    def test_terminal_failure_is_not_reported_as_success(self):
        result, count, delays = self.run_install(3)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(count, 3)
        self.assertEqual(delays, ["15", "30"])

    @unittest.skipIf(shutil.which("timeout") is None, "needs coreutils timeout")
    def test_a_stalled_attempt_is_stopped_and_retried(self):
        result, count, delays = self.run_install(0, hangs=1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(count, 2)
        self.assertEqual(delays, ["15"])
