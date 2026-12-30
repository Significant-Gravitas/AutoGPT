"""Offline tests for how the orchestrate scripts write the state file.

Run from this directory with ``python3 -m unittest test_state_file``. A stub
``tmux`` on PATH stands in for the fleet, so nothing real is polled.
"""

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class StateFileTest(unittest.TestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)
        stub = self.tmp / "tmux"
        stub.write_text("#!/bin/bash\nexit 0\n")
        stub.chmod(0o755)
        self.state = self.tmp / "state.json"
        self.state.write_text(json.dumps({"active": True, "agents": []}))
        self.env = {
            "PATH": f"{self.tmp}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp),
            "ORCHESTRATOR_STATE_FILE": str(self.state),
        }

    def bash(self, script, **kwargs):
        return subprocess.run(
            ["bash", "-c", script],
            env=self.env,
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=60,
            **kwargs,
        )

    def leftovers(self):
        return sorted(
            p.name for p in self.tmp.iterdir() if p.name.startswith("state.json.")
        )

    def test_poll_cycle_leaves_another_writers_temp_file_alone(self):
        # spawn-agent.sh and run-loop.sh used to stage writes in ${STATE_FILE}.tmp,
        # and poll-cycle.sh's EXIT trap deleted that path mid-write.
        foreign = self.tmp / "state.json.tmp"
        foreign.write_text("in-flight write")
        result = self.bash("bash ./poll-cycle.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(
            foreign.exists(), "poll-cycle.sh deleted another writer's temp file"
        )

    def test_concurrent_write_survives_a_poll(self):
        writer = subprocess.Popen(
            [
                "bash",
                "-c",
                'STATE_FILE="$ORCHESTRATOR_STATE_FILE"; . ./state-file.sh; { sleep 2; jq \'.agents += [{"window": "work:9"}]\' '
                '"$ORCHESTRATOR_STATE_FILE"; } | write_state_file',
            ],
            env=self.env,
            cwd=HERE,
        )
        self.addCleanup(writer.kill)
        time.sleep(0.5)
        poll = self.bash("bash ./poll-cycle.sh")
        self.assertEqual(poll.returncode, 0, poll.stderr)
        self.assertEqual(writer.wait(timeout=30), 0)
        self.assertEqual(
            json.loads(self.state.read_text())["agents"], [{"window": "work:9"}]
        )
        self.assertEqual(self.leftovers(), [])

    def test_invalid_json_keeps_the_old_state(self):
        before = self.state.read_text()
        result = self.bash(
            'STATE_FILE="$ORCHESTRATOR_STATE_FILE"; . ./state-file.sh; printf \'{"agents": [\' | write_state_file'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.state.read_text(), before)
        self.assertEqual(self.leftovers(), [])

    def test_failed_producer_keeps_the_old_state(self):
        before = self.state.read_text()
        result = self.bash(
            'set -o pipefail; STATE_FILE="$ORCHESTRATOR_STATE_FILE"; . ./state-file.sh; '
            'jq ".nope |= error(\\"boom\\")" "$ORCHESTRATOR_STATE_FILE" | write_state_file'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.state.read_text(), before)
        self.assertEqual(self.leftovers(), [])

    def test_empty_and_whitespace_stdin_keeps_the_old_state(self):
        before = self.state.read_text()
        for payload in ("", "   \n\t "):
            with self.subTest(payload=payload):
                result = self.bash(
                    'STATE_FILE="$ORCHESTRATOR_STATE_FILE"; . ./state-file.sh; write_state_file',
                    input=payload,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.state.read_text(), before)
                self.assertEqual(self.leftovers(), [])

    def test_non_object_json_keeps_the_old_state(self):
        before = self.state.read_text()
        for payload in ("[]", "null", "{}{}"):
            with self.subTest(payload=payload):
                result = self.bash(
                    'STATE_FILE="$ORCHESTRATOR_STATE_FILE"; . ./state-file.sh; write_state_file',
                    input=payload,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.state.read_text(), before)
                self.assertEqual(self.leftovers(), [])

    def test_partial_output_before_producer_failure_keeps_the_old_state(self):
        # First JSON object is valid, trailing bytes fail jq with exit 5;
        # command-mode write_state_file must not commit the valid prefix.
        malformed = '{"agents":[]}\n{"agents":'
        self.state.write_text(malformed)
        result = self.bash(
            'STATE_FILE="$ORCHESTRATOR_STATE_FILE"; . ./state-file.sh; '
            'write_state_file jq \'.agents += [{"window": "work:9"}]\' "$ORCHESTRATOR_STATE_FILE"'
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.state.read_text(), malformed)
        self.assertEqual(self.leftovers(), [])


if __name__ == "__main__":
    unittest.main()
