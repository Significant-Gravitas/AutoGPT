"""Offline tests for notify.sh.

Run from this directory with ``python3 -m unittest test_notify``. A stub
``osascript`` on PATH records its arguments, so the tests run on any OS and
never show a real notification or call a webhook.
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

NOTIFY = Path(__file__).resolve().parent / "notify.sh"

STUB_OSASCRIPT = """#!/usr/bin/env python3
import json, os, sys
with open(os.environ["OSASCRIPT_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
"""


class NotifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        stub = self.tmp / "osascript"
        stub.write_text(STUB_OSASCRIPT)
        stub.chmod(0o755)
        self.log = self.tmp / "osascript.log"
        state = self.tmp / "state.json"
        state.write_text("{}")
        self.env = {
            "PATH": f"{self.tmp}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp),
            "OSASCRIPT_LOG": str(self.log),
            "ORCHESTRATOR_STATE_FILE": str(state),
        }

    def notify(self, message):
        result = subprocess.run(
            ["bash", str(NOTIFY), message],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(calls), 1, calls)
        return result.stdout, calls[0]

    @staticmethod
    def script_source(argv):
        """The AppleScript source: every value passed with -e."""
        return [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == "-e"]

    def test_message_is_never_part_of_the_applescript_source(self):
        message = 'PR title" & (do shell script "touch /tmp/pwned") & "'
        _, argv = self.notify(message)
        for line in self.script_source(argv):
            self.assertNotIn("do shell script", line)
            self.assertNotIn("PR title", line)
        self.assertEqual(argv[-1], message)

    def test_plain_message_is_shown_and_printed(self):
        stdout, argv = self.notify("Agent work:1 done")
        self.assertEqual(argv[-1], "Agent work:1 done")
        self.assertIn("display notification", " ".join(self.script_source(argv)))
        self.assertEqual(stdout.strip(), "Agent work:1 done")


if __name__ == "__main__":
    unittest.main()
