import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeql_cache import MANIFEST, OIDS, plan, record, valid

SHA = "a" * 40


class CodeQLCachePolicyTests(unittest.TestCase):
    def test_only_dev_push_and_dispatch_produce_shared_bases(self):
        for event in (
            "push",
            "workflow_dispatch",
            "pull_request",
            "merge_group",
            "schedule",
        ):
            for ref in (
                "refs/heads/dev",
                "refs/heads/master",
                "refs/heads/feature",
                "refs/pull/1/merge",
            ):
                payload = {
                    "pull_request": {"base": {"ref": "release", "sha": SHA}},
                    "merge_group": {"base_ref": "refs/heads/release", "base_sha": SHA},
                }
                with self.subTest(event=event, ref=ref):
                    self.assertEqual(
                        plan(event, payload, ref, SHA)["producer"] == "true",
                        event in {"push", "workflow_dispatch"}
                        and ref == "refs/heads/dev",
                    )

    def test_pull_request_and_queue_consume_their_dev_base(self):
        events = {
            "pull_request": {"pull_request": {"base": {"ref": "dev", "sha": SHA}}},
            "merge_group": {
                "merge_group": {"base_ref": "refs/heads/dev", "base_sha": SHA}
            },
        }
        for name, event in events.items():
            self.assertEqual(
                plan(name, event, "refs/pull/1/merge", "b" * 40),
                {"producer": "false", "consumer": "true", "commit": SHA},
            )

    def test_incomplete_base_commit_fails(self):
        with self.assertRaises(ValueError):
            plan(
                "pull_request",
                {"pull_request": {"base": {"ref": "dev", "sha": "abc"}}},
                "refs/pull/1/merge",
                SHA,
            )


class CodeQLCacheValidationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name)
        (self.database / OIDS).write_text(json.dumps({"app.py": SHA}), encoding="utf-8")
        command = patch(
            "codeql_cache.subprocess.check_output",
            return_value=json.dumps({"overlayBaseSpecifier": "base"}),
        )
        self.resolve = command.start()
        self.addCleanup(command.stop)

    def test_missing_cache_uses_full_analysis(self):
        self.assertFalse(valid(self.database, "key", "codeql"))

    def test_complete_matching_cache_is_reused(self):
        record(self.database, "key", "codeql")
        self.assertTrue(valid(self.database, "key", "codeql"))
        self.assertFalse(valid(self.database, "changed-config", "codeql"))

    def test_changed_source_inventory_uses_full_analysis(self):
        record(self.database, "key", "codeql")
        (self.database / OIDS).write_text(
            json.dumps({"app.py": "b" * 40}), encoding="utf-8"
        )
        self.assertFalse(valid(self.database, "key", "codeql"))

    def test_malformed_manifest_uses_full_analysis(self):
        (self.database / MANIFEST).write_text("broken", encoding="utf-8")
        self.assertFalse(valid(self.database, "key", "codeql"))

    def test_missing_or_malformed_inventory_cannot_be_published(self):
        for data in ({}, [], {"app.py": "missing"}, {"../app.py": SHA}):
            with self.subTest(data=data):
                (self.database / OIDS).write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    record(self.database, "key", "codeql")
        (self.database / OIDS).unlink()
        with self.assertRaises(FileNotFoundError):
            record(self.database, "key", "codeql")

    def test_regular_database_cannot_be_published_or_reused_as_a_base(self):
        record(self.database, "key", "codeql")
        self.resolve.return_value = "{}"
        self.assertFalse(valid(self.database, "key", "codeql"))
        with self.assertRaises(ValueError):
            record(self.database, "key", "codeql")

    def test_failed_database_probe_uses_full_analysis(self):
        record(self.database, "key", "codeql")
        self.resolve.side_effect = subprocess.TimeoutExpired("codeql", 30)
        self.assertFalse(valid(self.database, "key", "codeql"))


if __name__ == "__main__":
    unittest.main()
