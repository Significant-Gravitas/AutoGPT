import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from complete_ci_migration import complete


class CompleteMigrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "compose.resolved.yml"
        self.output = self.source.with_name("compose.runtime.yml")
        self.compose = {
            "name": "migration-proof",
            "volumes": {"database": {}},
            "services": {
                "db": {"image": "database", "healthcheck": {"test": ["CMD", "true"]}},
                "migrate": {
                    "image": "migration",
                    "depends_on": {"db": {"condition": "service_healthy"}},
                },
                "api": {
                    "image": "app",
                    "depends_on": {
                        "migrate": {"condition": "service_completed_successfully"},
                        "db": {"condition": "service_healthy"},
                    },
                },
            },
        }
        self.write_source()

    def write_source(self):
        self.source.write_text(yaml.safe_dump(self.compose), encoding="utf-8")

    def test_success_preserves_source_and_every_other_dependency(self):
        before = self.source.read_bytes()
        expected = copy.deepcopy(self.compose)
        del expected["services"]["migrate"]
        del expected["services"]["api"]["depends_on"]["migrate"]
        with patch("complete_ci_migration.subprocess.run") as run:
            complete(self.source, self.output)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(yaml.safe_load(self.output.read_text()), expected)
        run.assert_called_once_with(
            [
                "docker",
                "compose",
                "-f",
                str(self.source.resolve()),
                "run",
                "--rm",
                "--no-deps",
                "migrate",
            ],
            check=True,
        )

    def test_failed_migration_leaves_no_runtime_configuration(self):
        before = self.source.read_bytes()
        with patch(
            "complete_ci_migration.subprocess.run",
            side_effect=subprocess.CalledProcessError(7, "docker"),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                complete(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), before)

    def test_rejects_changed_dependency_semantics_before_migration(self):
        self.compose["services"]["api"]["depends_on"]["migrate"][
            "condition"
        ] = "service_healthy"
        self.write_source()
        with patch("complete_ci_migration.subprocess.run") as run:
            with self.assertRaises(ValueError):
                complete(self.source, self.output)
            run.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_rejects_existing_output_before_migration(self):
        self.output.write_text("previous run", encoding="utf-8")
        with patch("complete_ci_migration.subprocess.run") as run:
            with self.assertRaises(ValueError):
                complete(self.source, self.output)
            run.assert_not_called()
        self.assertEqual(self.output.read_text(), "previous run")


if __name__ == "__main__":
    unittest.main()
