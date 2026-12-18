import fnmatch
import unittest
from pathlib import Path

import yaml

from backend_test_shard import SHARDS

GITHUB = Path(__file__).resolve().parents[1]


def _workflow() -> dict:
    return yaml.safe_load(
        (GITHUB / "workflows/platform-backend-ci.yml").read_text(encoding="utf-8")
    )


def _step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


class BackendCoverageContractTests(unittest.TestCase):
    """Codecov merged only about 40 of a commit's uploads when each backend
    shard sent its own, so the shards send their coverage data to one job per
    Python version, which uploads it combined."""

    def setUp(self):
        self.jobs = _workflow()["jobs"]

    def test_the_shards_upload_validated_coverage_data_and_nothing_to_codecov(self):
        test = self.jobs["test"]
        self.assertFalse(
            [s for s in test["steps"] if "codecov" in s.get("uses", "")],
            "a shard uploads to Codecov",
        )
        validate = _step(test, "Validate coverage data")
        self.assertEqual(validate["id"], "validate-coverage-data")
        self.assertEqual(validate["if"], "${{ always() }}")
        self.assertNotIn("continue-on-error", validate)
        upload = _step(test, "Upload coverage data")
        self.assertEqual(
            upload["if"],
            "${{ !cancelled() && steps.validate-coverage-data.outcome == 'success' }}",
        )
        data_file = _step(test, "Test shard")["env"]["COVERAGE_FILE"]
        self.assertTrue(upload["with"]["path"].endswith(data_file))

    def test_each_python_version_combines_every_shards_data(self):
        upload = _step(self.jobs["test"], "Upload coverage data")["with"]["name"]
        coverage = self.jobs["coverage"]
        self.assertEqual(coverage["needs"], ["test"])
        self.assertEqual(coverage["if"], "${{ !cancelled() }}")
        versions = coverage["strategy"]["matrix"]["python-version"]
        self.assertEqual(
            versions, self.jobs["test"]["strategy"]["matrix"]["python-version"]
        )
        download = _step(coverage, "Download the shards' coverage data")["with"]
        self.assertTrue(download["merge-multiple"])
        for version in versions:
            pattern = download["pattern"].replace(
                "${{ matrix.python-version }}", version
            )
            names = {
                upload.replace("${{ matrix.python-version }}", other).replace(
                    "${{ matrix.test-shard }}", shard
                )
                for other in versions
                for shard in SHARDS
            }
            # Every shard of this version, and none of another's.
            self.assertEqual(
                {name for name in names if fnmatch.fnmatchcase(name, pattern)},
                {f"backend-coverage-py{version}-{shard}" for shard in SHARDS},
            )

    def test_codecov_gets_one_validated_report_per_python_version(self):
        coverage = self.jobs["coverage"]
        validate = _step(coverage, "Validate coverage report")
        self.assertEqual(validate["id"], "validate-backend-coverage")
        self.assertEqual(validate["if"], "${{ always() }}")
        self.assertNotIn("continue-on-error", validate)
        self.assertIn("validate_cobertura.py coverage.xml", validate["run"])
        upload = _step(coverage, "Upload coverage report to Codecov")
        self.assertEqual(
            upload["if"],
            "${{ !cancelled() && steps.validate-backend-coverage.outcome == 'success' }}",
        )
        self.assertEqual(upload["with"]["flags"], "platform-backend")
        self.assertEqual(
            upload["with"]["files"], "./autogpt_platform/backend/coverage.xml"
        )
        self.assertTrue(upload["with"]["disable_search"])
        codecov = yaml.safe_load((GITHUB.parent / "codecov.yml").read_text())
        self.assertEqual(
            codecov["flags"]["platform-backend"]["after_n_builds"],
            len(coverage["strategy"]["matrix"]["python-version"]),
        )
