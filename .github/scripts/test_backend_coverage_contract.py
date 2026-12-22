import fnmatch
import unittest
from pathlib import Path, PurePosixPath

import yaml

from backend_test_shard import SHARDS
from backend_test_split import COVERAGE_DATA

GITHUB = Path(__file__).resolve().parents[1]


def _workflow() -> dict:
    return yaml.safe_load(
        (GITHUB / "workflows/platform-backend-ci.yml").read_text(encoding="utf-8")
    )


def _step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


class BackendCoverageContractTests(unittest.TestCase):
    """The backend shards send their coverage data to one job per Python
    version, which sends Codecov a single report combined from every shard's
    data, or none."""

    def setUp(self):
        self.workflow = _workflow()
        self.jobs = self.workflow["jobs"]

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
        self.assertEqual(
            data_file, COVERAGE_DATA.format(shard="${{ matrix.test-shard }}")
        )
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

    def test_the_data_is_combined_only_once_every_shards_is_there(self):
        coverage = self.jobs["coverage"]
        folder = PurePosixPath(
            _step(coverage, "Download the shards' coverage data")["with"]["path"]
        )
        # The download's path is from the workspace; the steps run in the backend.
        self.assertNotIn("defaults", coverage)
        self.assertEqual(
            str(folder.parent), self.workflow["defaults"]["run"]["working-directory"]
        )
        names = [step.get("name") for step in coverage["steps"]]
        check = _step(coverage, "Check every shard's coverage data is here")
        combine = _step(coverage, "Combine coverage data")
        self.assertLess(names.index(check["name"]), names.index(combine["name"]))
        self.assertIn(
            f"backend_test_split.py coverage --data-dir {folder.name}", check["run"]
        )
        self.assertNotIn("continue-on-error", check)
        # Without an if, a step runs only when every step before it succeeded.
        for step in (check, combine, _step(coverage, "Validate coverage report")):
            self.assertNotIn("if", step)
        self.assertIn(
            f"{folder.name}/{COVERAGE_DATA.format(shard='*')}", combine["run"]
        )

    def test_codecov_gets_one_validated_report_per_python_version(self):
        coverage = self.jobs["coverage"]
        validate = _step(coverage, "Validate coverage report")
        self.assertEqual(validate["id"], "validate-backend-coverage")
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
