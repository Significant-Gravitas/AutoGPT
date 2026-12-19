import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import backend_test_shard
from backend_test_shard import SHARDS, STATIC, shard_args, static_tests


class BackendShardTests(unittest.TestCase):
    def test_all_test_locations_are_assigned_once_with_backend_config(self):
        paths = [
            "backend/data/sample_unit_test.py",
            "backend/copilot/sample_unit_test.py",
            "backend/copilot/tools/sample_unit_test.py",
            "backend/copilot/sdk/sample_unit_test.py",
            "backend/copilot/billing_e2e/sample_unit_test.py",
            "backend/copilot/graphiti/sample_unit_test.py",
            "backend/copilot/dream/sample_unit_test.py",
            "backend/copilot/sdk_like/sample_unit_test.py",
            "backend/util/sample_unit_test.py",
            "backend/util/architecture_sample_unit_test.py",
            # Not source checks: only files directly in backend/util are.
            "backend/util/nested/architecture_nested_unit_test.py",
            "backend/util/architecture_folder/sample_unit_test.py",
            "backend/executor/sample_unit_test.py",
            "backend/api/sample_unit_test.py",
            "backend/api/features/sample_unit_test.py",
            "backend/blocks/sample_unit_test.py",
            "backend/new_folder/sample_unit_test.py",
            "backend/new_unit_test.py",
            "new_top_level/sample_unit_test.py",
            "root_unit_test.py",
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = root / "autogpt_platform/backend"
            backend.mkdir(parents=True)
            (backend / "pyproject.toml").write_text(
                '[tool.pytest.ini_options]\npython_files = ["*_unit_test.py"]\n'
            )
            helpers = root / ".github/scripts"
            helpers.mkdir(parents=True)
            (helpers / "helper_unit_test.py").write_text("def test_helper(): pass\n")
            for index, path in enumerate(paths):
                target = backend / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"def test_case_{index}(): pass\n")
            names = []
            for shard in (*SHARDS, "remainder", STATIC):
                report = root / f"{shard}.xml"
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "--import-mode=importlib",
                        *shard_args(shard, backend),
                        f"--junitxml={report}",
                        "-q",
                    ],
                    cwd=backend,
                    env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                names.extend(
                    case.get("name")
                    for case in ElementTree.parse(report).iter("testcase")
                )
            self.assertCountEqual(
                names, [f"test_case_{i}" for i in range(len(paths))] + ["test_helper"]
            )

    def test_a_shard_leaves_out_the_folders_a_nested_shard_runs(self):
        self.assertEqual(
            shard_args("copilot"),
            [
                "-c",
                "pyproject.toml",
                "backend/copilot",
                *(f"--ignore={path}" for path in SHARDS["copilot-sdk"]),
                *(f"--ignore={path}" for path in static_tests(Path())),
            ],
        )
        self.assertEqual(
            shard_args("copilot-sdk"),
            [
                "-c",
                "pyproject.toml",
                *SHARDS["copilot-sdk"],
                *(f"--ignore={path}" for path in static_tests(Path())),
            ],
        )
        # The order the copilot shard ran them in, which a graphiti test needs.
        self.assertEqual(SHARDS["copilot-sdk"], sorted(SHARDS["copilot-sdk"]))

    def test_static_lists_the_source_checks_and_refuses_to_run_none(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "backend/util/nested").mkdir(parents=True)
            for name in (
                "architecture_b_test.py",
                "architecture_a_test.py",
                "nested/architecture_c_test.py",
                "other_test.py",
            ):
                (root / "backend/util" / name).write_text("")
            self.assertEqual(
                shard_args(STATIC, root),
                [
                    "-c",
                    "pyproject.toml",
                    "backend/util/architecture_a_test.py",
                    "backend/util/architecture_b_test.py",
                ],
            )
            with self.assertRaises(ValueError):
                shard_args(STATIC, root / "backend")

    def test_unknown_shard_is_rejected(self):
        with self.assertRaises(ValueError):
            shard_args("typo")

    def test_workflow_matrix_matches_script_shards(self):
        workflow = (
            Path(__file__).resolve().parents[1] / "workflows/platform-backend-ci.yml"
        )
        line = next(
            line
            for line in workflow.read_text().splitlines()
            if line.strip().startswith("test-shard: [")
        )
        matrix = [
            shard.strip() for shard in line.split("[", 1)[1].rstrip("] ").split(",")
        ]
        self.assertCountEqual(matrix, [*SHARDS, "remainder"])

    def test_main_propagates_pytest_status_and_scopes_docker_tests_to_their_shard(
        self,
    ):
        flags = ("E2E_REDIS_CLUSTER_RESTART", "E2E_CLAMD_CONTAINER")
        for shard, enabled in (
            ("data", {"E2E_REDIS_CLUSTER_RESTART"}),
            ("util", {"E2E_CLAMD_CONTAINER"}),
            ("executor", set()),
            ("api", set()),
            ("copilot", set()),
            ("copilot-sdk", set()),
            ("remainder", set()),
            (STATIC, set()),
        ):
            with (
                self.subTest(shard=shard),
                patch.object(
                    backend_test_shard.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 3),
                ) as run,
                patch.dict(os.environ),
                patch.object(sys, "argv", ["backend_test_shard.py", shard, "--", "-q"]),
                # Wherever the test runs from, there are source checks to run.
                patch.object(
                    backend_test_shard,
                    "static_tests",
                    return_value=["backend/util/architecture_test.py"],
                ),
            ):
                for flag in (
                    *flags,
                    "PYRO_CLIENT_COMM_RETRY",
                    "RPC_CALL_DEADLINE_SECONDS",
                ):
                    os.environ.pop(flag, None)
                self.assertEqual(backend_test_shard.main(), 3)
                self.assertEqual(
                    {f for f in flags if os.environ.get(f) == "1"}, enabled
                )
                self.assertEqual(
                    (
                        os.environ.get("PYRO_CLIENT_COMM_RETRY"),
                        os.environ.get("RPC_CALL_DEADLINE_SECONDS"),
                    ),
                    ("3", "5") if shard == "copilot-sdk" else (None, None),
                )
                run.assert_called_once_with(
                    ["poetry", "run", "pytest", *shard_args(shard), "-q"], check=False
                )
