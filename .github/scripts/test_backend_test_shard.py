import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import yaml

import backend_test_shard
import backend_test_split
from backend_test_shard import (
    GROUPS,
    GROUPS_WITH_THE_SERVER,
    PARTS,
    REMAINDER,
    SCRIPTS,
    SHARDS,
    STATIC,
    group_args,
    shard_args,
    static_tests,
)

# Files in each group, at least as many as it has parts, so no part is empty.
SAMPLE_PATHS = [
    *(f"backend/data/sample_{i}_unit_test.py" for i in range(2)),
    "backend/data/nested/sample_unit_test.py",
    *(f"backend/copilot/sample_{i}_unit_test.py" for i in range(3)),
    "backend/copilot/tools/sample_unit_test.py",
    "backend/copilot/sdk_like/sample_unit_test.py",
    "backend/copilot/sdk/sample_unit_test.py",
    "backend/copilot/billing_e2e/sample_unit_test.py",
    "backend/copilot/graphiti/sample_unit_test.py",
    "backend/copilot/dream/sample_unit_test.py",
    "backend/util/sample_unit_test.py",
    "backend/util/architecture_sample_unit_test.py",
    # Not source checks: only files directly in backend/util are.
    "backend/util/nested/architecture_nested_unit_test.py",
    "backend/util/architecture_folder/sample_unit_test.py",
    *(f"backend/executor/sample_{i}_unit_test.py" for i in range(6)),
    *(f"backend/api/sample_{i}_unit_test.py" for i in range(7)),
    "backend/api/features/sample_unit_test.py",
    "backend/blocks/sample_unit_test.py",
    "backend/new_folder/sample_unit_test.py",
    "backend/new_unit_test.py",
    "new_top_level/sample_unit_test.py",
    "root_unit_test.py",
]

# The backend's own server fixture, which says which part started it, and the
# stand-ins two folders define instead, as backend/util's and copilot/tools' do.
SERVER = """import os

import pytest


@pytest.fixture(scope="session")
def server(request):
    with open(os.environ["SERVER_STARTS"], "a") as starts:
        starts.write(request.config.getoption("test_part") + "\\n")
"""
STAND_IN = """import pytest


@pytest.fixture(scope="session")
def server():
    pass
"""
CONFTESTS = {
    "backend/conftest.py": SERVER,
    "backend/api/features/conftest.py": STAND_IN,
    "backend/copilot/tools/conftest.py": STAND_IN,
}


class BackendShardTests(unittest.TestCase):
    def test_every_test_runs_in_exactly_one_shard_and_the_parts_report_it(self):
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
            for index, path in enumerate(SAMPLE_PATHS):
                target = backend / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"def test_case_{index}(): pass\n")
            for path, source in CONFTESTS.items():
                (backend / path).parent.mkdir(parents=True, exist_ok=True)
                (backend / path).write_text(source)
            starts = root / "server-starts"
            reports = root / "reports"
            names = []
            for shard in (*SHARDS, STATIC):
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
                    env={
                        **os.environ,
                        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                        "PYTHONPATH": str(SCRIPTS),
                        "SERVER_STARTS": str(starts),
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                names.extend(
                    case.get("name")
                    for case in ElementTree.parse(report).iter("testcase")
                )
                if shard != STATIC:
                    artifact = reports / f"backend-test-reports-py3.12-{shard}"
                    artifact.mkdir(parents=True)
                    (backend / f"split-{shard}.json").rename(
                        artifact / f"split-{shard}.json"
                    )
            self.assertCountEqual(
                names,
                [f"test_case_{i}" for i in range(len(SAMPLE_PATHS))] + ["test_helper"],
            )
            self.assertEqual(backend_test_split.verify(reports), [])
            # Every part of a group that runs with the server started it, but
            # api-1 and copilot-5, whose one file each sees only a stand-in,
            # and remainder-1, whose two files see none: the one under
            # .github/scripts and new_top_level's. remainder-2 started it for
            # its backend file and left root_unit_test.py alone. The other
            # groups' parts left it alone.
            self.assertCountEqual(
                starts.read_text().split(),
                [
                    f"{group}:{part}/{PARTS[group]}"
                    for group in GROUPS_WITH_THE_SERVER
                    for part in range(1, PARTS[group] + 1)
                    if (group, part) not in {("api", 1), ("copilot", 5), (REMAINDER, 1)}
                ],
            )

    def test_a_group_leaves_out_the_folders_a_nested_group_runs(self):
        static = [f"--ignore={path}" for path in static_tests(Path())]
        self.assertEqual(
            group_args("copilot", static_tests(Path())),
            [
                "-c",
                "pyproject.toml",
                "backend/copilot",
                *(f"--ignore={path}" for path in GROUPS["copilot-sdk"]),
                *static,
            ],
        )
        self.assertEqual(
            group_args("copilot-sdk", static_tests(Path())),
            ["-c", "pyproject.toml", *GROUPS["copilot-sdk"], *static],
        )
        # The order the copilot shard ran them in, which a graphiti test needs.
        self.assertEqual(GROUPS["copilot-sdk"], sorted(GROUPS["copilot-sdk"]))

    def test_a_shard_runs_its_part_of_its_group(self):
        self.assertEqual(
            shard_args("copilot-sdk-2"),
            [
                *group_args("copilot-sdk", static_tests(Path())),
                "-p",
                "backend_test_split",
                f"--test-part=copilot-sdk:2/{PARTS['copilot-sdk']}",
                "--test-part-report=split-copilot-sdk-2.json",
            ],
        )
        self.assertEqual(
            shard_args(f"{REMAINDER}-1")[:4],
            ["-c", "pyproject.toml", ".", "../../.github/scripts"],
        )
        for shard in SHARDS:
            group = backend_test_shard.shard_group(shard)
            self.assertEqual(
                "--test-part-server" in shard_args(shard),
                group in GROUPS_WITH_THE_SERVER,
            )
        self.assertLessEqual(GROUPS_WITH_THE_SERVER, set(PARTS))
        self.assertFalse(
            GROUPS_WITH_THE_SERVER & backend_test_shard.GROUPS_WITHOUT_DATABASE_MANAGER
        )

    def test_every_remainder_part_starts_the_server(self):
        # Run in one job, remainder started it about a third of the way
        # through, so most of its tests ran with it up.
        for part in range(1, PARTS[REMAINDER] + 1):
            with self.subTest(part=part):
                self.assertIn("--test-part-server", shard_args(f"{REMAINDER}-{part}"))

    def test_every_group_has_parts_and_every_part_a_shard(self):
        self.assertCountEqual(PARTS, [*GROUPS, REMAINDER])
        self.assertEqual(len(SHARDS), sum(PARTS.values()))
        self.assertEqual(len(set(SHARDS)), len(SHARDS))
        for group, parts in PARTS.items():
            for part in range(1, parts + 1):
                self.assertEqual(
                    backend_test_shard.shard_group(f"{group}-{part}"), group
                )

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
        for shard in ("typo", "api", "api-0", f"api-{PARTS['api'] + 1}", "api-x"):
            with self.subTest(shard=shard), self.assertRaises(ValueError):
                shard_args(shard)

    def test_workflow_matrix_matches_script_shards(self):
        workflow = yaml.safe_load(
            (
                Path(__file__).resolve().parents[1]
                / "workflows/platform-backend-ci.yml"
            ).read_text()
        )
        matrix = workflow["jobs"]["test"]["strategy"]["matrix"]
        self.assertEqual(matrix["test-shard"], SHARDS)

    def test_main_propagates_pytest_status_and_scopes_docker_tests_to_their_shard(
        self,
    ):
        flags = ("E2E_REDIS_CLUSTER_RESTART", "E2E_CLAMD_CONTAINER")
        for shard, enabled in (
            ("data-1", {"E2E_REDIS_CLUSTER_RESTART"}),
            (f"data-{PARTS['data']}", {"E2E_REDIS_CLUSTER_RESTART"}),
            ("util-1", {"E2E_CLAMD_CONTAINER"}),
            (f"util-{PARTS['util']}", {"E2E_CLAMD_CONTAINER"}),
            ("executor-1", set()),
            ("api-1", set()),
            ("copilot-1", set()),
            ("copilot-sdk-1", set()),
            (f"copilot-sdk-{PARTS['copilot-sdk']}", set()),
            (f"{REMAINDER}-1", set()),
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
                    "PYTHONPATH",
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
                    ("3", "5") if shard.startswith("copilot-sdk-") else (None, None),
                )
                self.assertEqual(
                    os.environ.get("PYTHONPATH"),
                    None if shard == STATIC else str(SCRIPTS),
                )
                run.assert_called_once_with(
                    ["poetry", "run", "pytest", *shard_args(shard), "-q"], check=False
                )
