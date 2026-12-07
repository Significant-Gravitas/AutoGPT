#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

SHARDS = {
    "data": ["backend/data"],
    "copilot": ["backend/copilot"],
    "memory-experts": [
        "backend/copilot/dream",
        "backend/copilot/graphiti",
        "backend/api/features/experts",
    ],
    "sdk-billing": ["backend/copilot/sdk", "backend/copilot/billing_e2e"],
    "billing-threads": [
        "backend/copilot/billing_e2e/thread_billing_test.py",
        "backend/executor/billing_e2e",
    ],
    "util-executor": ["backend/util", "backend/executor"],
    "api": ["backend/api"],
}
PARTITIONS = {shard: 4 for shard in (*SHARDS, "remainder")}
PARTITIONS["billing-threads"] = 3
PARTITIONS["copilot"] = 8
PARTITIONS["api"] = 8
PARTITIONS["util-executor"] = 8
PARTITIONS["memory-experts"] = 6
PARTITIONS["remainder"] = 6
CASE_SPLIT_FILES = {"backend/api/features/experts/experts_db_test.py": 2}


def report_shards(partitioned: bool = False) -> list[str]:
    """Enumerate every required report identity independently of uploaded files."""
    return [
        f"{shard}-{part}" if partitioned else shard
        for shard, count in PARTITIONS.items()
        for part in range(1, (count if partitioned else 1) + 1)
    ]


# The source checks read the code and start nothing, so they give the same
# answer on every Python version and gain nothing from coverage. The "static"
# job runs them once, on one Python, without coverage, and every shard leaves
# them out. Both sides use the same list of files, so none runs twice or
# never.
STATIC = "static"
STATIC_TESTS = "backend/util/architecture*_test.py"


def static_tests(root: Path) -> list[str]:
    """The source check files under *root*, the backend folder."""
    return sorted(path.relative_to(root).as_posix() for path in root.glob(STATIC_TESTS))


# The docker-backed e2e tests a shard turns on; elsewhere they skip unless asked.
SHARD_E2E_FLAGS = {
    "data": "E2E_REDIS_CLUSTER_RESTART",
    "util-executor": "E2E_CLAMD_CONTAINER",
}

# SDK billing tests do not start the database manager.
SHARDS_WITHOUT_DATABASE_MANAGER = {"sdk-billing"}


def shard_args(shard: str, root: Path = Path()) -> list[str]:
    """pytest's arguments for *shard*, run from *root*, the backend folder."""
    static = static_tests(root)
    if shard == STATIC:
        # With no paths, pytest would run every test under the folder.
        if not static:
            raise ValueError(f"No source checks match {STATIC_TESTS} in {root}")
        return ["-c", "pyproject.toml", *static]
    skip_static = [f"--ignore={path}" for path in static]
    if shard in SHARDS:
        paths = SHARDS[shard]
        # Nested groups own their subtrees, including individually split files.
        ignored = [
            path
            for other, group in SHARDS.items()
            if other != shard
            for path in group
            if any(PurePosixPath(path).is_relative_to(parent) for parent in paths)
        ]
    elif shard == "remainder":
        paths = [".", "../../.github/scripts"]
        ignored = [path for group in SHARDS.values() for path in group]
    else:
        raise ValueError(f"Unknown backend test shard: {shard}")
    return [
        "-c",
        "pyproject.toml",
        *paths,
        *(f"--ignore={path}" for path in ignored),
        *skip_static,
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=["paths", "weighted"], default="paths")
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("shard", choices=[*SHARDS, "remainder", STATIC])
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 <= args.partition <= PARTITIONS.get(args.shard, 0):
        parser.error("partition is outside the configured shard range")
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    if args.shard == STATIC:
        if args.layout != "paths":
            parser.error("source checks run independently of the weighted layout")
        return subprocess.run(
            ["poetry", "run", "pytest", *shard_args(STATIC), *pytest_args],
            check=False,
        ).returncode
    for shard, flag in SHARD_E2E_FLAGS.items():
        if args.layout == "weighted" or args.shard == shard:
            os.environ[flag] = "1"
    if args.layout == "paths" and args.shard in SHARDS_WITHOUT_DATABASE_MANAGER:
        os.environ["PYRO_CLIENT_COMM_RETRY"] = "3"
    os.environ["BACKEND_TEST_SHARD"] = args.shard
    os.environ["BACKEND_TEST_LAYOUT"] = args.layout
    os.environ["BACKEND_TEST_PARTITION"] = str(args.partition)
    scripts = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        part for part in (scripts, os.environ.get("PYTHONPATH", "")) if part
    )
    selected = (
        shard_args(args.shard)
        if args.layout == "paths"
        else [
            "-c",
            "pyproject.toml",
            ".",
            "../../.github/scripts",
            *(f"--ignore={path}" for path in static_tests(Path())),
        ]
    )
    os.environ["BACKEND_TEST_LAUNCH_TIME"] = str(time.perf_counter())
    return subprocess.run(
        [
            "poetry",
            "run",
            "python",
            str(Path(__file__).with_name("backend_pytest.py")),
            "-p",
            "backend_shard_plugin",
            *selected,
            *pytest_args,
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
