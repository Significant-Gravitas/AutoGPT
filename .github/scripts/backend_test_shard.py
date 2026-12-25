#!/usr/bin/env python3

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

# A group runs its paths minus any other group's paths nested inside them, so
# "copilot" runs backend/copilot without the folders "copilot-sdk" takes.
GROUPS = {
    "data": ["backend/data"],
    "copilot": ["backend/copilot"],
    # In the order they ran inside "copilot": a graphiti test fails on what
    # the sdk tests leave for the garbage collector.
    "copilot-sdk": [
        "backend/copilot/billing_e2e",
        "backend/copilot/dream",
        "backend/copilot/graphiti",
        "backend/copilot/sdk",
    ],
    "util": ["backend/util"],
    "executor": ["backend/executor"],
    "api": ["backend/api"],
}
# Every test file no group's paths hold.
REMAINDER = "remainder"

# How many CI jobs each group's tests run in. Every part collects the whole
# group and runs the files backend_test_split.py assigns it by their measured
# times (backend-test-durations.json), so each holds about the same share of
# the group's time. Every job also spends about 5 minutes on setup, starting
# the services and the server, and collection, whatever it runs, so these keep
# each part's tests near 4 minutes and the job well under 15.
PARTS = {
    "data": 3,
    "copilot": 5,
    "copilot-sdk": 2,
    "util": 2,
    "executor": 6,
    "api": 8,
    REMAINDER: 4,
}

# The workflow's test-shard matrix: "<group>-<part>".
SHARDS = [
    f"{group}-{part}"
    for group in (*GROUPS, REMAINDER)
    for part in range(1, PARTS[group] + 1)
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


# The docker-backed e2e tests a group turns on; elsewhere they skip unless
# asked. Every part of the group gets the flag; the one with the test runs it.
GROUP_E2E_FLAGS = {
    "data": "E2E_REDIS_CLUSTER_RESTART",
    "util": "E2E_CLAMD_CONTAINER",
}

# No test in "copilot-sdk" starts the database manager. Its conftests answer
# database manager calls with a fake (backend/copilot/database_manager_fixtures.py);
# this is the backstop for a call that slips past it, so it fails within a few
# seconds instead of being asked again until the client's five-minute deadline:
# a client is made at most 3 times, and a call is sent again for 5 s at most.
GROUPS_WITHOUT_DATABASE_MANAGER = {"copilot-sdk"}
DEADLINE_WITHOUT_DATABASE_MANAGER_SECONDS = "5"

# Run in one job, these groups started the backend's server before most of
# their tests: data, copilot, executor and api at or near their first test,
# remainder about a third of the way through, at blocks/sql_query_block_test.py.
# A test can rely on that without asking for it, as some did, so every part of
# them starts it for its tests (backend_test_split.request_the_server). util
# and copilot-sdk never run it.
GROUPS_WITH_THE_SERVER = {"data", "copilot", "executor", "api", REMAINDER}


def _is_within(path: str, parent: str) -> bool:
    return path.startswith(f"{parent}/")


def shard_group(shard: str) -> str:
    """The group a shard is a part of: ``"copilot-sdk-2"`` is ``"copilot-sdk"``."""
    match = re.fullmatch(r"(.+)-([1-9][0-9]*)", shard)
    if not match or shard not in SHARDS:
        raise ValueError(f"Unknown backend test shard: {shard}")
    return match.group(1)


def shard_args(shard: str, root: Path = Path()) -> list[str]:
    """pytest's arguments for *shard*, run from *root*, the backend folder."""
    static = static_tests(root)
    if shard == STATIC:
        # With no paths, pytest would run every test under the folder.
        if not static:
            raise ValueError(f"No source checks match {STATIC_TESTS} in {root}")
        return ["-c", "pyproject.toml", *static]
    group = shard_group(shard)
    part = int(shard.rsplit("-", 1)[1])
    return [
        *group_args(group, static),
        "-p",
        "backend_test_split",
        f"--test-part={group}:{part}/{PARTS[group]}",
        f"--test-part-report=split-{shard}.json",
        *(["--test-part-server"] if group in GROUPS_WITH_THE_SERVER else []),
    ]


def group_args(group: str, static: list[str]) -> list[str]:
    """pytest's arguments for all of *group*'s tests but the source checks."""
    skip_static = [f"--ignore={path}" for path in static]
    if group == REMAINDER:
        return [
            "-c",
            "pyproject.toml",
            ".",
            "../../.github/scripts",
            *(f"--ignore={path}" for paths in GROUPS.values() for path in paths),
            *skip_static,
        ]
    nested = [
        path
        for other, paths in GROUPS.items()
        if other != group
        for path in paths
        if any(_is_within(path, own) for own in GROUPS[group])
    ]
    return [
        "-c",
        "pyproject.toml",
        *GROUPS[group],
        *(f"--ignore={path}" for path in nested),
        *skip_static,
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", choices=[*SHARDS, STATIC])
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    if args.shard != STATIC:
        group = shard_group(args.shard)
        if flag := GROUP_E2E_FLAGS.get(group):
            os.environ[flag] = "1"
        if group in GROUPS_WITHOUT_DATABASE_MANAGER:
            os.environ["PYRO_CLIENT_COMM_RETRY"] = "3"
            os.environ["RPC_CALL_DEADLINE_SECONDS"] = (
                DEADLINE_WITHOUT_DATABASE_MANAGER_SECONDS
            )
        # Where pytest finds the split plugin (-p backend_test_split).
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(SCRIPTS), os.environ.get("PYTHONPATH")])
        )
    return subprocess.run(
        ["poetry", "run", "pytest", *shard_args(args.shard), *pytest_args],
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
