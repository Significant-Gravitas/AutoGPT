#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys
from pathlib import Path


# A shard runs its paths minus any other shard's paths nested inside them, so
# "copilot" runs backend/copilot without the folders "copilot-sdk" takes.
SHARDS = {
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
    "util": "E2E_CLAMD_CONTAINER",
}

# No test in "copilot-sdk" starts the database manager. Its conftests answer
# database manager calls with a fake (backend/copilot/database_manager_fixtures.py);
# this is the backstop for a call that slips past it, so it fails within a few
# seconds instead of being asked again until the client's five-minute deadline:
# a client is made at most 3 times, and a call is sent again for 5 s at most.
SHARDS_WITHOUT_DATABASE_MANAGER = {"copilot-sdk"}
DEADLINE_WITHOUT_DATABASE_MANAGER_SECONDS = "5"


def _is_within(path: str, parent: str) -> bool:
    return path.startswith(f"{parent}/")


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
        nested = [
            path
            for other, paths in SHARDS.items()
            if other != shard
            for path in paths
            if any(_is_within(path, own) for own in SHARDS[shard])
        ]
        return [
            "-c",
            "pyproject.toml",
            *SHARDS[shard],
            *(f"--ignore={path}" for path in nested),
            *skip_static,
        ]
    if shard != "remainder":
        raise ValueError(f"Unknown backend test shard: {shard}")
    return [
        "-c",
        "pyproject.toml",
        ".",
        "../../.github/scripts",
        *(f"--ignore={path}" for paths in SHARDS.values() for path in paths),
        *skip_static,
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", choices=[*SHARDS, "remainder", STATIC])
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    if flag := SHARD_E2E_FLAGS.get(args.shard):
        os.environ[flag] = "1"
    if args.shard in SHARDS_WITHOUT_DATABASE_MANAGER:
        os.environ["PYRO_CLIENT_COMM_RETRY"] = "3"
        os.environ["RPC_CALL_DEADLINE_SECONDS"] = (
            DEADLINE_WITHOUT_DATABASE_MANAGER_SECONDS
        )
    return subprocess.run(
        ["poetry", "run", "pytest", *shard_args(args.shard), *pytest_args],
        check=False,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
