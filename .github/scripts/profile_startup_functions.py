import cProfile
import importlib
import json
import os
import platform
import pstats
import subprocess
import sys
import time
from pathlib import Path

MODULES = (
    "backend.cli.publish_skills_catalog",
    "backend.rest",
    "backend.db",
)


def profile_import(module: str, output: Path) -> None:
    if module not in MODULES:
        raise ValueError(module)
    profiler = cProfile.Profile()
    profiler.enable()
    importlib.import_module(module)
    profiler.disable()
    profiler.dump_stats(str(output / f"{module}.prof"))
    with (output / f"{module}-stats.txt").open("w") as stream:
        stats = pstats.Stats(profiler, stream=stream)
        stats.sort_stats("cumulative").print_stats(80)
        stats.sort_stats("tottime").print_stats(80)
    rows = [
        {
            "file": key[0],
            "line": key[1],
            "function": key[2],
            "primitive_calls": values[0],
            "calls": values[1],
            "self_seconds": values[2],
            "cumulative_seconds": values[3],
        }
        for key, values in stats.stats.items()
    ]
    rows.sort(key=lambda row: row["cumulative_seconds"], reverse=True)
    (output / f"{module}-functions.json").write_text(json.dumps(rows))


def main() -> None:
    if os.environ.get("GITHUB_ACTIONS") != "true" or sys.platform != "linux":
        raise RuntimeError("Run this profile only on GitHub-hosted Linux")
    output = Path(os.environ["RUNNER_TEMP"]) / "startup-functions"
    output.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        profile_import(sys.argv[1], output)
        return
    summary = {
        "source_sha": os.environ["GITHUB_SHA"],
        "python": platform.python_version(),
        "profiles": [],
    }
    for module in MODULES:
        started = time.perf_counter()
        with (output / f"{module}.log").open("w") as log:
            subprocess.run(
                [sys.executable, __file__, module],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=180,
            )
        summary["profiles"].append(
            {
                "module": module,
                "profiled_process_seconds": time.perf_counter() - started,
            }
        )
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary["profiles"][-1]), flush=True)


if __name__ == "__main__":
    main()
