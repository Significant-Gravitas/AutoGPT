import argparse
import cProfile
import faulthandler
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import pstats
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_info": Path("/proc/cpuinfo").read_text(),
        "source_sha": os.environ["GITHUB_SHA"],
        "lock_sha256": hashlib.sha256(Path("poetry.lock").read_bytes()).hexdigest(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("prisma", "pydantic", "typing-extensions")
        },
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2))
    faulthandler.dump_traceback_later(120, repeat=True)
    profiler = cProfile.Profile()
    start = time.perf_counter()
    cpu_start = time.process_time()
    profiler.enable()
    prisma = importlib.import_module("prisma")
    profiler.disable()
    faulthandler.cancel_dump_traceback_later()
    metadata.update(
        wall_seconds=time.perf_counter() - start,
        cpu_seconds=time.process_time() - cpu_start,
        module_file=prisma.__file__,
    )
    profiler.dump_stats(str(args.output / "prisma-import.prof"))
    with (args.output / "profile.txt").open("w") as output:
        stats = pstats.Stats(profiler, stream=output)
        stats.sort_stats("tottime").print_stats(40)
        stats.sort_stats("cumtime").print_stats(40)
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2))
    print((args.output / "profile.txt").read_text())


if __name__ == "__main__":
    main()
