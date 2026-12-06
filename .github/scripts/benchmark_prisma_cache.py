import argparse
import compileall
import hashlib
import importlib.util
import json
import os
import platform
import py_compile
import subprocess
import sys
import time
from pathlib import Path

IMPORT_PROBE = """
import hashlib, json, sys, time, typing_extensions
if len(sys.argv) > 1:
    import coverage
    cov = coverage.Coverage(source=['backend'], branch=True, data_file=None)
    cov.start()
before = set(sys.modules)
started = time.perf_counter()
import prisma.types as types
import_seconds = time.perf_counter() - started
backend_imports = sorted(name for name in set(sys.modules) - before if name == 'backend' or name.startswith('backend.'))
if len(sys.argv) > 1:
    cov.stop()
contracts = []
for name, value in sorted(vars(types).items()):
    if typing_extensions.is_typeddict(value):
        contracts.append([name, sorted(value.__required_keys__), sorted(value.__optional_keys__), sorted(value.__readonly_keys__), sorted(value.__mutable_keys__), value.__total__])
print(json.dumps({'import_seconds': import_seconds, 'backend_imports': backend_imports, 'contract': {'count': len(contracts), 'sha256': hashlib.sha256(json.dumps(contracts, sort_keys=True).encode()).hexdigest()}}))
"""


def measure(label: str) -> dict:
    start = time.perf_counter()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            IMPORT_PROBE,
            *(["coverage"] if label == "covered" else []),
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    )
    report = json.loads(result.stdout)
    return {
        "mode": label,
        "seconds": time.perf_counter() - start,
        **report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["seed", "warm"], required=True)
    parser.add_argument("--cache-hit", choices=["true", "false"], required=True)
    args = parser.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Run this benchmark only on a disposable hosted runner")
    if args.phase == "warm" and args.cache_hit != "true":
        raise RuntimeError(
            "The warm probe did not restore a validated generated client"
        )
    spec = importlib.util.find_spec("prisma")
    if spec is None or spec.origin is None:
        raise RuntimeError("Prisma package is missing")
    package = Path(spec.origin).parent.resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Expected Prisma inside the disposable environment")
    args.output.mkdir(parents=True, exist_ok=True)
    timings = [measure("action-first-import")]
    for mode in ("cold", "checked-hash", "checked-hash", "cold"):
        for path in package.rglob("*.pyc"):
            path.unlink()
        if mode == "checked-hash":
            start = time.perf_counter()
            if not compileall.compile_dir(
                str(package),
                quiet=1,
                force=True,
                invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
            ):
                raise RuntimeError("Prisma bytecode compilation failed")
            print(f"Compilation: {time.perf_counter() - start:.3f}s", flush=True)
        timings.append(measure(mode))
    for mode in ("covered", "uncovered", "uncovered", "covered"):
        timings.append(measure(mode))
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "phase": args.phase,
        "cache_hit": args.cache_hit == "true",
        "source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "types_sha256": hashlib.sha256((package / "types.py").read_bytes()).hexdigest(),
        "timings": timings,
    }
    (args.output / "results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    expected = timings[0]["contract"]
    if expected["count"] == 0 or any(row["contract"] != expected for row in timings):
        raise RuntimeError("Generated type contracts are missing or changed")


if __name__ == "__main__":
    main()
