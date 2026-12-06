import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MODULES = (
    "backend.batch_executor",
    "backend.scheduler",
    "backend.cli.publish_skills_catalog",
)
PROBE = """
import importlib
import json
import sys
import time
from pathlib import Path

wall = time.perf_counter()
cpu = time.process_time()
module = importlib.import_module(sys.argv[1])
result = {
    "module": sys.argv[1],
    "wall_seconds": time.perf_counter() - wall,
    "cpu_seconds": time.process_time() - cpu,
    "source": module.__file__,
}
assert Path(module.__file__).resolve().is_relative_to(Path.cwd().resolve())
print("IMPORT_RESULT=" + json.dumps(result))
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {"baseline": args.baseline, "candidate": args.candidate}
    results = []
    for module in MODULES:
        for repeat, variants in enumerate(
            (
                ("baseline", "candidate"),
                ("baseline", "candidate"),
                ("candidate", "baseline"),
            )
        ):
            for variant in variants:
                result = measure(module, paths[variant], args.output, variant, repeat)
                results.append(result)
                (args.output / "results.json").write_text(json.dumps(results, indent=2))
                print(json.dumps(result), flush=True)


def measure(module: str, source: Path, output: Path, variant: str, repeat: int) -> dict:
    environment = os.environ.copy()
    environment.pop("PYTHONDONTWRITEBYTECODE", None)
    environment["PYTHONPYCACHEPREFIX"] = str(output / f"pycache-{variant}")
    result = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", PROBE, module],
        cwd=source,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    label = f"{module}-{variant}-{repeat}"
    (output / f"{label}.stdout.txt").write_text(result.stdout)
    (output / f"{label}.stderr.txt").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")
    lines = [
        line for line in result.stdout.splitlines() if line.startswith("IMPORT_RESULT=")
    ]
    if len(lines) != 1:
        raise RuntimeError(f"{label} did not report exactly one successful import")
    timing = json.loads(lines[0].removeprefix("IMPORT_RESULT="))
    imports = []
    for line in result.stderr.splitlines():
        match = re.match(r"import time:\s*(\d+)\s*\|\s*(\d+)\s*\| (.*)", line)
        if match:
            imports.append(
                {
                    "self_us": int(match[1]),
                    "cumulative_us": int(match[2]),
                    "module": match[3].strip(),
                }
            )
    return {
        **timing,
        "variant": variant,
        "repeat": repeat,
        "warmup": repeat == 0,
        "slowest_cumulative": sorted(
            imports, key=lambda row: row["cumulative_us"], reverse=True
        )[:15],
    }


if __name__ == "__main__":
    main()
