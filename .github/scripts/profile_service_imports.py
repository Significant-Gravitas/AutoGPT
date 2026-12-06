import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

MODULES = (
    "prisma",
    "backend.cli.publish_skills_catalog",
    "backend.db",
    "backend.rest",
    "backend.ws",
    "backend.scheduler",
    "backend.batch_executor",
    "backend.notification",
    "backend.exec",
    "backend.copilot.executor.__main__",
)


def main():
    output = Path(os.environ["RUNNER_TEMP"]) / "service-imports"
    output.mkdir(exist_ok=True)
    results = []
    for repeat in range(2):
        for module in MODULES:
            started = time.monotonic()
            with (output / f"{module}-{repeat}.log").open("w") as log:
                try:
                    process = subprocess.run(
                        [sys.executable, "-X", "importtime", "-c", f"import {module}"],
                        stdout=log,
                        stderr=log,
                        timeout=120,
                        check=False,
                    )
                    returncode = process.returncode
                except subprocess.TimeoutExpired:
                    returncode = 124
            records = []
            for line in (output / f"{module}-{repeat}.log").read_text().splitlines():
                match = re.match(r"import time:\s+(\d+)\s+\|\s+(\d+)\s+\| (.+)", line)
                if match:
                    records.append(
                        {
                            "self_us": int(match[1]),
                            "cumulative_us": int(match[2]),
                            "module": match[3].strip(),
                        }
                    )
            result = {
                "module": module,
                "repeat": repeat,
                "seconds": time.monotonic() - started,
                "returncode": returncode,
                "largest_self": sorted(
                    records, key=lambda record: record["self_us"], reverse=True
                )[:30],
                "largest_cumulative": sorted(
                    records, key=lambda record: record["cumulative_us"], reverse=True
                )[:30],
            }
            results.append(result)
            print(module, repeat, round(result["seconds"], 2), returncode, flush=True)
            (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(result["returncode"] for result in results):
        raise SystemExit("At least one service import failed; inspect its log")


if __name__ == "__main__":
    main()
