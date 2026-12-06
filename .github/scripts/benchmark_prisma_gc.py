import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

from coverage import CoverageData

TESTS = [
    "backend/copilot/executor/processor_cancel_cleanup_test.py",
    "backend/copilot/executor/worker_loop_clients_test.py",
]


def main() -> None:
    if os.environ.get("GITHUB_ACTIONS") != "true" or sys.platform != "linux":
        raise RuntimeError("Run this benchmark on GitHub-hosted Linux only")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).parent
    report = {
        "python": platform.python_version(),
        "source_sha": os.environ["GITHUB_SHA"],
        "lock_sha256": hashlib.sha256(Path("poetry.lock").read_bytes()).hexdigest(),
        "runs": [],
    }
    expected_cases = None
    for index, variant in enumerate(["baseline", "candidate", "candidate", "baseline"]):
        name = f"{index}-{variant}"
        script = scripts / (
            "backend_pytest_gc_baseline.py"
            if variant == "baseline"
            else "backend_pytest.py"
        )
        junit = args.output / f"{name}.xml"
        data_path = args.output / f"{name}.coverage"
        started = time.perf_counter()
        with (args.output / f"{name}.log").open("w") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "-p",
                    "no:cacheprovider",
                    "--cov=backend",
                    "--cov-branch",
                    "--cov-report=",
                    f"--junitxml={junit}",
                    "--durations=20",
                    "-q",
                    *TESTS,
                ],
                env=os.environ | {"COVERAGE_FILE": str(data_path)},
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
            )
        seconds = time.perf_counter() - started
        cases = list(ElementTree.parse(junit).getroot().iter("testcase"))
        identities = sorted((case.get("classname"), case.get("name")) for case in cases)
        if (
            completed.returncode
            or not identities
            or len(identities) != len(set(identities))
            or any(
                any(
                    case.find(tag) is not None
                    for tag in ("failure", "error", "skipped")
                )
                for case in cases
            )
        ):
            raise RuntimeError(f"{name} did not pass every selected test")
        if expected_cases is None:
            expected_cases = identities
        elif identities != expected_cases:
            raise RuntimeError("The variants ran different tests")
        data = CoverageData(basename=str(data_path))
        data.read()
        if not data.has_arcs():
            raise RuntimeError("Branch coverage was not measured")
        coverage = {
            path: sorted(data.arcs(path) or [])
            for path in sorted(data.measured_files())
        }
        (args.output / f"{name}-arcs.json").write_text(json.dumps(coverage))
        report["runs"].append(
            {
                "variant": variant,
                "order": index,
                "seconds": seconds,
                "tests": len(cases),
                "coverage_files": len(coverage),
            }
        )
        (args.output / "summary.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report["runs"][-1]), flush=True)


if __name__ == "__main__":
    main()
