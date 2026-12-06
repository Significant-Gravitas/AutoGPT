import argparse
import copy
import subprocess
from pathlib import Path

import yaml


def runtime_compose(compose: dict) -> dict:
    result = copy.deepcopy(compose)
    if not result.get("name"):
        raise ValueError("The resolved Compose project must have an explicit name")
    services = result["services"]
    if "migrate" not in services:
        raise ValueError("The resolved Compose project has no migration service")
    del services["migrate"]
    for name, service in services.items():
        dependencies = service.get("depends_on", {})
        if "migrate" not in dependencies:
            continue
        if (
            not isinstance(dependencies, dict)
            or dependencies["migrate"].get("condition")
            != "service_completed_successfully"
        ):
            raise ValueError(f"Unexpected migration dependency for {name}")
        del dependencies["migrate"]
    return result


def complete(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if source.parent != output.parent or source == output or output.exists():
        raise ValueError("Runtime Compose output must be a new adjacent file")
    compose = yaml.safe_load(source.read_text(encoding="utf-8"))
    runtime = runtime_compose(compose)
    subprocess.run(
        ["docker", "compose", "-f", str(source), "run", "--rm", "--no-deps", "migrate"],
        check=True,
    )
    with output.open("x", encoding="utf-8") as destination:
        yaml.safe_dump(runtime, destination, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    complete(args.source, args.output)


if __name__ == "__main__":
    main()
