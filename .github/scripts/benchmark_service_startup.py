import gc
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

MODULES = (
    "backend.cli.publish_skills_catalog",
    "backend.rest",
    "backend.db",
)


def import_service(module: str, variant: str, result: Path) -> None:
    started = time.perf_counter()
    frozen_before = gc.get_freeze_count()
    if variant == "freeze":
        importlib.import_module("prisma")
        gc.collect()
        gc.freeze()
    try:
        importlib.import_module(module)
    finally:
        if variant == "freeze":
            gc.unfreeze()
    seconds = time.perf_counter() - started
    if not gc.isenabled() or gc.get_freeze_count() != frozen_before:
        raise RuntimeError("Service import changed the GC lifecycle")
    result.write_text(
        json.dumps(
            {
                "module": module,
                "variant": variant,
                "import_seconds": seconds,
                "modules": sorted(sys.modules),
                "prisma_types": sorted(vars(sys.modules["prisma.types"])),
                "prisma_models": sorted(vars(sys.modules["prisma.models"])),
            }
        )
    )


def main() -> None:
    if os.environ.get("GITHUB_ACTIONS") != "true" or sys.platform != "linux":
        raise RuntimeError("Run this comparison only on GitHub-hosted Linux")
    if len(sys.argv) > 1:
        module, variant, result = sys.argv[1:]
        if module not in MODULES or variant not in {"baseline", "freeze"}:
            raise ValueError((module, variant))
        import_service(module, variant, Path(result))
        return

    from dotenv import dotenv_values

    environment = dict(os.environ)
    environment.update(
        (name, value)
        for name, value in dotenv_values(".env.default").items()
        if value is not None and name not in environment
    )
    if Path(".env").exists():
        raise RuntimeError("This comparison must use environment-only configuration")
    output = Path(os.environ["RUNNER_TEMP"]) / "service-startup"
    output.mkdir(exist_ok=True)
    summary = {
        "source_sha": os.environ["GITHUB_SHA"],
        "python": platform.python_version(),
        "configuration": "environment-only",
        "results": [],
    }
    for module in MODULES:
        reference = None
        for repetition, variant in enumerate(
            ("baseline", "freeze", "freeze", "baseline")
        ):
            label = f"{module}-{repetition}-{variant}"
            result = output / f"{label}.json"
            started = time.perf_counter()
            with (output / f"{label}.log").open("w") as log:
                subprocess.run(
                    [sys.executable, __file__, module, variant, str(result)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    check=True,
                    timeout=180,
                )
            seconds = time.perf_counter() - started
            data = json.loads(result.read_text())
            inventory = {
                name: data[name]
                for name in ("modules", "prisma_types", "prisma_models")
            }
            if reference is None:
                reference = inventory
            elif inventory != reference:
                raise RuntimeError(f"Imported module/type inventory changed: {label}")
            row = {
                "module": module,
                "variant": variant,
                "repetition": repetition,
                "process_seconds": seconds,
                "import_seconds": data["import_seconds"],
            }
            summary["results"].append(row)
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
