import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

UV_IMAGE = "ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0"
INSTALL = "RUN poetry install --no-ansi --no-root --compile"
INVENTORY = r"""
import hashlib, importlib.metadata, json, pathlib, re
packages = {}
for dist in importlib.metadata.distributions():
    name = re.sub(r'[-_.]+', '-', dist.metadata['Name']).lower()
    sources = {}
    bytecode = 0
    for file in dist.files or []:
        path = pathlib.Path(dist.locate_file(file))
        if str(file).startswith('../') or not path.is_file():
            continue
        if file.suffix == '.py' and not str(file).startswith('__editable__'):
            sources[str(file)] = hashlib.sha256(path.read_bytes()).hexdigest()
            bytecode += int(any((path.parent / '__pycache__').glob(path.stem + '.*.pyc')))
    packages[name] = {
        'version': dist.version,
        'requires': sorted(dist.requires or []),
        'entry_points': sorted((e.group, e.name, e.value) for e in dist.entry_points),
        'sources': sources,
        'compiled_sources': bytecode,
    }
print(json.dumps(packages, sort_keys=True))
"""


def prepare(root: Path, output: Path) -> None:
    source = (root / "autogpt_platform/backend/Dockerfile").read_text()
    if source.count(INSTALL) != 1:
        raise RuntimeError("Expected the production dependency install exactly once")
    prefix = source.split(INSTALL)[0]
    output.mkdir(parents=True, exist_ok=True)
    dockerfile = (
        f"FROM {UV_IMAGE} AS uvbin\n"
        + prefix
        + "COPY autogpt_platform/backend/README.md ./\n"
        + "COPY --from=uvbin /uv /usr/local/bin/uv\n"
        + "COPY --from=bench_input benchmark_backend_image_install.py /benchmark.py\n"
        + 'ENTRYPOINT ["python3", "/benchmark.py", "compare"]\n'
    )
    (output / "Dockerfile").write_text(dockerfile)
    shutil.copyfile(__file__, output / Path(__file__).name)
    (output / "source.json").write_text(
        json.dumps(
            {
                "dockerfile_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "source_sha": os.environ["GITHUB_SHA"],
                "uv_image": UV_IMAGE,
            },
            indent=2,
        )
    )


def run(command: list[str], environment: dict[str, str], log: Path) -> float:
    started = time.perf_counter()
    with log.open("a") as stream:
        subprocess.run(
            command,
            check=True,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
    return time.perf_counter() - started


def compare() -> None:
    if sys.platform != "linux" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Run only inside the disposable hosted benchmark container")
    root = Path("/app/autogpt_platform/backend")
    if Path.cwd() != root or (root / ".venv").exists():
        raise RuntimeError("Expected the production working directory without a venv")
    output = Path("/results")
    original_lock = (root / "poetry.lock").read_bytes()
    original_project = (root / "pyproject.toml").read_bytes()
    reference = None
    summary = []
    for iteration, variant in enumerate(("poetry", "uv", "uv", "poetry")):
        environment = dict(os.environ)
        environment["POETRY_CACHE_DIR"] = f"/tmp/poetry-{iteration}"
        environment["UV_CACHE_DIR"] = f"/tmp/uv-{iteration}"
        environment["UV_PYTHON_DOWNLOADS"] = "never"
        label = f"{iteration}-{variant}"
        log = output / f"{label}.log"
        seconds = run(["poetry", "env", "use", "python3"], environment, log)
        if variant == "poetry":
            commands = [["poetry", "install", "--no-ansi", "--no-root", "--compile"]]
        else:
            requirements = f"/tmp/requirements-{iteration}.txt"
            commands = [
                ["poetry", "check", "--lock"],
                [
                    "uv",
                    "tool",
                    "run",
                    "--isolated",
                    "--python",
                    "/usr/bin/python3",
                    "--from",
                    "poetry==2.5.1",
                    "--with",
                    "poetry-plugin-export==1.10.1",
                    "poetry",
                    "export",
                    "--with",
                    "dev",
                    "-f",
                    "requirements.txt",
                    "-o",
                    requirements,
                ],
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    ".venv/bin/python",
                    "--no-deps",
                    "--compile-bytecode",
                    "-r",
                    requirements,
                ],
            ]
        for command in commands:
            seconds += run(command, environment, log)
        run(["uv", "pip", "check", "--python", ".venv/bin/python"], environment, log)
        inventory = json.loads(
            subprocess.check_output([".venv/bin/python", "-c", INVENTORY], text=True)
        )
        (output / f"{label}-inventory.json").write_text(json.dumps(inventory, indent=2))
        canonical = {
            name: {
                key: value
                for key, value in package.items()
                if key != "compiled_sources"
            }
            for name, package in inventory.items()
        }
        if reference is None:
            reference = canonical
        elif canonical != reference:
            differences = [
                name
                for name in reference.keys() | canonical.keys()
                if reference.get(name) != canonical.get(name)
            ]
            raise RuntimeError(
                f"Installed packages or Python sources changed: {differences}"
            )
        if (root / "poetry.lock").read_bytes() != original_lock or (
            root / "pyproject.toml"
        ).read_bytes() != original_project:
            raise RuntimeError("Installation changed dependency inputs")
        row = {
            "variant": variant,
            "iteration": iteration,
            "seconds": seconds,
            "packages": len(inventory),
            "python_sources": sum(len(p["sources"]) for p in inventory.values()),
            "compiled_sources": sum(p["compiled_sources"] for p in inventory.values()),
        }
        summary.append(row)
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(row), flush=True)
        shutil.rmtree(root / ".venv")
        shutil.rmtree(environment["POETRY_CACHE_DIR"], ignore_errors=True)
        shutil.rmtree(environment["UV_CACHE_DIR"], ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "compare"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.output is None:
            parser.error("--output is required when preparing")
        prepare(args.root, args.output)
    else:
        compare()


if __name__ == "__main__":
    main()
