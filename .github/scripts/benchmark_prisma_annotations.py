import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PROBE = """
import hashlib, importlib, json, time, typing, typing_extensions
wall = time.perf_counter()
cpu = time.process_time()
prisma = importlib.import_module('prisma')
result = {'wall_seconds': time.perf_counter() - wall,
          'cpu_seconds': time.process_time() - cpu}
classes = {name: cls for name, cls in vars(prisma.types).items()
           if typing_extensions.is_typeddict(cls)}
contracts = {name: {'required': sorted(cls.__required_keys__),
                    'optional': sorted(cls.__optional_keys__),
                    'readonly': sorted(cls.__readonly_keys__),
                    'mutable': sorted(cls.__mutable_keys__),
                    'total': cls.__total__}
             for name, cls in classes.items()}
samples = sorted(name for name in classes
                 if name.endswith(('CreateInput', 'WhereInput', 'Include')))[:24]
hints = {name: {key: repr(value) for key, value in typing.get_type_hints(
            classes[name], globalns=vars(prisma.types), include_extras=True).items()}
         for name in samples}
result.update(typed_dict_count=len(classes),
              contracts_sha256=hashlib.sha256(json.dumps(contracts, sort_keys=True).encode()).hexdigest(),
              sampled_hints=hints)
print('RESULT=' + json.dumps(result, sort_keys=True))
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.find_spec("prisma")
    if spec is None or spec.origin is None:
        raise RuntimeError("Prisma is not installed")
    package = Path(spec.origin).parent
    template = package / "generator/templates/types.py.jinja"
    types = package / "types.py"
    original_template = template.read_bytes()
    originals = {p: p.read_bytes() for p in package.glob("*.py")}
    baseline = originals[types]
    report = {
        "python": platform.python_version(),
        "cpu_info": Path("/proc/cpuinfo").read_text(),
        "source_sha": os.environ["GITHUB_SHA"],
        "lock_sha256": hashlib.sha256(Path("poetry.lock").read_bytes()).hexdigest(),
        "runs": [],
    }
    destination = args.output / "results.json"
    try:
        template.write_bytes(b"{% set annotations = true %}\n" + original_template)
        with (args.output / "generation.log").open("w") as output:
            subprocess.run(
                [sys.executable, "-m", "prisma", "generate"],
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
        changed = [
            p.name for p, content in originals.items() if p.read_bytes() != content
        ]
        if changed != ["types.py"]:
            raise RuntimeError(f"Unexpected generated changes: {changed}")
        candidate = types.read_bytes()
        if b"from __future__ import annotations" not in candidate:
            raise RuntimeError("Generator did not enable postponed annotations")
        for repeat, order in enumerate(
            (
                ("baseline", "candidate"),
                ("baseline", "candidate"),
                ("candidate", "baseline"),
            )
        ):
            for variant in order:
                types.write_bytes(baseline if variant == "baseline" else candidate)
                result = measure(args.output, variant, repeat)
                report["runs"].append(result)
                destination.write_text(json.dumps(report, indent=2))
                print(
                    json.dumps(
                        {k: v for k, v in result.items() if k != "sampled_hints"}
                    )
                )
        contracts = {
            (
                r["typed_dict_count"],
                r["contracts_sha256"],
                json.dumps(r["sampled_hints"]),
            )
            for r in report["runs"]
        }
        if len(contracts) != 1:
            raise RuntimeError("Generated type contracts changed between variants")
        report["contracts_match"] = True
        destination.write_text(json.dumps(report, indent=2))
    finally:
        template.write_bytes(original_template)
        for path, original in originals.items():
            path.write_bytes(original)


def measure(output: Path, variant: str, repeat: int) -> dict:
    environment = os.environ | {
        "PYTHONPYCACHEPREFIX": str(output.parent / f"prisma-bytecode-{variant}")
    }
    result = subprocess.run(
        [sys.executable, "-c", PROBE],
        env=environment,
        text=True,
        capture_output=True,
        timeout=240,
    )
    (output / f"{variant}-{repeat}.stdout.txt").write_text(result.stdout)
    (output / f"{variant}-{repeat}.stderr.txt").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"{variant} import failed: {result.returncode}")
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT=")]
    if len(lines) != 1:
        raise RuntimeError(f"{variant} import did not report its result")
    return dict(
        json.loads(lines[0].removeprefix("RESULT=")),
        variant=variant,
        repeat=repeat,
        warmup=repeat == 0,
    )


if __name__ == "__main__":
    main()
