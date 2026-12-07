import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

INPUTS = (
    "autogpt_platform/backend/schema.prisma",
    "autogpt_platform/backend/pyproject.toml",
    "autogpt_platform/backend/poetry.lock",
    "autogpt_platform/backend/backend/data/partial_types.py",
    "autogpt_platform/backend/scripts/gen_prisma_types_stub.py",
    ".github/actions/generate-prisma-client/action.yml",
    ".github/scripts/cache_prisma_client.py",
)
MANIFEST = ".ci-generated-client.json"
REQUIRED = (
    "__init__.py",
    "client.py",
    "models.py",
    "types.py",
    "types.pyi",
    "partials.py",
)


def cache_key(root: Path, runtime: str) -> str:
    digest = hashlib.sha256(runtime.encode())
    for relative in INPUTS:
        content = (root / relative).read_bytes()
        digest.update(relative.encode() + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return f"prisma-generated-v1-{digest.hexdigest()}"


def source_hashes(package: Path) -> dict[str, str]:
    if any(
        not (package / name).is_file() or not (package / name).stat().st_size
        for name in REQUIRED
    ):
        raise ValueError("Generated Prisma client or type stub is incomplete")
    return {
        path.relative_to(package)
        .as_posix(): hashlib.sha256(path.read_bytes())
        .hexdigest()
        for path in sorted(package.rglob("*"))
        if path.is_file()
        and path.name != MANIFEST
        and path.suffix in {".py", ".pyi", ".prisma", ".json"}
    }


def record(package: Path, key: str) -> None:
    (package / MANIFEST).write_text(
        json.dumps({"key": key, "sources": source_hashes(package)}, sort_keys=True),
        encoding="utf-8",
    )


def valid(package: Path, key: str) -> bool:
    try:
        manifest = json.loads((package / MANIFEST).read_text(encoding="utf-8"))
        return manifest == {"key": key, "sources": source_hashes(package)}
    except (OSError, ValueError, TypeError):
        return False


def restore(package: Path, cached: Path, key: str) -> bool:
    if not valid(cached, key):
        return False
    shutil.copytree(cached, package, dirs_exist_ok=True)
    return True


def stage(package: Path, cached: Path, key: str) -> None:
    source_hashes(package)
    if cached.exists():
        shutil.rmtree(cached)
    shutil.copytree(package, cached)
    record(cached, key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["locate", "restore", "stage"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--key")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "locate":
        if args.root is None or args.output is None:
            parser.error("locate requires --root and --output")
        spec = importlib.util.find_spec("prisma")
        if spec is None or spec.origin is None:
            raise RuntimeError(
                "Prisma is not installed in the selected Python environment"
            )
        package = Path(spec.origin).parent
        runtime = json.dumps(
            [
                sys.version,
                sys.implementation.cache_tag,
                platform.system(),
                platform.machine(),
                str(args.root.resolve()),
                str(package.resolve()),
            ]
        )
        key = cache_key(args.root, runtime)
        with args.output.open("a", encoding="utf-8") as output:
            output.write(f"directory={package}\nkey={key}\n")
    else:
        if args.package is None or args.key is None or args.cache is None:
            parser.error("restore and stage require --package, --cache and --key")
        if args.command == "stage":
            stage(args.package, args.cache, args.key)
        else:
            if args.output is None:
                parser.error("restore requires --output")
            result = restore(args.package, args.cache, args.key)
            with args.output.open("a", encoding="utf-8") as output:
                output.write(f"valid={str(result).lower()}\n")
            print(f"Generated Prisma cache valid: {result}")


if __name__ == "__main__":
    main()
