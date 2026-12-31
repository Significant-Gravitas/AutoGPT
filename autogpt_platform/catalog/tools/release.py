#!/usr/bin/env python3
"""Check release.json against the catalogue's files and git.

    python tools/release.py check [--base REF]

``--base`` also checks that every package and expert file removed since that
commit is retired. Nothing here accesses an environment or publishes anything.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SCHEMA_VERSION = 3
TOP_LEVEL_KEYS = (
    "schema_version", "release_key", "provenance", "executable_files",
    "retirements", "retired_experts",
)


class ReleaseError(ValueError):
    """The candidate release is incomplete, inconsistent or unsafe."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReleaseError(message)


def _keys(value: object, expected: set[str], label: str) -> dict:
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(value) == expected, f"{label} must have exactly {sorted(expected)}")
    return value


def _name(value: object, label: str) -> str:
    _require(isinstance(value, str) and bool(NAME.fullmatch(value)), f"invalid {label}")
    return value


def _git(root: Path, *args: str) -> list[str]:
    result = subprocess.run(["git", "-C", str(root), *args, "-z"], capture_output=True)
    _require(result.returncode == 0, f"git {args[0]}: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result.stdout.decode("utf-8").split("\0")[:-1]


def executable_files(root: Path) -> list[str]:
    """Use Git modes on Windows, where filesystem executable bits are unavailable."""
    return sorted(
        record.split("\t", 1)[1].removeprefix("skills/")
        for record in _git(root, "ls-files", "--stage", "skills")
        if record.startswith("100755 ")
    )


def removed_since(root: Path, base: str) -> list[str]:
    """Package folders and expert files in the commit *base* that are gone now."""
    listed = _git(root, "ls-tree", "--name-only", base, "skills/", "experts/")
    return [path for path in listed if not (root / path).exists()]


def validate_manifest(manifest: object) -> None:
    """Validate references before any publisher considers database writes."""
    value = _keys(manifest, set(TOP_LEVEL_KEYS), "release")
    _require(type(value["schema_version"]) is int and value["schema_version"] == SCHEMA_VERSION, "unsupported schema_version")
    _name(value["release_key"], "release_key")
    _require(isinstance(value["provenance"], dict) and bool(value["provenance"]), "provenance must be a nonempty object")
    retirements = value["retirements"]
    _require(isinstance(retirements, list), "retirements must be an array of slugs")
    for slug in retirements:
        _name(slug, "retired slug")
    _require(len(retirements) == len(set(retirements)), "duplicate retirement")
    _require(retirements == sorted(retirements), "retirements must be sorted")
    retired_experts = value["retired_experts"]
    _require(isinstance(retired_experts, list), "retired_experts must be an array of expert keys")
    for key in retired_experts:
        _name(key, "retired expert key")
    _require(len(retired_experts) == len(set(retired_experts)), "duplicate retired expert")
    _require(retired_experts == sorted(retired_experts), "retired_experts must be sorted")


def check(root: Path, manifest: dict, base: str | None = None) -> None:
    validate_manifest(manifest)
    executable = executable_files(root)
    _require(
        manifest["executable_files"] == executable,
        f"executable_files must be the files git marks executable, sorted: {json.dumps(executable)}",
    )
    retired = {f"skills/{slug}" for slug in manifest["retirements"]}
    retired |= {f"experts/{key}.yml" for key in manifest["retired_experts"]}
    active = sorted(path for path in retired if (root / path).exists())
    _require(not active, f"retired but still in the catalogue: {', '.join(active)}")
    if base:
        dropped = [path for path in removed_since(root, base) if path not in retired]
        _require(not dropped, f"removed without an entry in retirements or retired_experts: {', '.join(dropped)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check",))
    parser.add_argument("--base", metavar="REF", help="commit to look for unretired removals since")
    args = parser.parse_args()
    try:
        manifest = json.loads((ROOT / "release.json").read_text(encoding="utf-8"))
        check(ROOT, manifest, args.base)
        print(
            f"{manifest['release_key']} (schema {manifest['schema_version']}): "
            f"{len(manifest['executable_files'])} executable files, {len(manifest['retirements'])} retired packages, "
            f"{len(manifest['retired_experts'])} retired experts verified"
        )
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
