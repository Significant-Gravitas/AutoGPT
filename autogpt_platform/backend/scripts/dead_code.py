"""Fail on unused functions, methods, classes and properties the baseline does not list.

`poetry run dead-code` checks; `poetry run dead-code --update` rewrites
dead-code-baseline.txt from what vulture finds now.
"""

import argparse
import os
import sys
import tomllib
from collections import Counter
from pathlib import Path

from pydantic import BaseModel
from vulture import Vulture
from vulture.config import make_config

BACKEND_DIR = Path(__file__).resolve().parent.parent
PLATFORM_DIR = BACKEND_DIR.parent
BASELINE = BACKEND_DIR / "dead-code-baseline.txt"
# Unused imports are ruff's (F401); variables and attributes are mostly pydantic
# fields and enum members, which vulture cannot tell from dead ones.
CHECKED_TYPES = {"function", "method", "class", "property"}


class Finding(BaseModel):
    path: str
    typ: str
    name: str
    line: int

    @property
    def key(self) -> str:
        return f"{self.path}: {self.typ} {self.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help=f"rewrite {BASELINE.name} with what vulture finds now",
    )
    args = parser.parse_args()

    findings = find_unused_code()
    if args.update:
        write_baseline(findings)
        print(f"Wrote {len(findings)} entries to {BASELINE.relative_to(PLATFORM_DIR)}")
        return

    new, moved, stale = compare(findings, read_baseline())
    report(new, moved, stale)
    sys.exit(1 if new else 0)


def find_unused_code() -> list[Finding]:
    config = make_config(["--config", str(BACKEND_DIR / "pyproject.toml")])
    vulture = Vulture(
        ignore_names=config["ignore_names"],
        ignore_decorators=config["ignore_decorators"],
    )
    vulture.scavenge(
        [BACKEND_DIR / path for path in config["paths"]], exclude=config["exclude"]
    )
    if vulture.exit_code:
        sys.exit(f"vulture could not read every file (exit code {vulture.exit_code})")
    # Console scripts are called by name from pyproject.toml, which vulture never reads.
    vulture.used_names.update(_entry_point_names())

    return [
        Finding(
            path=Path(item.filename).resolve().relative_to(PLATFORM_DIR).as_posix(),
            typ=item.typ,
            name=item.name,
            line=item.first_lineno,
        )
        for item in vulture.get_unused_code(min_confidence=config["min_confidence"])
        if item.typ in CHECKED_TYPES
    ]


def compare(
    findings: list[Finding], baseline: list[str]
) -> tuple[list[Finding], list[Finding], list[str]]:
    """Split unlisted findings into new and moved ones, and list the gone entries."""
    unlisted = Counter(f.key for f in findings) - Counter(baseline)
    stale = Counter(baseline) - Counter(f.key for f in findings)
    # A move takes its file along: only an entry whose file is gone can match a
    # finding with the same kind and name in a file of the same name.
    moved_from = Counter(
        _move_key(*key.split(": ", 1))
        for key in stale.elements()
        if not (PLATFORM_DIR / key.split(": ", 1)[0]).exists()
    )

    new: list[Finding] = []
    moved: list[Finding] = []
    for finding in sorted(findings, key=lambda f: (f.path, -f.line)):
        if not unlisted[finding.key]:
            continue
        unlisted[finding.key] -= 1
        move_key = _move_key(finding.path, f"{finding.typ} {finding.name}")
        if moved_from[move_key]:
            moved_from[move_key] -= 1
            moved.append(finding)
        else:
            new.append(finding)
    return (
        sorted(new, key=lambda f: (f.path, f.line)),
        sorted(moved, key=lambda f: (f.path, f.line)),
        sorted(stale.elements()),
    )


def report(new: list[Finding], moved: list[Finding], stale: list[str]) -> None:
    in_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    baseline = BASELINE.relative_to(PLATFORM_DIR)
    for finding in new:
        message = f"unused {finding.typ} '{finding.name}'"
        print(f"{finding.path}:{finding.line}: {message}")
        if in_ci:
            print(
                f"::error file=autogpt_platform/{finding.path},"
                f"line={finding.line},title=Unused code::{message}"
            )
    if new:
        print(
            f"\n{len(new)} definition(s) nothing uses. Delete each one, or use it.\n"
            "- Called by name at run time (a framework hook, a registry): add its"
            " name or decorator to [tool.vulture] in backend/pyproject.toml, with"
            " what calls it.\n"
            "- Its caller lands in a later PR of your stack: run"
            f" `poetry run dead-code --update` and commit {baseline}."
        )
    if moved:
        print(
            f"\n{len(moved)} listed definition(s) moved to another file;"
            f" `poetry run dead-code --update` refreshes {baseline}:"
        )
        for finding in moved:
            print(f"  {finding.key}")
    if stale:
        print(
            f"\n{len(stale)} {baseline} entries are gone;"
            " `poetry run dead-code --update` drops them."
        )
    if not new:
        print("No new unused code.")


def read_baseline() -> list[str]:
    lines = BASELINE.read_text().splitlines() if BASELINE.exists() else []
    return [line for line in lines if line and not line.startswith("#")]


def write_baseline(findings: list[Finding]) -> None:
    header = (
        "# Unused code that predates the check; `poetry run dead-code` fails only"
        " on what this list lacks.\n"
        "# Delete entries by deleting the code; `poetry run dead-code --update`"
        " rewrites the list.\n"
    )
    BASELINE.write_text(
        header + "".join(f"{key}\n" for key in sorted(f.key for f in findings))
    )


def _move_key(path: str, symbol: str) -> str:
    return f"{Path(path).name}: {symbol}"


def _entry_point_names() -> set[str]:
    pyproject = tomllib.loads((BACKEND_DIR / "pyproject.toml").read_text())
    scripts = pyproject["tool"]["poetry"]["scripts"].values()
    return {target.split(":")[-1].split(".")[-1] for target in scripts}
