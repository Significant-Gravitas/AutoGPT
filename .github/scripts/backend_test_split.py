#!/usr/bin/env python3
"""Splits a backend test group into parts by measured time.

``backend_test_shard.py`` runs each part of a group as its own CI job, with this
module as a pytest plugin. Every part collects the whole group, exactly as an
unsplit run would, and keeps only the tests of the files assigned to it. All
parts collect the same files and assign them the same way, so each test runs in
exactly one part; each part writes what it kept to a report, and ``verify``
checks the reports of a whole run against each other.

A file's part follows from ``backend-test-durations.json``, the time its tests
took in CI. The collected files it lists are dealt out longest first, each to
the part with the least time so far; the files it doesn't list, new ones, follow
in path order at the median listed time. A new file therefore never moves a
listed one. Refresh the durations with ``update`` from a green run's reports,
on a checkout of the commit they came from, and check how many minutes it
prints for each part: a group whose parts near 5 needs more PARTS
(``backend_test_shard.py``) and the matching workflow matrix entries. A group
the reports hold none of keeps the times it had.

Each part's job also keeps its coverage data, and CI combines a Python
version's into the one report it sends Codecov; ``coverage`` checks first that
the data of every shard is there.

    gh run download RUN --pattern 'backend-test-reports-*' --dir DIR
    python .github/scripts/backend_test_split.py update DIR [DIR ...]
    python .github/scripts/backend_test_split.py verify --reports-dir DIR
    python .github/scripts/backend_test_split.py coverage --data-dir DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

if TYPE_CHECKING:
    import pytest

SCRIPTS = Path(__file__).resolve().parent
DURATIONS = SCRIPTS / "backend-test-durations.json"
BACKEND = SCRIPTS.parents[1] / "autogpt_platform" / "backend"
# How the backend's test runs name a file under .github/scripts: relative to the
# backend folder, where they run.
SCRIPTS_FROM_BACKEND = "../../.github/scripts"
REPORT_FOLDER = re.compile(r"backend-test-reports-py(\d+\.\d+)-(.+)")
REPORT_FIELDS = {"group", "part", "parts", "collected", "kept", "assignment", "files"}
# A shard's group, and its part if it has one. update also reads the reports of
# runs from before the groups were split, whose shards were named for their
# group alone ("api"); backend_test_shard.shard_group takes only the names of
# the current matrix.
SHARD = re.compile(r"(.+?)(?:-([1-9][0-9]*))?")
# The file a shard's job keeps its coverage data in (the workflow's COVERAGE_FILE).
COVERAGE_DATA = "coverage-data-{shard}"


def assign_parts(
    files: Iterable[str], durations: Mapping[str, float], parts: int
) -> dict[str, int]:
    """Each of *files*' part, 1 to *parts*, by the seconds *durations* gives."""
    present = set(files)
    loads = [0.0] * parts
    owner: dict[str, int] = {}

    def deal(path: str, seconds: float) -> None:
        lightest = min(range(parts), key=lambda part: (loads[part], part))
        owner[path] = lightest + 1
        loads[lightest] += seconds

    for path in sorted(present & durations.keys(), key=lambda p: (-durations[p], p)):
        deal(path, durations[path])
    new_file_seconds = statistics.median(durations.values()) if durations else 1.0
    for path in sorted(present - durations.keys()):
        deal(path, new_file_seconds)
    return owner


def parse_part(spec: str) -> tuple[str, int, int]:
    """``"api:2/6"`` -> ``("api", 2, 6)``."""
    match = re.fullmatch(r"(.+):([1-9][0-9]*)/([1-9][0-9]*)", spec)
    if not match or int(match.group(2)) > int(match.group(3)):
        raise ValueError(f"--test-part must be GROUP:PART/PARTS, got {spec!r}")
    return match.group(1), int(match.group(2)), int(match.group(3))


def pytest_addoption(parser: pytest.Parser) -> None:
    options = parser.getgroup("backend test split")
    options.addoption(
        "--test-part",
        metavar="GROUP:PART/PARTS",
        help="Keep only the tests of this part of the group.",
    )
    options.addoption(
        "--test-durations",
        metavar="PATH",
        default=str(DURATIONS),
        help="The measured seconds of each file, by group.",
    )
    options.addoption(
        "--test-part-report",
        metavar="PATH",
        help="Where to write what this part kept, for verify.",
    )
    options.addoption(
        "--test-part-server",
        action="store_true",
        help="Start the backend's server for every test that can see it.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    spec = config.getoption("test_part")
    if spec is None:
        return
    group, part, parts = parse_part(spec)
    durations = json.loads(
        Path(config.getoption("test_durations")).read_text(encoding="utf-8")
    ).get(group, {})
    relative: dict[str, str] = {}
    files = [
        relative.setdefault(
            str(item.path),
            Path(os.path.relpath(item.path, config.rootpath)).as_posix(),
        )
        for item in items
    ]
    owner = assign_parts(files, durations, parts)
    kept = [
        item for item, file in zip(items, files, strict=True) if owner[file] == part
    ]
    dropped = [
        item for item, file in zip(items, files, strict=True) if owner[file] != part
    ]
    if report := config.getoption("test_part_report"):
        Path(report).write_text(
            json.dumps(
                {
                    "group": group,
                    "part": part,
                    "parts": parts,
                    "collected": len(items),
                    "kept": len(kept),
                    "assignment": _digest(owner),
                    "files": sorted({f for f in files if owner[f] == part}),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept
    if config.getoption("test_part_server"):
        request_the_server([item for item in kept if _sees_a_server(item)])


def request_the_server(items: list[pytest.Item]) -> None:
    """Have each of *items* request the ``server`` fixture before its own.

    Run in one job, the groups this is for started the server before most of
    their tests ran, and some rely on that without asking for it: a call they
    leave unstubbed goes to the database or a service, which then isn't
    there. A part may hold none of the tests that started it. Each of *items*
    sees a ``server`` (``_sees_a_server``): the backend's own, started once
    for the session, or a folder's stand-in that starts nothing
    (backend/util's, copilot/tools', ...).

    pytest sets a test's fixtures up in the order of its ``fixturenames``, a
    list it reads again at setup. A pytest that stops handing out that list
    fails the run here, rather than leave the server out without a word.
    """
    for item in items:
        # A function's parametrized tests share this list.
        names = getattr(item, "fixturenames", None)
        if isinstance(names, list) and "server" not in names:
            names.insert(0, "server")
        if "server" not in getattr(item, "fixturenames", ()):
            raise RuntimeError(
                f"--test-part-server can't add the server to {item.nodeid}'s "
                f"fixtures: pytest gave them as {type(names).__name__}, not the "
                "list it sets the test up from. request_the_server needs "
                "updating for this pytest."
            )


def _sees_a_server(item: pytest.Item) -> bool:
    """Whether a ``server`` fixture is defined where *item* can use it.

    This is the lookup pytest makes for a name added to a test's fixtures
    when it sets the test up, and it fails a test it finds none for. A test
    no conftest above it gives a ``server``, such as remainder's under
    .github/scripts, sees none and is left as it is.
    """
    return bool(item.session._fixturemanager.getfixturedefs("server", item))


def _digest(owner: Mapping[str, int]) -> str:
    lines = "".join(f"{path}\t{owner[path]}\n" for path in sorted(owner))
    return hashlib.sha256(lines.encode()).hexdigest()


def verify(reports_dir: Path) -> list[str]:
    """What is wrong with the parts' reports in *reports_dir*, a download of
    every ``backend-test-reports-py<version>-<shard>`` artifact of one run:
    each report must be its folder's shard's, and for each Python version and
    group, its parts must have collected the same tests, assigned them the
    same way, kept each file in one part only, and kept every test between
    them."""
    reports: dict[tuple[str, str], list[dict]] = defaultdict(list)
    problems = []
    for folder in sorted(reports_dir.glob("backend-test-reports-py*")):
        if not (match := REPORT_FOLDER.fullmatch(folder.name)):
            continue
        version, shard = match.groups()
        try:
            report = json.loads(
                (folder / f"split-{shard}.json").read_text(encoding="utf-8")
            )
            if missing := REPORT_FIELDS - report.keys():
                raise ValueError(f"no {', '.join(sorted(missing))}")
            if (ran := f"{report['group']}-{report['part']}") != shard:
                raise ValueError(f"a report of {ran}")
            reports[version, report["group"]].append(report)
        except (OSError, ValueError, AttributeError) as exc:
            problems.append(f"Python {version}, shard {shard}: {exc!r}")
    for (version, group), parts in sorted(reports.items()):
        if problem := _check_group(parts):
            problems.append(f"Python {version}, group {group}: {problem}")
    if not reports and not problems:
        problems.append(f"no split reports in {reports_dir}")
    return problems


def _check_group(parts: list[dict]) -> str | None:
    counts = {report["parts"] for report in parts}
    numbers = sorted(report["part"] for report in parts)
    if len(counts) != 1 or numbers != list(range(1, max(counts) + 1)):
        return f"parts {numbers} of {sorted(counts)}"
    collected = {report["collected"] for report in parts}
    if len(collected) != 1:
        return f"its parts collected {sorted(collected)} tests"
    if len({report["assignment"] for report in parts}) != 1:
        return "its parts assigned the files differently"
    total = collected.pop()
    if (kept := sum(report["kept"] for report in parts)) != total:
        return f"its parts kept {kept} of {total} tests"
    files = Counter(file for report in parts for file in report["files"])
    if twice := sorted(file for file, count in files.items() if count > 1):
        return f"{', '.join(twice)} ran in more than one part"
    return None


def update(dirs: list[Path], groups: Iterable[str]) -> dict[str, dict[str, float]]:
    """Each group's files' seconds, from the junit reports in *dirs*: each a
    download of one run's ``backend-test-reports-*`` artifacts. A file's time
    is the mean, over the run's Python versions, of its tests' times; a file
    the first directory has is taken from there, and so on."""
    known = set(groups)
    durations: dict[str, dict[str, float]] = defaultdict(dict)
    missing: Counter[str] = Counter()
    for directory in dirs:
        samples: dict[tuple[str, str], list[float]] = defaultdict(list)
        for folder in sorted(directory.glob("backend-test-reports-py*")):
            if not (match := REPORT_FOLDER.fullmatch(folder.name)):
                continue
            shard = match.group(2)
            group = SHARD.fullmatch(shard).group(1)
            if group not in known:
                raise ValueError(f"{folder.name}: no group {group!r}")
            seconds: dict[str, float] = defaultdict(float)
            root = ElementTree.parse(folder / f"junit-{shard}.xml").getroot()
            for case in root.iter("testcase"):
                classname = case.get("classname", "")
                if (file := source_file(classname)) is None:
                    missing[classname] += 1
                    continue
                seconds[file] += float(case.get("time") or 0)
            for file, total in seconds.items():
                samples[group, file].append(total)
        for (group, file), times in samples.items():
            if not any(file in files for files in durations.values()):
                durations[group][file] = round(statistics.mean(times), 1)
    if missing:
        print(
            f"Left out {sum(missing.values())} test results whose file this "
            f"checkout lacks, e.g. {', '.join(sorted(missing)[:5])}",
            file=sys.stderr,
        )
    return {
        group: dict(sorted(durations[group].items())) for group in sorted(durations)
    }


def missing_coverage(data_dir: Path, shards: Iterable[str]) -> list[str]:
    """The *shards* with no coverage data in *data_dir*, a download of one
    Python version's ``backend-coverage-*`` artifacts: a report combined
    without theirs would still stand for the whole version."""
    return [
        shard
        for shard in shards
        if not (data_dir / COVERAGE_DATA.format(shard=shard)).is_file()
    ]


def source_file(classname: str) -> str | None:
    """The file, relative to the backend folder, a junit classname comes from:
    ``backend.api.x_test.TestX`` is ``backend/api/x_test.py``."""
    names = classname.split(".")
    for end in range(len(names), 0, -1):
        path = "/".join(names[:end]) + ".py"
        if (BACKEND / path).is_file():
            return path
        if (SCRIPTS / path).is_file():
            return f"{SCRIPTS_FROM_BACKEND}/{path}"
    return None


def main(argv: list[str] | None = None) -> int:
    from backend_test_shard import PARTS, SHARDS

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="Check one run's split reports.")
    check.add_argument("--reports-dir", type=Path, required=True)
    refresh = commands.add_parser("update", help="Rewrite the durations file.")
    refresh.add_argument("dirs", type=Path, nargs="+")
    refresh.add_argument("--output", type=Path, default=DURATIONS)
    covered = commands.add_parser(
        "coverage", help="Check one Python version's coverage data is complete."
    )
    covered.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "verify":
        if problems := verify(args.reports_dir):
            print(
                "Tests not split exactly once:\n" + "\n".join(problems),
                file=sys.stderr,
            )
            return 1
        print("Each group's parts ran every one of its tests exactly once.")
        return 0
    if args.command == "coverage":
        if missing := missing_coverage(args.data_dir, SHARDS):
            print(
                f"No coverage data from {len(missing)} of {len(SHARDS)} shards, "
                f"so no report from the rest: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 1
        print(f"Coverage data from all {len(SHARDS)} shards.")
        return 0
    durations = update(args.dirs, PARTS)
    if not durations:
        print(
            f"No test results in {', '.join(map(str, args.dirs))}; "
            f"{args.output} is unchanged.",
            file=sys.stderr,
        )
        return 1
    if args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        # A group no longer in PARTS goes.
        if kept := sorted((set(previous) & set(PARTS)) - set(durations)):
            print(
                f"Kept the times of {', '.join(kept)}: the reports hold none "
                "of their tests.",
                file=sys.stderr,
            )
        durations = dict(
            sorted({**{g: previous[g] for g in kept}, **durations}.items())
        )
    args.output.write_text(json.dumps(durations, indent=2) + "\n", encoding="utf-8")
    for group, files in durations.items():
        owner = assign_parts(files, files, PARTS[group])
        loads = [
            sum(seconds for file, seconds in files.items() if owner[file] == part)
            for part in range(1, PARTS[group] + 1)
        ]
        print(
            f"{group}: {sum(files.values()) / 60:.1f} min in {len(files)} files;"
            f" parts of {', '.join(f'{load / 60:.1f}' for load in loads)} min"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
