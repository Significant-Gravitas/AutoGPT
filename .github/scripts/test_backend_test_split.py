import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import backend_test_split
from backend_test_shard import GROUPS, PARTS, REMAINDER, SHARDS
from backend_test_split import (
    COVERAGE_DATA,
    DURATIONS,
    assign_parts,
    main,
    missing_coverage,
    parse_part,
    request_the_server,
    update,
    verify,
)


class AssignPartsTests(unittest.TestCase):
    def test_the_longest_files_go_first_each_to_the_least_loaded_part(self):
        durations = {"a": 9.0, "b": 5.0, "c": 4.0, "d": 3.0, "e": 2.0}
        owner = assign_parts(durations, durations, 2)
        self.assertEqual(owner, {"a": 1, "b": 2, "c": 2, "d": 1, "e": 2})
        loads = [sum(durations[f] for f in owner if owner[f] == p) for p in (1, 2)]
        self.assertEqual(loads, [12.0, 11.0])

    def test_a_new_file_never_moves_a_listed_one(self):
        durations = {f"listed_{i}": float(i) for i in range(1, 30)}
        before = assign_parts(durations, durations, 4)
        after = assign_parts([*durations, "new_a", "new_b", "new_c"], durations, 4)
        self.assertEqual({f: after[f] for f in durations}, before)
        self.assertEqual(set(after), {*durations, "new_a", "new_b", "new_c"})

    def test_new_files_count_at_the_median_listed_time(self):
        durations = {"heavy": 100.0, "light_a": 1.0, "light_b": 1.0}
        owner = assign_parts(["heavy", *(f"new_{i}" for i in range(4))], durations, 2)
        # Each new file counts 1 s: all four fit beside the heavy file's 100 s.
        self.assertEqual(owner["heavy"], 1)
        self.assertEqual({owner[f"new_{i}"] for i in range(4)}, {2})

    def test_listed_files_this_run_lacks_take_no_part_s_time(self):
        durations = {"gone": 100.0, "a": 2.0, "b": 2.0}
        self.assertEqual(assign_parts(["a", "b"], durations, 2), {"a": 1, "b": 2})

    def test_the_assignment_depends_only_on_the_files_and_their_times(self):
        durations = {f"file_{i}": float(i % 7) for i in range(50)}
        files = [*durations, "extra"]
        self.assertEqual(
            assign_parts(files, durations, 5),
            assign_parts(list(reversed(files)), dict(reversed(durations.items())), 5),
        )

    def test_parse_part(self):
        self.assertEqual(parse_part("copilot-sdk:2/3"), ("copilot-sdk", 2, 3))
        for spec in ("api", "api:0/3", "api:4/3", "api:1", ":1/2"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_part(spec)


# Like the backend's own server fixture (backend/conftest.py).
ASYNC_SERVER = """import os

import pytest_asyncio


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    with open(os.environ["SERVER_STARTS"], "a") as starts:
        starts.write("started\\n")
    yield
"""


def _pytest_asyncio_major() -> int:
    try:
        return int(metadata.version("pytest-asyncio").split(".")[0])
    except metadata.PackageNotFoundError:
        return 0


# A folder whose conftest defines a server, as backend/conftest.py does, and a
# fixture of the folder's own; and one whose tests see no server, as those
# under .github/scripts don't.
TWO_FOLDERS = {
    "with_server/conftest.py": """import os

import pytest


def record(event):
    with open(os.environ["EVENTS"], "a") as events:
        events.write(event + "\\n")


@pytest.fixture(scope="session")
def server():
    record("server")


@pytest.fixture
def own():
    record("own")
""",
    "with_server/a_test.py": "def test_with_its_own_fixture(own):\n    pass\n",
    "without_server/b_test.py": """import unittest


def test_function():
    pass


class Tests(unittest.TestCase):
    def test_method(self):
        pass
""",
}


class RequestTheServerTests(unittest.TestCase):
    # CI runs these with the backend's dependencies, where it never skips;
    # validate_junit.py fails any skip there that isn't allowed.
    @unittest.skipIf(
        _pytest_asyncio_major() < 1, "needs the backend's pytest-asyncio (1.x)"
    )
    def test_the_async_session_server_starts_for_tests_that_never_ask(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "conftest.py").write_text(ASYNC_SERVER)
            (root / "x_test.py").write_text(
                "def test_sync():\n    pass\n\n\nasync def test_async():\n    pass\n"
            )
            (root / "durations.json").write_text("{}")
            result = subprocess.run(
                [
                    *(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"),
                    *("-p", "pytest_asyncio.plugin", "-p", "backend_test_split"),
                    *("-o", "asyncio_mode=auto"),
                    *("-o", "asyncio_default_fixture_loop_scope=session"),
                    *("-o", "asyncio_default_test_loop_scope=session"),
                    *("--test-part=group:1/1", "--test-durations=durations.json"),
                    *("--test-part-server", "x_test.py"),
                ],
                cwd=root,
                env={
                    **os.environ,
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTHONPATH": str(backend_test_split.SCRIPTS),
                    "SERVER_STARTS": str(root / "starts"),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("2 passed", result.stdout)
            self.assertEqual((root / "starts").read_text().splitlines(), ["started"])

    def test_each_test_requests_the_server_before_its_own_fixtures_once(self):
        # As pytest gives them: a function's parametrized tests share one list.
        shared = ["graph", "user"]
        cases = [SimpleNamespace(nodeid=f"t[{i}]", fixturenames=shared) for i in (1, 2)]
        asks = SimpleNamespace(nodeid="u", fixturenames=["user", "server"])
        request_the_server([*cases, asks])
        self.assertEqual(shared, ["server", "graph", "user"])
        self.assertEqual(asks.fixturenames, ["user", "server"])

    def test_a_pytest_that_stops_handing_out_the_list_fails_the_run(self):
        class Copies:
            nodeid = "copies"

            @property
            def fixturenames(self):
                return ["graph"]

        for item in (
            SimpleNamespace(nodeid="tuple", fixturenames=("graph",)),
            Copies(),
            SimpleNamespace(nodeid="none"),
        ):
            with (
                self.subTest(item=item.nodeid),
                self.assertRaisesRegex(RuntimeError, f"to {item.nodeid}'s fixtures"),
            ):
                request_the_server([item])

    def run_both_folders_in_one_part(self):
        """pytest's result for TWO_FOLDERS run as one part with the server
        first, and the fixtures with_server's conftest set up, in order."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path, source in TWO_FOLDERS.items():
                (root / path).parent.mkdir(exist_ok=True)
                (root / path).write_text(source)
            (root / "durations.json").write_text("{}")
            result = subprocess.run(
                [
                    *(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"),
                    *("-p", "backend_test_split", "--test-part=group:1/1"),
                    *("--test-durations=durations.json", "--test-part-server"),
                    *("with_server", "without_server"),
                ],
                cwd=root,
                env={
                    **os.environ,
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                    "PYTHONPATH": str(backend_test_split.SCRIPTS),
                    "EVENTS": str(root / "events"),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            events = root / "events"
            return result, events.read_text().splitlines() if events.exists() else []

    def test_a_test_that_sees_no_server_is_left_alone(self):
        # Given the server, it would fail with "fixture 'server' not found".
        result, _ = self.run_both_folders_in_one_part()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("3 passed", result.stdout)

    def test_a_test_that_sees_one_gets_it_before_its_own_fixtures(self):
        result, events = self.run_both_folders_in_one_part()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(events, ["server", "own"])


def _report(group, part, parts, files, collected, kept=None, assignment="same"):
    return {
        "group": group,
        "part": part,
        "parts": parts,
        "collected": collected,
        "kept": len(files) if kept is None else kept,
        "assignment": assignment,
        "files": files,
    }


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.reports = Path(self.temporary.name)

    def write(self, version, shard, report):
        folder = self.reports / f"backend-test-reports-py{version}-{shard}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"split-{shard}.json").write_text(json.dumps(report))

    def write_group(self, version="3.12", **changes):
        reports = {
            1: _report("api", 1, 3, ["a", "b"], 6),
            2: _report("api", 2, 3, ["c"], 6, kept=2),
            3: _report("api", 3, 3, ["d", "e"], 6),
        }
        for part, report in changes.items():
            reports[int(part.removeprefix("part"))] = report
        for part, report in reports.items():
            if report is not None:
                self.write(version, f"api-{part}", report)

    def test_parts_that_share_out_every_test_pass(self):
        self.write_group()
        self.write_group(version="3.13")
        self.assertEqual(verify(self.reports), [])

    def test_a_missing_part_fails(self):
        self.write_group(part2=None)
        self.assertIn("parts [1, 3] of [3]", verify(self.reports)[0])

    def test_a_missing_report_fails(self):
        self.write_group()
        (self.reports / "backend-test-reports-py3.12-api-2/split-api-2.json").unlink()
        self.assertIn("shard api-2", verify(self.reports)[0])

    def test_a_report_in_another_shards_folder_fails(self):
        self.write_group()
        self.write("3.12", "api-2", _report("api", 3, 3, ["d", "e"], 6))
        problems = verify(self.reports)
        self.assertIn("shard api-2", problems[0])
        self.assertIn("a report of api-3", problems[0])

    def test_a_report_missing_a_field_fails(self):
        incomplete = _report("api", 2, 3, ["c"], 6, kept=2)
        del incomplete["assignment"]
        self.write_group(part2=incomplete)
        self.assertIn("no assignment", verify(self.reports)[0])

    def test_a_file_in_two_parts_fails(self):
        self.write_group(part3=_report("api", 3, 3, ["a", "e"], 6))
        self.assertIn("a ran in more than one part", verify(self.reports)[0])

    def test_parts_that_lose_a_test_fail(self):
        self.write_group(part3=_report("api", 3, 3, ["d", "e"], 6, kept=1))
        self.assertIn("kept 5 of 6 tests", verify(self.reports)[0])

    def test_parts_that_collected_different_tests_fail(self):
        self.write_group(part3=_report("api", 3, 3, ["d", "e"], 7))
        self.assertIn("collected [6, 7] tests", verify(self.reports)[0])

    def test_parts_that_assigned_differently_fail(self):
        self.write_group(part3=_report("api", 3, 3, ["d", "e"], 6, assignment="x"))
        self.assertIn("assigned the files differently", verify(self.reports)[0])

    def test_no_reports_fail(self):
        self.assertIn("no split reports", verify(self.reports)[0])


class UpdateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        backend, scripts = self.root / "backend", self.root / "scripts"
        for path in (
            backend / "backend/api/x_test.py",
            backend / "backend/api/y_test.py",
            scripts / "test_helper.py",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        for name, value in (("BACKEND", backend), ("SCRIPTS", scripts)):
            patcher = patch.object(backend_test_split, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, run, version, shard, results):
        folder = self.root / run / f"backend-test-reports-py{version}-{shard}"
        folder.mkdir(parents=True)
        suite = ElementTree.Element("testsuite")
        for classname, seconds in results:
            ElementTree.SubElement(
                suite, "testcase", classname=classname, name="t", time=str(seconds)
            )
        ElementTree.ElementTree(suite).write(folder / f"junit-{shard}.xml")

    def refresh(self, output, *runs):
        """main's ``update``: its status, and what it printed to stderr."""
        errors = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(errors):
            status = main(
                ["update", *(str(self.root / run) for run in runs)]
                + ["--output", str(output)]
            )
        return status, errors.getvalue()

    def test_times_come_from_each_runs_reports_per_file_and_group(self):
        self.write("first", "3.11", "api-1", [("backend.api.x_test.TestX", 1.0)] * 2)
        self.write("first", "3.12", "api-2", [("backend.api.x_test", 4.0)])
        self.write("first", "3.12", "remainder-1", [("test_helper.Tests", 0.5)])
        self.write(
            "second",
            "3.12",
            "api",
            [
                ("backend.api.x_test", 50.0),
                ("backend.api.y_test", 3.0),
                ("backend.api.gone_test", 9.0),
            ],
        )
        self.assertEqual(
            update([self.root / "first", self.root / "second"], PARTS),
            {
                # x's two Python versions took 2 s and 4 s in the first run.
                "api": {"backend/api/x_test.py": 3.0, "backend/api/y_test.py": 3.0},
                REMAINDER: {"../../.github/scripts/test_helper.py": 0.5},
            },
        )

    def test_a_report_of_a_group_parts_lacks_fails(self):
        self.write("run", "3.12", "retired-1", [("backend.api.x_test", 1.0)])
        with self.assertRaisesRegex(ValueError, "no group 'retired'"):
            update([self.root / "run"], PARTS)

    def test_a_refresh_keeps_the_times_of_groups_its_reports_lack(self):
        self.write("run", "3.12", "api-1", [("backend.api.x_test", 2.0)])
        output = self.root / "durations.json"
        output.write_text(
            json.dumps(
                {
                    "api": {"backend/api/old_test.py": 9.0},
                    "data": {"backend/data/a_test.py": 7.0},
                    "retired": {"backend/retired/b_test.py": 1.0},
                }
            )
        )
        status, errors = self.refresh(output, "run")
        self.assertEqual(status, 0)
        self.assertEqual(
            json.loads(output.read_text()),
            {
                "api": {"backend/api/x_test.py": 2.0},
                "data": {"backend/data/a_test.py": 7.0},
            },
        )
        self.assertIn("Kept the times of data", errors)

    def test_a_refresh_from_no_reports_changes_nothing(self):
        (self.root / "empty").mkdir()
        output = self.root / "durations.json"
        output.write_text('{"api": {"backend/api/x_test.py": 3.0}}\n')
        status, errors = self.refresh(output, "empty")
        self.assertEqual(status, 1)
        self.assertEqual(
            output.read_text(), '{"api": {"backend/api/x_test.py": 3.0}}\n'
        )
        self.assertIn("is unchanged", errors)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)

    def write(self, *shards):
        for shard in shards:
            (self.data / COVERAGE_DATA.format(shard=shard)).write_bytes(b"data")

    def check(self):
        """main's ``coverage``: its status, and what it printed to stderr."""
        errors = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(errors):
            status = main(["coverage", "--data-dir", str(self.data)])
        return status, errors.getvalue()

    def test_the_shards_without_their_data_file_are_missing(self):
        self.write("api-1", "api-3")
        self.assertEqual(
            missing_coverage(self.data, ["api-1", "api-2", "api-3"]), ["api-2"]
        )

    def test_the_coverage_job_waits_for_every_shards_data(self):
        self.write(*SHARDS[1:])
        status, errors = self.check()
        self.assertEqual(status, 1)
        self.assertIn(f"1 of {len(SHARDS)} shards", errors)
        self.assertIn(SHARDS[0], errors)
        self.write(SHARDS[0])
        self.assertEqual(self.check(), (0, ""))


class DurationsFileTests(unittest.TestCase):
    def test_every_listed_file_is_in_the_group_it_is_listed_under(self):
        durations = json.loads(DURATIONS.read_text())
        self.assertLessEqual(set(durations), set(PARTS))
        for group, files in durations.items():
            for path in files:
                # The most nested of the group paths holding it wins, as in
                # group_args; a file none holds is the remainder's.
                holders = [
                    (len(own), name)
                    for name, paths in GROUPS.items()
                    for own in paths
                    if path.startswith(f"{own}/")
                ]
                expected = max(holders)[1] if holders else REMAINDER
                with self.subTest(path=path):
                    self.assertEqual(group, expected)
                    self.assertGreaterEqual(files[path], 0)
