import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import backend_test_split
from backend_test_shard import GROUPS, PARTS, REMAINDER
from backend_test_split import DURATIONS, assign_parts, parse_part, update, verify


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
    def test_times_come_from_each_runs_reports_per_file_and_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend, scripts = root / "backend", root / "scripts"
            for path in (
                backend / "backend/api/x_test.py",
                backend / "backend/api/y_test.py",
                scripts / "test_helper.py",
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("")
            first, second = root / "first", root / "second"
            cases = {
                (first, "3.11", "api-1"): [("backend.api.x_test.TestX", 1.0)] * 2,
                (first, "3.12", "api-2"): [("backend.api.x_test", 4.0)],
                (first, "3.12", "remainder-1"): [("test_helper.Tests", 0.5)],
                (second, "3.12", "api"): [
                    ("backend.api.x_test", 50.0),
                    ("backend.api.y_test", 3.0),
                    ("backend.api.gone_test", 9.0),
                ],
            }
            for (run, version, shard), results in cases.items():
                folder = run / f"backend-test-reports-py{version}-{shard}"
                folder.mkdir(parents=True)
                suite = ElementTree.Element("testsuite")
                for classname, seconds in results:
                    ElementTree.SubElement(
                        suite,
                        "testcase",
                        classname=classname,
                        name="t",
                        time=str(seconds),
                    )
                ElementTree.ElementTree(suite).write(folder / f"junit-{shard}.xml")
            with (
                patch.object(backend_test_split, "BACKEND", backend),
                patch.object(backend_test_split, "SCRIPTS", scripts),
            ):
                durations = update([first, second], PARTS)
            self.assertEqual(
                durations,
                {
                    # x's two Python versions took 2 s and 4 s in the first run.
                    "api": {"backend/api/x_test.py": 3.0, "backend/api/y_test.py": 3.0},
                    REMAINDER: {"../../.github/scripts/test_helper.py": 0.5},
                },
            )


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
