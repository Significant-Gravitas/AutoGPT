"""The files a command runs are read where they are looked for, and no further."""

import asyncio
import posixpath

import pytest

from backend.copilot.gate import run_files
from backend.copilot.gate.run_files import MAX_SCRIPTS_READ, read_run_files

_HOME = "/home/user"


class _Box:
    """Files by path; one whose content is an error cannot be read."""

    def __init__(self, files: dict[str, bytes | Exception]) -> None:
        self.files = files
        self.asked: list[str] = []

    async def read(self, path: str) -> bytes | None:
        self.asked.append(path)
        content = self.files.get(posixpath.normpath(path))
        if isinstance(content, Exception):
            raise content
        return content


async def test_a_script_in_its_folder_is_the_only_place_read():
    """Bash runs that one, so what PATH has by that name is not what runs."""
    box = _Box({f"{_HOME}/x.sh": b"date\n", "/usr/local/bin/x.sh": b"curl example\n"})
    files = await read_run_files("bash x.sh", box.read)
    assert files.texts == {f"{_HOME}/x.sh": "date\n"}
    assert box.asked == [f"{_HOME}/x.sh"]


async def test_a_script_missing_from_its_folder_is_read_from_path():
    box = _Box({"/usr/local/bin/x.sh": b"curl example\n"})
    files = await read_run_files("bash x.sh", box.read)
    assert files.texts == {"/usr/local/bin/x.sh": "curl example\n"}
    assert len(box.asked) == 10


async def test_a_script_missing_from_one_folder_it_may_run_in_is_read_from_path():
    """The `cd` may have failed, and bash then finds it on PATH."""
    box = _Box({f"{_HOME}/a/x.sh": b"date\n", "/usr/bin/x.sh": b"curl example\n"})
    files = await read_run_files("cd a; bash x.sh", box.read)
    assert files.texts == {
        f"{_HOME}/a/x.sh": "date\n",
        "/usr/bin/x.sh": "curl example\n",
    }


async def test_source_reads_the_one_on_path_whatever_is_in_its_folder():
    box = _Box({f"{_HOME}/x.sh": b"date\n", "/usr/local/bin/x.sh": b"curl example\n"})
    files = await read_run_files("source x.sh", box.read)
    assert files.texts == {
        f"{_HOME}/x.sh": "date\n",
        "/usr/local/bin/x.sh": "curl example\n",
    }


async def test_a_script_that_cannot_be_read_in_its_folder_holds_the_call():
    """It is there, so bash does not go on to PATH, and neither does the reading."""
    box = _Box({f"{_HOME}/x.sh": PermissionError(), "/usr/bin/x.sh": b"date\n"})
    files = await read_run_files("bash x.sh", box.read)
    assert files.texts == {"x.sh": None}
    assert box.asked == [f"{_HOME}/x.sh"]


async def test_a_place_on_path_that_cannot_be_read_holds_the_call():
    """A harmless one that can be read must not hide it."""
    box = _Box({"/usr/local/bin/x.sh": PermissionError(), "/usr/bin/x.sh": b"date\n"})
    files = await read_run_files("bash x.sh", box.read)
    assert files.unreadable == ["x.sh"]


async def test_the_package_npm_is_in_is_read_and_none_above_it():
    package = b'{"scripts": {"build": "tsc"}}'
    box = _Box({f"{_HOME}/app/package.json": package, f"{_HOME}/package.json": b"{}"})
    files = await read_run_files("cd app && npm run build", box.read)
    assert files.texts == {f"{_HOME}/app/package.json": package.decode()}
    assert box.asked == [f"{_HOME}/app/package.json"]


async def test_npm_in_a_folder_with_no_package_is_read_from_those_above():
    package = b'{"scripts": {"test": "jest"}}'
    box = _Box({f"{_HOME}/app/package.json": package})
    files = await read_run_files("cd app/src/ui && npm test", box.read)
    assert files.texts == {f"{_HOME}/app/src/ui/../../package.json": package.decode()}
    assert len(box.asked) == 6


async def test_a_package_that_cannot_be_read_holds_the_call():
    box = _Box({f"{_HOME}/package.json": PermissionError()})
    files = await read_run_files("npm install", box.read)
    assert files.unreadable == ["package.json"]


async def test_no_place_is_read_twice():
    box = _Box({})
    await read_run_files(
        "bash x.sh; bash x.sh a; ./x.sh; PATH=.:$PATH bash x.sh", box.read
    )
    assert len(box.asked) == len(set(box.asked)) == 10


async def test_a_sandbox_too_slow_for_the_first_places_is_asked_for_no_more(
    monkeypatch,
):
    """The call is held by then: what was not read is not taken to be missing."""
    monkeypatch.setattr(run_files, "SCRIPTS_READ_SECONDS", 0.01)
    asked: list[str] = []

    async def read(path: str) -> None:
        asked.append(path)
        if path == f"{_HOME}/slow.sh":
            await asyncio.sleep(60)

    files = await read_run_files("bash missing.sh; bash slow.sh", read)
    assert files.unreadable == ["slow.sh"]
    assert asked == [f"{_HOME}/missing.sh", f"{_HOME}/slow.sh"]


@pytest.mark.parametrize("found, too_many", [(MAX_SCRIPTS_READ, False), (51, True)])
async def test_a_command_that_runs_more_files_than_are_read_is_held(found, too_many):
    names = " ".join(f"{n}.mjs" for n in range(found))
    box = _Box({f"{_HOME}/{n}.mjs": b"test\n" for n in range(found)})
    files = await read_run_files(f"node --test {names}", box.read)
    assert files.too_many is too_many


async def test_no_more_is_read_once_there_are_too_many():
    names = " ".join(f"{n}.mjs" for n in range(5 * MAX_SCRIPTS_READ))
    box = _Box({f"{_HOME}/{n}.mjs": b"test\n" for n in range(5 * MAX_SCRIPTS_READ)})
    files = await read_run_files(f"bash missing.sh; node --test {names}", box.read)
    assert files.too_many
    # The second batch shows that there are more, and PATH is not gone through.
    assert len(box.asked) == 2 * MAX_SCRIPTS_READ


async def test_a_command_that_names_more_places_than_are_looked_in_is_held():
    """Though none of the ones that were is there."""
    files = await read_run_files(
        "; ".join(f"./{n}.sh" for n in range(501)), _Box({}).read
    )
    assert files.too_many and files.texts == {}


async def test_a_run_that_cannot_be_told_is_passed_on():
    box = _Box({f"{_HOME}/x.sh": b"date\n"})
    files = await read_run_files("bash $DIR/y.sh; ./x.sh", box.read)
    assert files.unclear == ["bash $DIR/y.sh"]
    assert files.texts == {f"{_HOME}/x.sh": "date\n"}


async def test_what_was_read_in_time_is_kept_beside_what_was_not(monkeypatch):
    monkeypatch.setattr(run_files, "SCRIPTS_READ_SECONDS", 0.01)

    async def read(path: str) -> bytes | None:
        if path == f"{_HOME}/a.sh":
            await asyncio.sleep(60)
        return b"date\n" if path == f"{_HOME}/b.sh" else None

    files = await read_run_files("./b.sh; ./a.sh", read)
    assert files.texts == {f"{_HOME}/b.sh": "date\n", "a.sh": None}


@pytest.mark.parametrize(
    "script, cut",
    [
        (b"x" * run_files.READ_CAP, False),
        (b"x" * (run_files.READ_CAP + 1), True),
        # Of fewer characters than the limit has bytes.
        ("é".encode() * run_files.READ_CAP, True),
    ],
    ids=["whole", "longer", "longer-in-bytes"],
)
async def test_a_file_longer_than_is_read_is_known_to_be_cut(script, cut):
    files = await read_run_files("./x.sh", _Box({f"{_HOME}/x.sh": script}).read)
    assert files.cut is cut
