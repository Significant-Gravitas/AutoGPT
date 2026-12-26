"""The files a command runs are read where they are looked for, and no further."""

import asyncio
import json
import posixpath
from unittest.mock import Mock

import pytest

from backend.copilot.gate import run_files
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.file_finder import run_targets
from backend.copilot.gate.run_files import (
    FURTHER_BYTES,
    MAX_SCRIPTS_READ,
    all_that_fit,
    read_run_files,
)

_HOME = "/home/user"


@pytest.fixture(autouse=True)
def _time_to_read_on(monkeypatch):
    """However busy the machine: only the test of that limit is about it."""
    monkeypatch.setattr(run_files, "FURTHER_SECONDS", 600.0)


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


async def test_the_one_on_path_is_only_for_the_run_whose_folder_lacks_it():
    """Though the other looks for a script of the same name."""
    runs = {"/a/x.sh": b"./y.sh\n", "/usr/bin/x.sh": b"./z.sh\n"}
    runs |= {"/a/y.sh": b"date\n", "/b/z.sh": b"date\n"}
    box = _Box(runs | {"/a/z.sh": b"curl example\n", "/b/y.sh": b"curl example\n"})
    files = await read_run_files("(cd /a && bash x.sh); (cd /b && bash x.sh)", box.read)
    assert files.shown == _texts(runs)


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
    assert files.shown == {f"{_HOME}/app/package.json": package.decode()}
    assert box.asked == [f"{_HOME}/app/package.json"]


async def test_npm_in_a_folder_with_no_package_is_in_the_nearest_above():
    """The ones above that are another's: npm runs none of their scripts."""
    package = b'{"scripts": {"test": "jest"}}'
    other = b'{"scripts": {"test": "node other.js"}}'
    box = _Box({f"{_HOME}/app/package.json": package, f"{_HOME}/package.json": other})
    box.files[f"{_HOME}/other.js"] = b"1\n"
    files = await read_run_files("cd app/src/ui && npm test", box.read)
    assert files.shown == {f"{_HOME}/app/src/ui/../../package.json": package.decode()}
    assert len(box.asked) == 6


async def test_npm_in_either_of_two_folders_is_in_the_nearest_package_of_each():
    """The `cd` may have failed."""
    box = _Box({f"{_HOME}/app/package.json": b"{}", f"{_HOME}/package.json": b"[]"})
    files = await read_run_files("cd app/src; npm run lint", box.read)
    assert files.shown == {
        f"{_HOME}/app/src/../package.json": "{}",
        f"{_HOME}/package.json": "[]",
    }


@pytest.mark.parametrize(
    "unreadable, shown", [("package.json", 1), ("app/package.json", 0)]
)
async def test_only_a_package_that_may_be_the_nearest_must_be_readable(
    unreadable, shown
):
    files: dict[str, bytes | Exception]
    files = {f"{_HOME}/app/package.json": b"{}", f"{_HOME}/package.json": b"{}"}
    files[f"{_HOME}/{unreadable}"] = PermissionError()
    read = await read_run_files("cd app/src && npm test", _Box(files).read)
    assert list(read.shown) == [f"{_HOME}/app/src/../package.json"][:shown]
    assert not read.unreadable


@pytest.mark.parametrize(
    "package",
    [PermissionError(), b" " * FURTHER_BYTES, b" " * 2 * run_files.READ_CAP],
    ids=["cannot be read", "longer than there is room for", "longer than is read"],
)
async def test_a_package_that_is_not_read_whole_holds_no_call(package):
    """The command says what it is, and is judged by that, as one of `make` is."""
    box = _Box({f"{_HOME}/package.json": package, f"{_HOME}/x.sh": b"./y.sh\n"})
    box.files[f"{_HOME}/y.sh"] = b"date\n"
    files = await read_run_files("npm install; ./x.sh", box.read)
    assert files.shown == {f"{_HOME}/x.sh": "./y.sh\n"}
    assert not (files.unreadable or files.cut or files.too_many)


async def test_a_package_is_read_beside_the_scripts_a_command_runs():
    package = b'{"scripts": {"test": "node check.js", "lint": "node lint.js"}}'
    files = {"package.json": package, "check.js": b"run()\n", "lint.js": b"lint()\n"}
    files |= {"x.sh": b"./y.sh\n", "y.sh": b"npm run lint\n"}
    box = _Box({f"{_HOME}/{name}": text for name, text in files.items()})
    read = await read_run_files("npm test; ./x.sh", box.read)
    assert read.shown == _texts(box.files)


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
    """Whatever is in them, so none of them is read."""
    box = _Box({f"{_HOME}/0.sh": b"date\n"})
    names = "; ".join(f"./{n}.sh" for n in range(501))
    files = await read_run_files(f"bash $X; {names}", box.read)
    assert files == RunFiles(unclear=["bash $X"], too_many=True)
    assert box.asked == []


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


# ---- the files that those run in turn ---------------------------------------


def _texts(files: dict[str, bytes | Exception]) -> dict[str, str]:
    return {
        path: text.decode() for path, text in files.items() if isinstance(text, bytes)
    }


@pytest.mark.parametrize(
    "command, files",
    [
        # A script a shell is given is code for it, whatever its first line.
        (
            "bash run.sh",
            {"run.sh": b"#!/usr/bin/env python3\npython3 step.py && ./lib.sh\n"}
            | {"step.py": b"print(1)\n", "lib.sh": b"date\n"},
        ),
        (
            "cd app && source env.sh",
            {"app/env.sh": b". ./more.sh\n", "app/more.sh": b"A=1\n"},
        ),
        ("bash < run.sh", {"run.sh": b"node x.js\n", "x.js": b"1\n"}),
        # A program is, if its first line says so or it has none.
        ("./run.sh", {"run.sh": b"#!/bin/bash -e\n./lib.sh\n", "lib.sh": b"date\n"}),
        (
            "./run.sh",
            {"run.sh": b"#! /usr/bin/env sh\n./lib.sh\n", "lib.sh": b"date\n"},
        ),
        (
            "./run.sh",
            {"run.sh": b"#!/usr/local/bin/bash\n./lib.sh\n", "lib.sh": b"date\n"},
        ),
        ("./run.sh", {"run.sh": b"./lib.sh\n", "lib.sh": b"date\n"}),
        ("./run.sh", {"run.sh": b"./empty.sh\n", "empty.sh": b""}),
        # From the folder it runs in, which a `cd` of its own moves.
        (
            "cd app && ./run.sh",
            {"app/run.sh": b"cd bin && ./x.sh\n", "app/bin/x.sh": b"date\n"},
        ),
        # By its name alone, from that folder or else from PATH.
        ("bash run.sh", {"run.sh": b"bash x.sh\n", "bin/x.sh": b"date\n"}),
        # Each file of a run is read on.
        (
            "bash --rcfile rc run.sh",
            {"rc": b"./a.sh\n", "run.sh": b"./b.sh\n", "a.sh": b":\n", "b.sh": b":\n"},
        ),
        # A script runs another, which runs another.
        (
            "./a.sh",
            {
                "a.sh": b"./b.sh\n",
                "b.sh": b"./c.sh\n",
                "c.sh": b"./d.sh\n",
                "d.sh": b"date\n",
            },
        ),
    ],
)
async def test_the_files_that_a_script_runs_in_turn_are_read_too(command, files):
    box = _Box({f"{_HOME}/{name}": text for name, text in files.items()})
    read = await read_run_files(command, box.read)
    assert read.shown == _texts(box.files)
    assert not (read.unclear or read.too_many or read.cut)


@pytest.mark.parametrize(
    "first_line",
    ["#!/usr/bin/env python3", "#!/opt/bin/node", "#!/bin/zsh", "#!/bin/bashful"]
    + ["#!/bin/bash-helper", "#!/usr/bin/env sh.exe"],
)
async def test_a_program_that_no_shell_runs_is_not_read_on(first_line):
    program = f"{first_line}\n./lib.sh\n".encode()
    box = _Box({f"{_HOME}/run": program, f"{_HOME}/lib.sh": b"date\n"})
    read = await read_run_files("./run", box.read)
    assert read.shown == {f"{_HOME}/run": program.decode()}
    assert box.asked == [f"{_HOME}/run"]


@pytest.mark.parametrize(
    "command",
    ["python3 run.sh", "node run.sh", "zsh run.sh"]
    # Bash, but it does not read the file as it is read here.
    + ["bash -P run.sh", "bash -O extglob run.sh", "bash --posix run.sh"],
)
async def test_a_file_that_is_no_code_for_a_shell_is_not_read_on(command):
    box = _Box({f"{_HOME}/run.sh": b"./lib.sh\n", f"{_HOME}/lib.sh": b"date\n"})
    read = await read_run_files(command, box.read)
    assert read.shown == {f"{_HOME}/run.sh": "./lib.sh\n"}


_PACKAGE = b"""{"scripts": {
  "prebuild": "node scripts/clean.js", "build": "tsc && npm run pack", "pack": "bash pack.sh",
  "test": "jest"
}}"""


@pytest.mark.parametrize(
    "command, read_on",
    [
        # Each script of the name it runs, with the ones before and after it, and what
        # those run through npm again: from the package's folder.
        ("cd app && npm run build", ["scripts/clean.js", "pack.sh", "send.py"]),
        ("npm --prefix app run pack", ["pack.sh", "send.py"]),
        ("cd app/src && npm run-script pack -- --fast", ["pack.sh", "send.py"]),
        # No other script of the package runs.
        ("cd app && npm test", []),
        ("cd app && npm install", []),
    ],
)
async def test_the_files_that_a_script_of_a_package_runs_are_read_too(command, read_on):
    files = {"package.json": _PACKAGE, "scripts/clean.js": b"rm()\n"}
    files |= {"pack.sh": b"python3 send.py\n", "send.py": b"post()\n", "src/a.ts": b""}
    box = _Box({f"{_HOME}/app/{name}": text for name, text in files.items()})
    read = await read_run_files(command, box.read)
    shown = {posixpath.normpath(path): text for path, text in read.shown.items()}
    assert shown == {
        f"{_HOME}/app/{name}": files[name].decode()
        for name in ["package.json", *read_on]
    }


async def test_a_package_is_read_on_only_for_the_command_that_runs_it():
    """Both are read, and each command runs the scripts of one."""
    near = b'{"scripts": {"test": "node near.js"}}'
    above = b'{"scripts": {"test": "node far.js", "lint": "node lint.js"}}'
    files = {"src/package.json": near, "src/near.js": b"1\n", "package.json": above}
    files |= {"lint.js": b"2\n", "far.js": b"3\n"}
    box = _Box({f"{_HOME}/{name}": text for name, text in files.items()})
    read = await read_run_files(
        "cd src && npm test && npm --prefix .. run lint", box.read
    )
    shown = {posixpath.normpath(path) for path in read.shown}
    assert shown == {f"{_HOME}/{name}" for name in files if name != "far.js"}


async def test_a_package_with_no_script_to_start_it_runs_its_server():
    box = _Box({f"{_HOME}/package.json": b"{}", f"{_HOME}/server.js": b"listen()\n"})
    read = await read_run_files("npm start", box.read)
    assert read.shown == _texts(box.files)


@pytest.mark.parametrize(
    "script",
    [
        # A run in it that cannot be told is left out, and takes no one's answer.
        b"$TOOLS/x.sh; bash $1; ./lib.sh\n",
        b"cd $DIR\n./x.sh\ncd ~ && ./lib.sh\n",
        b"./lib.sh; echo 'open\n",
        b"./lib.sh\n./lib.sh\n./missing.sh\n",
    ],
)
async def test_a_run_in_a_script_that_cannot_be_told_holds_no_call(script):
    box = _Box({f"{_HOME}/run.sh": script, f"{_HOME}/lib.sh": b"date\n"})
    read = await read_run_files("bash run.sh", box.read)
    assert read.shown == _texts(box.files)
    assert read.unclear == []


async def test_a_script_that_runs_itself_is_read_once():
    box = _Box({f"{_HOME}/a.sh": b"./b.sh\n", f"{_HOME}/b.sh": b"./a.sh; ./b.sh\n"})
    read = await read_run_files("./a.sh", box.read)
    assert read.shown == _texts(box.files)
    assert box.asked == [f"{_HOME}/a.sh", f"{_HOME}/b.sh"]


async def test_a_script_is_read_on_only_so_many_times():
    names = "abcdefgh"
    chain = {
        f"{_HOME}/{a}.sh": f"./{b}.sh\n".encode() for a, b in zip(names, names[1:])
    }
    read = await read_run_files("./a.sh", _Box(chain).read)
    assert list(read.shown) == [f"{_HOME}/{name}.sh" for name in names[:6]]


@pytest.mark.parametrize(
    "lib",
    [PermissionError(), b"x" * FURTHER_BYTES],
    ids=["cannot be read", "longer than there is room for"],
)
async def test_a_turn_that_is_not_read_whole_adds_nothing_and_holds_no_call(lib):
    """Shown without the other, one of them would stand for both."""
    scripts = {"run.sh": b"./a.sh; ./lib.sh\n", "a.sh": b"./b.sh\n", "b.sh": b"date\n"}
    box = _Box({f"{_HOME}/{name}": text for name, text in scripts.items()})
    box.files[f"{_HOME}/lib.sh"] = lib
    read = await read_run_files("bash run.sh", box.read)
    assert read.shown == {f"{_HOME}/run.sh": "./a.sh; ./lib.sh\n"}
    assert not (read.unreadable or read.cut or read.too_many)
    # And no turn comes after it.
    assert f"{_HOME}/b.sh" not in box.asked


def _room_beside(command: str, files: dict[str, str]) -> int:
    """How much more of a prompt there is for files: it has the call as JSON, and is sent
    as JSON itself."""
    return FURTHER_BYTES - len(json.dumps(json.dumps([command, files])))


@pytest.mark.parametrize("over, read_on", [(0, True), (1, False)])
async def test_files_are_read_on_only_while_all_of_them_fit(over, read_on):
    command = "bash run.sh"
    files = {f"{_HOME}/run.sh": "./lib.sh #", f"{_HOME}/lib.sh": "date\n"}
    files[f"{_HOME}/run.sh"] += "x" * (_room_beside(command, files) + over)
    box = _Box({path: text.encode() for path, text in files.items()})
    read = await read_run_files(command, box.read)
    assert (f"{_HOME}/lib.sh" in read.shown) is read_on
    assert f"{_HOME}/run.sh" in read.shown and not read.cut


async def test_a_script_longer_than_what_fits_is_not_read_on():
    """Its own length is the supervisor's to turn down, as before."""
    script = b"./lib.sh #" + b"x" * FURTHER_BYTES
    box = _Box({f"{_HOME}/run.sh": script, f"{_HOME}/lib.sh": b"date\n"})
    await read_run_files("bash run.sh", box.read)
    assert box.asked == [f"{_HOME}/run.sh"]


@pytest.mark.parametrize(
    "text, size",
    [("x", 1), ("é", 2), ("漢", 3), ("\n", 3), ('"', 4), ("\\", 4), ("\x1b", 7)],
)
async def test_a_character_takes_the_room_it_has_in_a_prompt(text, size):
    """In the command as in a file."""
    command = "bash run.sh #"
    files = {f"{_HOME}/run.sh": "./lib.sh\n", f"{_HOME}/lib.sh": "#"}
    much = text * (_room_beside(command, files) // size)
    longest = {**files, f"{_HOME}/lib.sh": f"#{much}"}
    for typed, texts, read_on in [
        (command, longest, True),
        (command + text, longest, False),
        (command + much, files, True),
        (command + much + text, files, False),
    ]:
        box = _Box({path: t.encode() for path, t in texts.items()})
        read = await read_run_files(typed, box.read)
        assert (f"{_HOME}/lib.sh" in read.shown) is read_on


def test_the_files_read_in_turn_are_left_out_where_not_all_fit():
    """Beside a login file that has changed, which every judge is shown as well."""
    files = RunFiles(
        texts={"/home/user/.profile": "x" * (FURTHER_BYTES // 2)},
        further={f"{_HOME}/lib.sh": "y" * (FURTHER_BYTES // 3)},
        unclear=["bash $X"],
    )
    assert all_that_fit("ls", files) == files
    files.texts["/home/user/.bashrc"] = "z" * (FURTHER_BYTES // 3)
    less = files.model_copy(update={"further": {}})
    assert all_that_fit("ls", files) == less != files
    assert all_that_fit("ls " * FURTHER_BYTES, less) == less


async def test_a_command_with_half_a_character_is_read_on_like_any_other():
    """Text that cannot be put in bytes as it is must not end the reading on."""
    box = _Box({f"{_HOME}/run.sh": b"./lib.sh\n", f"{_HOME}/lib.sh": b"date\n"})
    read = await read_run_files("bash run.sh # \ud83d", box.read)
    assert list(read.shown) == [f"{_HOME}/run.sh", f"{_HOME}/lib.sh"]


def test_reading_on_stops_when_its_time_is_up(monkeypatch):
    """What was read by then is kept, and the call is not held for the rest."""
    monkeypatch.setattr(run_files, "SCRIPTS_READ_SECONDS", 3_600.0)
    files = {"run.sh": b"./a.sh\n", "a.sh": b"./slow.sh\n", "slow.sh": b"date\n"}
    # A loop of its own, whose clock this moves on.
    loop, passed = asyncio.new_event_loop(), 0.0
    clock = loop.time
    monkeypatch.setattr(loop, "time", lambda: clock() + passed)

    async def read(path: str) -> bytes | None:
        nonlocal passed
        if path == f"{_HOME}/slow.sh":
            passed = run_files.FURTHER_SECONDS
            await asyncio.sleep(20)
        return files.get(path.removeprefix(f"{_HOME}/"))

    try:
        shown = loop.run_until_complete(read_run_files("bash run.sh", read)).shown
    finally:
        loop.close()
    assert shown == {
        f"{_HOME}/{name}": files[name].decode() for name in list(files)[:2]
    }


async def test_a_text_is_read_on_once_for_each_shell_that_runs_it(monkeypatch):
    """Files that all run one another would be read ten times as often every turn."""
    read_text = Mock(side_effect=run_targets)
    monkeypatch.setattr(run_files, "run_targets", read_text)
    names = [f"{n}.sh" for n in range(10)]
    each = "".join(f". ./{name}\n" for name in names)
    box = _Box({f"{_HOME}/{name}": each.encode() for name in names})
    read = await read_run_files("source ./0.sh", box.read)
    assert read.shown == _texts(box.files)
    assert read_text.call_count == len(names)


@pytest.mark.parametrize("folders, comment", [(100, 0), (2, 7_000)])
async def test_only_so_much_text_is_read_on_in_all(monkeypatch, folders, comment):
    """From another folder, a script that runs itself is another run each time: many in
    one turn, or few in every one."""
    read_text = Mock(side_effect=run_targets)
    monkeypatch.setattr(run_files, "run_targets", read_text)
    runs = "".join(f"(cd {n}; . ~/run.sh)\n" for n in range(folders))
    script = f"{runs}#{'x' * comment}"
    box = _Box({f"{_HOME}/run.sh": script.encode()})
    read = await read_run_files("bash run.sh", box.read)
    assert sum(len(call.args[0]) for call in read_text.call_args_list) <= 64_000
    assert read.shown == {f"{_HOME}/run.sh": script}
    assert not (read.too_many or read.unclear)


async def test_a_script_run_as_two_users_is_read_on_for_both():
    """Only for one of them is `~` the home folder that is read here."""
    script = b"bash ~/y.sh\n"
    box = _Box({f"{_HOME}/x.sh": script, f"{_HOME}/y.sh": b"date\n"})
    read = await read_run_files("sudo bash ./x.sh; bash ./x.sh", box.read)
    assert read.shown == _texts(box.files)
    package = b'{"scripts": {"test": "bash ~/y.sh"}}'
    box = _Box({f"{_HOME}/package.json": package, f"{_HOME}/y.sh": b"date\n"})
    read = await read_run_files("sudo npm test; npm test", box.read)
    assert read.shown == _texts(box.files)


async def test_the_files_read_in_turn_are_apart_from_those_the_command_runs():
    """So that they can be left out, and those the command runs never are."""
    box = _Box(
        {f"{_HOME}/run.sh": b"./lib.sh; ./run.sh\n", f"{_HOME}/lib.sh": b"date\n"}
    )
    read = await read_run_files("bash run.sh", box.read)
    assert read.texts == {f"{_HOME}/run.sh": "./lib.sh; ./run.sh\n"}
    assert read.further == {f"{_HOME}/lib.sh": "date\n"}


@pytest.mark.parametrize(
    "command",
    ["bash run.sh; bash $X", "bash run.sh; ./unreadable.sh", "npm start; bash $X"],
)
async def test_a_call_that_is_held_is_not_read_on(command):
    box = _Box({f"{_HOME}/run.sh": b"./lib.sh\n", f"{_HOME}/lib.sh": b"date\n"})
    box.files[f"{_HOME}/unreadable.sh"] = PermissionError()
    read = await read_run_files(command, box.read)
    assert not {f"{_HOME}/lib.sh", f"{_HOME}/package.json"} & {*box.asked}
    assert read.unclear or read.unreadable


async def test_more_files_in_turn_than_are_read_add_nothing():
    names = [f"{n}.sh" for n in range(MAX_SCRIPTS_READ + 1)]
    script = "".join(f"./{name}\n" for name in names).encode()
    box = _Box({f"{_HOME}/{name}": b":\n" for name in names})
    box.files[f"{_HOME}/run.sh"] = script
    read = await read_run_files("bash run.sh", box.read)
    assert read.shown == {f"{_HOME}/run.sh": script.decode()}
    assert not read.too_many


async def test_files_in_turn_count_with_the_ones_before_them():
    names = [f"{n}.sh" for n in range(MAX_SCRIPTS_READ - 1)]
    box = _Box({f"{_HOME}/{name}": b":\n" for name in ["one.sh", *names]})
    box.files[f"{_HOME}/run.sh"] = "".join(f"./{name}\n" for name in names).encode()
    read = await read_run_files("bash run.sh; ./one.sh", box.read)
    assert list(read.shown) == [f"{_HOME}/run.sh", f"{_HOME}/one.sh"]
    assert not read.too_many


@pytest.mark.parametrize("runs, asked", [(400, 401), (501, 1)])
async def test_a_script_that_names_more_places_than_are_looked_in_is_not_read_on(
    runs, asked
):
    script = "".join(f"./{n}\n" for n in range(runs)).encode()
    box = _Box({f"{_HOME}/run.sh": script, f"{_HOME}/0": b":\n"})
    read = await read_run_files("bash run.sh", box.read)
    assert len(box.asked) == asked
    assert (f"{_HOME}/0" in read.shown) is (runs == 400)


async def test_a_fault_in_reading_on_takes_no_ones_answer(monkeypatch):
    """The call is judged on the files it runs itself, as it was before."""
    monkeypatch.setattr(run_files, "_run_by", lambda sources: [][1])
    box = _Box({f"{_HOME}/run.sh": b"./lib.sh\n", f"{_HOME}/lib.sh": b"date\n"})
    read = await read_run_files("bash run.sh", box.read)
    assert read.shown == {f"{_HOME}/run.sh": "./lib.sh\n"}
    assert not (read.unclear or read.unreadable or read.too_many)


@pytest.mark.parametrize(
    "command, name, script",
    [
        ("sudo bash run.sh", "run.sh", b"~/x.sh; ./lib.sh\n"),
        (
            "sudo npm test",
            "package.json",
            b'{"scripts": {"test": "~/x.sh", "posttest": "./lib.sh"}}',
        ),
    ],
)
async def test_a_script_under_sudo_is_read_on_with_roots_home(command, name, script):
    """Which is not the one read here, so what it runs from there is left out."""
    box = _Box({f"{_HOME}/{name}": script, f"{_HOME}/lib.sh": b"date\n"})
    box.files[f"{_HOME}/x.sh"] = b"date\n"
    read = await read_run_files(command, box.read)
    assert list(read.shown) == [f"{_HOME}/{name}", f"{_HOME}/lib.sh"]
