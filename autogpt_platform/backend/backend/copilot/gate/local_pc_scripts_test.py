"""Which scripts the judges are shown of a command on the person's own computer."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.gate import run_files
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.local_pc_files import scripts_there
from backend.copilot.local_executor import LocalPCBusyError
from backend.copilot.tools.local_pc_shim import LocalPCShim
from backend.util.sandbox_login import READ_CAP

_MAC = "/Users/sam/Documents"
_WINDOWS = r"C:\Users\sam\Documents"
_TEXT = "print('hi')"


@pytest.fixture(autouse=True)
def _time_for_the_packages(monkeypatch):
    """However busy the machine."""
    monkeypatch.setattr(run_files, "FURTHER_SECONDS", 60.0)


def _computer(
    root: str, *files: str, text: str = _TEXT, room_for: int = 4, locked: str = ""
) -> LocalPCShim:
    """The app on it, with ``files`` by their paths, and one that it may not read. It takes
    so many requests at a time."""
    pc = LocalPCShim.__new__(LocalPCShim)
    pc.platform = "windows" if "\\" in root else "darwin"
    pc.allowed_root = root
    at_work: list[str] = []

    async def read_capped(path: str, most: int) -> bytes:
        if len(at_work) == room_for:
            await asyncio.sleep(0)
            raise LocalPCBusyError("at its limit")
        at_work.append(path)
        await asyncio.sleep(0)
        at_work.remove(path)
        if path == locked:
            raise PermissionError(path)
        if path not in files:
            raise FileNotFoundError(path)
        return text.encode()[: most + 1]

    pc.files = MagicMock(read_capped=AsyncMock(side_effect=read_capped))
    pc.commands = MagicMock()
    return pc


async def _shown_with(command: str, pc: LocalPCShim) -> RunFiles:
    files = await scripts_there(command, pc)
    assert set(files.whole) == {path for path, text in files.shown.items() if text}
    assert "whole" not in files.model_dump() and "whole" not in repr(files)
    return files.model_copy(update={"whole": {}})


@pytest.mark.parametrize(
    "command, shown",
    [
        ("python3 tidy.py", {f"{_MAC}/tidy.py": _TEXT}),
        ("bash tidy.py", {f"{_MAC}/tidy.py": _TEXT}),
        ("cd sub && python3 -u more.py", {f"{_MAC}/sub/more.py": _TEXT}),
        ("ls -la", {}),
        # It is not there: the command writes it first, or fails.
        ("python3 gone.py", {}),
        # Nor is it looked for on the PATH that the sandbox has.
        ("bash gone.sh", {}),
        ("python3 /opt/other.py", {"other.py": None}),
        ("python3 /usr/local/bin/other.py", {"other.py": None}),
        ("/opt/homebrew/bin/ffmpeg -i a.mov a.mp4", {}),
        ("/Applications/Word.app/Contents/MacOS/word --print a.docx", {}),
        ("/opt/../tmp/tool", {"tool": None}),
        ("/tmp/tool", {"tool": None}),
        ("./tool", {}),
    ],
)
async def test_on_a_mac_the_scripts_it_runs_are_read(command, shown):
    pc = _computer(_MAC, f"{_MAC}/tidy.py", f"{_MAC}/sub/more.py", "/opt/other.py")

    files = await _shown_with(command, pc)

    assert files == RunFiles(texts=shown)
    assert pc.commands.mock_calls == []


@pytest.mark.parametrize("chars, is_shown", [(100, True), (20_000, False)])
async def test_a_package_is_shown_there_where_it_fits(chars, is_shown):
    text = json.dumps({"scripts": {"test": "vitest run"}, "about": "x" * chars})
    pc = _computer(_MAC, f"{_MAC}/package.json", text=text)

    files = await _shown_with("npm test", pc)

    assert files == RunFiles(further={f"{_MAC}/package.json": text} if is_shown else {})


async def test_a_script_in_another_of_the_chats_folders_is_read():
    pc = _computer(_MAC, "/Users/sam/work/x.py")
    more = LocalPCShim.__new__(LocalPCShim)
    more.allowed_root = "/Users/sam/work"
    pc.folder_shims["f1"] = more

    files = await _shown_with("python3 /Users/sam/work/x.py", pc)

    assert files.texts == {"/Users/sam/work/x.py": _TEXT}


async def test_where_the_home_folder_is_cannot_be_told_there():
    pc = _computer(_MAC)

    files = await _shown_with("python3 ~/tidy.py", pc)

    assert files.unclear == ["python3 ~/tidy.py"]
    pc.files.read_capped.assert_not_awaited()


@pytest.mark.parametrize(
    "command, shown",
    [
        ("python tidy.py", {"tidy.py": _TEXT}),
        (r"powershell -File .\CLEAN.PS1", {r".\CLEAN.PS1": _TEXT}),
        (r'powershell -Command "& { .\CLEAN.PS1 -All }"', {r".\CLEAN.PS1": _TEXT}),
        (
            rf'python "{_WINDOWS}\my scripts\all of it.py" --fast',
            {rf"{_WINDOWS}\my scripts\all of it.py": _TEXT},
        ),
        ("node --require=./hook.js app.js", {"./hook.js": _TEXT, "app.js": _TEXT}),
        ("echo done>out.txt&python tidy.py", {"tidy.py": _TEXT}),
        (r"python D:\other\tidy.py", {r"D:\other\tidy.py": None}),
        # What cmd.exe or PowerShell fills in cannot be told here.
        (r"python %USERPROFILE%\tidy.py", {r"%USERPROFILE%\tidy.py": None}),
        (r"powershell $env:TEMP\tidy.ps1", {r"$env:TEMP\tidy.ps1": None}),
        (r"powershell -File ~\tidy.ps1", {r"~\tidy.ps1": None}),
        ("dir /s *.txt", {}),
        ("dir /b *.py", {}),
        ("curl -O https://files.example/setup.ps1", {}),
    ],
)
async def test_on_windows_every_script_that_it_names_is_read(command, shown):
    names = ("tidy.py", "CLEAN.PS1", r"my scripts\all of it.py", "hook.js", "app.js")
    pc = _computer(_WINDOWS, *(rf"{_WINDOWS}\{name}" for name in names))

    files = await _shown_with(command, pc)

    assert files == RunFiles(texts=shown)
    assert pc.commands.mock_calls == []


@pytest.mark.parametrize(
    "command, absent",
    [
        ("python gone.py", ["gone.py"]),
        # It is in that folder, which nothing here can follow the command to.
        ("cd sub && python more.py", ["more.py"]),
        ("copy tidy.py copy.py", ["copy.py"]),
        ("python tidy.py", []),
    ],
)
async def test_on_windows_a_script_that_was_not_found_is_named(command, absent):
    pc = _computer(_WINDOWS, rf"{_WINDOWS}\tidy.py", rf"{_WINDOWS}\sub\more.py")

    files = await _shown_with(command, pc)

    assert files.absent == absent
    # It holds no call by itself: the command may be what makes it.
    assert files.unreadable == []


@pytest.mark.parametrize("is_there", [True, False])
@pytest.mark.parametrize("command", ["{} & {}", "{1} & {0}"])
async def test_on_windows_another_of_the_same_name_hides_none(command, is_there):
    command = command.format("python sub/x.py", "python x.py")
    locked = rf"{_WINDOWS}\sub\x.py" if is_there else ""
    pc = _computer(_WINDOWS, rf"{_WINDOWS}\x.py", locked=locked)

    files = await _shown_with(command, pc)

    unread = {"sub/x.py": None} if is_there else {}
    assert files.texts == {"x.py": _TEXT, **unread}
    assert files.absent == ([] if is_there else ["sub/x.py"])


@pytest.mark.parametrize(
    "command, is_shown",
    [
        ("npm test", True),
        ("cd . & NPM.cmd run build", True),
        ("pnpm build", True),
        ("node server.js", False),
        ("echo npm-debug.log", False),
    ],
)
async def test_on_windows_a_package_is_shown_where_its_scripts_may_run(
    command, is_shown
):
    pc = _computer(_WINDOWS, rf"{_WINDOWS}\package.json", text='{"scripts": {}}')

    files = await _shown_with(command, pc)

    assert files.further == ({"package.json": '{"scripts": {}}'} if is_shown else {})
    assert files.texts == {}


@pytest.mark.parametrize(
    "count, chars, shown",
    [
        (9, 100, 9),  # As `git add` names them.
        (21, 100, 20),
        (3, 25_000, 2),
        (1, 60_000, 1),
        (1, 60_001, 0),
        (1, READ_CAP + 1, 0),
    ],
)
async def test_on_windows_a_script_that_is_not_shown_is_said_to_be_unread(
    count, chars, shown
):
    names = [f"part{n}.js" for n in range(count)]
    text = "x" * chars
    pc = _computer(_WINDOWS, *(rf"{_WINDOWS}\{name}" for name in names), text=text)

    files = await _shown_with(f"node {' '.join(names)}", pc)

    of_each = dict.fromkeys(names[:shown], text) | dict.fromkeys(names[shown:])
    assert files == RunFiles(texts=of_each)


@pytest.mark.parametrize("over, is_shown", [(0, True), (1, False)])
async def test_on_windows_the_start_of_a_script_is_not_shown_as_all_of_it(
    over, is_shown
):
    """Not every character is one byte, so one that is cut can be short enough to show."""
    text = "я" * (READ_CAP // 2) + "x" * over
    pc = _computer(_WINDOWS, rf"{_WINDOWS}\clean.py", text=text)

    files = await _shown_with("python clean.py", pc)

    assert files == RunFiles(texts={"clean.py": text if is_shown else None})


@pytest.mark.parametrize("over, is_cut", [(0, False), (1, True)])
async def test_a_script_longer_than_is_read_is_said_to_be_cut(over, is_cut):
    pc = _computer(_MAC, f"{_MAC}/big.py", text="x" * (READ_CAP + over))

    files = await _shown_with("python3 big.py", pc)

    assert files.cut is is_cut


@pytest.mark.parametrize("room_for, is_read", [(4, True), (3, True), (0, False)])
async def test_the_app_there_is_asked_for_no_more_than_it_takes_at_a_time(
    room_for, is_read
):
    """Its person can have it take fewer, and it can be paused."""
    names = [f"{n}.py" for n in range(9)]
    pc = _computer(_MAC, *(f"{_MAC}/{name}" for name in names), room_for=room_for)

    files = await _shown_with("; ".join(f"python3 {name}" for name in names), pc)

    expected = [f"{_MAC}/{name}" for name in names] if is_read else names
    assert list(files.texts) == expected
    assert files.unreadable == ([] if is_read else names)


@pytest.mark.parametrize("root", [_MAC, _WINDOWS])
async def test_a_computer_that_does_not_answer_leaves_the_script_unread(root):
    pc = _computer(root)
    pc.files.read_capped.side_effect = ConnectionError("gone")

    files = await _shown_with("python tidy.py", pc)

    assert files.unreadable == ["tidy.py"]
