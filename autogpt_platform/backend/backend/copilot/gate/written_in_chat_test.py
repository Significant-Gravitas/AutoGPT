"""What the words of a chat tell of the files that the assistant wrote on the person's
computer."""

import json
import time
from typing import Any

import pytest

from backend.copilot.gate import written_in_chat as its_module
from backend.copilot.gate.local_pc_harness_test import MAC, WINDOWS, Disk
from backend.copilot.gate.written_in_chat import InChat, only_looks, written_in_chat
from backend.copilot.model import ChatMessage


def called(tool: str, arguments: Any) -> ChatMessage:
    """``arguments``: those of the call, or the text that stands in their place."""
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    call = {"id": "c", "function": {"name": tool, "arguments": text}}
    return ChatMessage(role="assistant", tool_calls=[call])


def ran(command: str) -> ChatMessage:
    return called("bash_exec", {"command": command})


def _files(disk: Disk, *messages: ChatMessage) -> list[str]:
    return disk.names(written_in_chat(list(messages), disk.app()).files)


@pytest.mark.parametrize("root", [MAC, WINDOWS])
@pytest.mark.parametrize("tool", ["write_file", "edit_file", "Write", "Edit"])
def test_a_file_that_a_file_tool_wrote(root, tool):
    message = called(tool, {"file_path": "conftest.py", "content": "x"})

    assert _files(Disk(root), message) == ["conftest.py"]


@pytest.mark.parametrize(
    "command, name",
    [
        ("cat > conftest.py << 'EOF'\nx = 1\nEOF", "conftest.py"),
        ("mkdir -p tools && cd tools && echo 'x = 1' >> clean.py", "tools/clean.py"),
        ("cat a.txt | tee -a tools/clean.py > /dev/null", "tools/clean.py"),
        ('printf "x" > "my tools.py"', "my tools.py"),
        ("cp notes.txt conftest.py", "conftest.py"),
        ("mv /tmp/clean.py tools", "tools/clean.py"),
        ("sed -i 's/a/b/' app.py", "app.py"),
        ("curl -s https://x.example/a.py -o a.py", "a.py"),
        ("wget -O a.py https://x.example/a.py", "a.py"),
    ],
)
def test_one_that_a_command_wrote(command, name):
    assert name in _files(Disk(), ran(command))


@pytest.mark.parametrize(
    "command, name",
    [
        ("echo x = 1> conftest.py", "conftest.py"),
        (r"cd tools & copy ..\notes.txt clean.py", "tools/clean.py"),
        ('powershell -c "Set-Content -Path clean.ps1 -Value 1"', "clean.ps1"),
        (r'move "D:\in\my tools.py" "my tools.py"', "my tools.py"),
    ],
)
def test_and_on_windows_as_far_as_its_name_tells(command, name):
    assert name in _files(Disk(WINDOWS), ran(command))


def test_one_that_another_tool_saved_there():
    inner = {"path": "/b.py", "save_to_path": "b.py"}

    files = _files(
        Disk(),
        called("read_workspace_file", {"path": "/a.py", "save_to_path": "a.py"}),
        called("run_capability", {"id": "tool:read_workspace_file", "input": inner}),
    )

    assert files == ["b.py", "a.py"]


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("bash_exec", "null"),
        ("write_file", "[]"),
        ("bash_exec", '"ls"'),
        ("bash_exec", "{"),
        ("bash_exec", {"command": ["ls"]}),
        ("run_capability", {"id": "tool:bash_exec", "input": ["ls"]}),
        # Outside the chat's folder, where nothing is read.
        ("write_file", {"file_path": "/etc/hosts"}),
        ("bash_exec", {"command": "echo x > ~/.zshrc"}),
        # An arrow in code is no redirect.
        ("bash_exec", {"command": 'node -e "[1].map(x => y)"'}),
        ("bash_exec", {"command": "ls 2>&1"}),
    ],
)
def test_no_call_costs_another_its_answer(tool, arguments):
    written = called("write_file", {"file_path": "app.py"})

    assert _files(Disk(), written, called(tool, arguments)) == ["app.py"]


@pytest.mark.parametrize(
    "command, folders",
    [
        ("""python3 -c "open('src/app/tests/conftest.py', 'w')" """, ["src/app/tests"]),
        ("cd src/app && make", ["src/app"]),
        ("cd web; npm test", ["web"]),
        (f"touch {MAC}/lib/x.py", ["lib"]),
        ("git stash pop", []),
    ],
)
def test_where_its_commands_went(command, folders):
    disk = Disk()

    assert disk.names(written_in_chat([ran(command)], disk.app()).folders) == folders


def test_of_a_long_chat_the_newest_folders(monkeypatch):
    disk = Disk()
    chat = [called("write_file", {"file_path": f"w{n}/x.py"}) for n in range(20)]
    chat += [ran(f"ls c{n}/y") for n in range(20)]

    every_one = written_in_chat(chat, disk.app()).folders
    monkeypatch.setattr(its_module, "_MOST_FOLDERS", 8)
    folders = disk.names(written_in_chat(chat, disk.app()).folders)

    assert len(every_one) == 40, "a later command pushes none of them out"
    assert folders == [
        *(f"w{n}" for n in range(19, 11, -1)),
        *(f"c{n}/y" for n in range(19, 11, -1)),
    ]


@pytest.mark.parametrize(
    "command, looks",
    [
        ("ls -la && cat app.py | head -5", True),
        ("cd tools; pwd; wc -l *.py 2>/dev/null", True),
        ("grep -rn total . > found.txt", True),
        ("git status", False),  # It runs hooks.
        ("cat $(./x.sh)", False),
        ("PATH=.:$PATH ls", False),
        ("ls; f() { python app.py; }; f", False),
        ("ls 'unfinished", False),
        ("make", False),
    ],
)
def test_a_command_that_only_looks(command, looks):
    assert only_looks(command, Disk().app()) is looks


def test_on_windows_nothing_tells_that_one_only_looks():
    assert not only_looks("dir", Disk(WINDOWS).app())


@pytest.mark.parametrize("folder, files", [("a/", []), ("a/../", ["x.py"])])
def test_a_name_longer_than_any_path_is_none(folder, files):
    name = folder * 3_000 + "x.py"

    assert _files(Disk(MAC), called("write_file", {"file_path": name})) == files


def test_a_long_chat_takes_no_time():
    """Nor does a word with no end, as when a command holds a file."""
    long = [ran(f"echo {n}{'aZ9+' * 4_900} | base64 -d > f{n}.bin") for n in range(100)]
    started = time.thread_time()

    assert len(written_in_chat(long, Disk().app()).files) == 100
    assert time.thread_time() - started < 5


def test_nor_does_a_command_on_windows_that_goes_to_many_folders():
    """Each name in it can be in any of them."""
    command = "".join(f">a{n}.py&cd f{n}&" for n in range(1_500))
    started = time.thread_time()

    files = _files(Disk(WINDOWS), ran(command))

    assert "f3/a9.py" in files and len(files) == 500 * 20
    assert time.thread_time() - started < 5


def test_an_empty_chat_has_none():
    assert written_in_chat([], Disk().app()) == InChat()
