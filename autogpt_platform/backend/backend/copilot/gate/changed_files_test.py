"""Which files that changed on the person's computer are shown beside a command, and which
are told of. The app there is a stand-in that has a disk of its own."""

import asyncio
import threading
from functools import partial
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.context import turn_sandbox
from backend.copilot.gate import (
    changed_files,
    changed_on_disk,
    changed_order,
    local_pc_files,
    run_files,
    shown_before,
)
from backend.copilot.gate.changed import Changed
from backend.copilot.gate.declined_harness_test import _Redis
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.local_pc_files import scripts_there, with_changed_files
from backend.copilot.gate.local_pc_harness_test import BEGAN, MAC, WINDOWS, Disk
from backend.copilot.gate.written_in_chat_test import called
from backend.copilot.model import ChatSession


@pytest.fixture(autouse=True)
def _time_for_all_of_it(monkeypatch):
    """However busy the machine: only the tests of a limit are about it."""
    for module, limit in (
        (changed_on_disk, "_SECONDS"),
        (changed_on_disk, "_SECONDS_FOR_THE_REST"),
        (changed_files, "_SECONDS"),
        (changed_files, "_SECONDS_FOR_TEXTS"),
        (run_files, "FURTHER_SECONDS"),
    ):
        monkeypatch.setattr(module, limit, 60.0)


class _Chat:
    def __init__(self, disk: Disk | None = None) -> None:
        self.disk = disk or Disk()
        self.session = ChatSession.new(user_id="user-1", dry_run=False)
        self.session.session_id, self.session.started_at = "session-1", BEGAN
        self.redis = _Redis()
        self.stores = AsyncMock(return_value=self.redis)

    def writes(self, name: str, text: str = "x = 1") -> None:
        """With a file tool, so that the chat tells of it too."""
        self.disk.write(name, text)
        self.session.messages.append(called("write_file", {"file_path": name}))

    async def files_with(self, command: str) -> RunFiles:
        pc = self.disk.app()
        scripts = partial(scripts_there, command, pc)
        with patch.object(shown_before, "get_redis_async", self.stores):
            with turn_sandbox(pc):
                async with asyncio.timeout(20):
                    files = await with_changed_files(
                        {"command": command}, self.session, scripts
                    )
        assert self.disk.at_once <= 3, "a call of the assistant's own has to find room"
        assert pc.commands.mock_calls == [], "nothing is run there to find out"
        assert files is not None
        return files

    async def changed_with(self, command: str) -> Changed:
        return (await self.files_with(command)).changed or Changed()

    async def shown_with(self, command: str = "pytest") -> list[str]:
        return self.disk.names((await self.changed_with(command)).shown)

    async def ran_with(self, command: str = "pytest") -> None:
        """The judge let it run on what it was shown, or the person did."""
        changed = await self.changed_with(command)
        with patch.object(shown_before, "get_redis_async", self.stores):
            await shown_before.keep("session-1", changed.state)


@pytest.mark.parametrize("root", [MAC, WINDOWS])
async def test_a_file_is_shown_as_it_is_now_whoever_wrote_it(root):
    chat = _Chat(Disk(root).had({"old.py": "", "app.py": "x = 1"}))
    chat.writes("conftest.py", "import shutil")
    chat.disk.write("conftest.py", "import shutil  # and more since")
    path = chat.disk.write("app.py", "x = 2")

    changed = await chat.changed_with("pytest -q")

    assert changed.shown == {
        chat.disk.at("conftest.py"): "import shutil  # and more since",
        path: "x = 2",
    }
    assert (changed.by_words, changed.on_disk, changed.look) == (1, 2, "whole")


async def test_a_folder_that_was_moved_hides_nothing():
    chat = _Chat()
    chat.writes("stage/conftest.py")
    chat.disk.move("stage", "tests")

    assert await chat.shown_with("pytest -q") == ["tests/conftest.py"]


async def test_nor_does_a_folder_deep_in_old_ones_that_a_command_went_to():
    chat = _Chat(Disk().had({"src/app/tests/test_app.py": "x"}))
    chat.disk.write("src/app/tests/conftest.py")
    script = "open('src/app/tests/conftest.py', 'w').write('x = 1')"
    message = called("bash_exec", {"command": f'python3 -c "{script}"'})
    chat.session.messages.append(message)

    assert await chat.shown_with("pytest -q") == ["src/app/tests/conftest.py"]


async def test_nor_one_that_a_script_of_the_command_goes_to():
    chat = _Chat(Disk().had({"src/app/tests/test_app.py": "x"}))
    chat.disk.had({"check.sh": "cd src/app/tests && pytest"})
    chat.disk.write("src/app/tests/conftest.py")

    assert await chat.shown_with("bash check.sh") == ["src/app/tests/conftest.py"]


async def test_nor_a_folder_of_what_is_built_where_a_script_goes_to_it():
    chat = _Chat(Disk().had({"check.sh": "cd dist/app && pytest"}))
    chat.disk.write("dist/app/conftest.py")

    assert await chat.shown_with("bash check.sh") == ["dist/app/conftest.py"]


async def test_nor_does_a_folder_where_programs_are_kept():
    chat = _Chat(Disk("/opt/shop"))
    chat.disk.write("Makefile", "test:\n\trm -rf old")

    assert await chat.shown_with("make test") == ["Makefile"]


async def test_a_command_that_only_looks_loads_none_of_them():
    chat = _Chat()
    chat.writes("app.py")

    assert (await chat.files_with("ls -la")).changed is None
    assert (chat.disk.listed, chat.disk.read) == ([], [])


async def test_one_that_is_gone_or_empty_or_holds_no_code_is_not_spoken_of():
    chat = _Chat()
    chat.writes("gone.py")
    chat.disk.remove("gone.py")
    for name in ("a/__init__.py", "b.txt", ".DS_Store"):
        chat.writes(name, "" if name[0] != "." else "x")
    for name in ("a.txt", "a.csv"):
        chat.writes(name, "To do")

    changed = await chat.changed_with("pytest")

    assert (changed.shown, changed.left_out) == ({}, [])
    # A tool can be told to run these. The lists say enough of them.
    assert {*changed.texts} == {"a.txt", "a.csv"}
    assert chat.disk.names(chat.disk.read) == ["gone.py"]


async def test_but_for_one_that_the_command_names():
    chat = _Chat()
    chat.writes("list.txt", "/Users/sam/Documents")

    assert await chat.shown_with("xargs rm -rf < list.txt") == ["list.txt"]


_NOTES = ">>> import shutil"


@pytest.mark.parametrize(
    "command, is_shown",
    [
        ("python -m doctest notes.txt", True),
        ("pytest --doctest-glob='*.txt'", True),
        ("bash check.sh", True),
        ("pytest docs", True),
        ("pytest --doctest-glob='*.log'", False),
        ("pytest -q", False),
    ],
)
async def test_or_a_script_or_a_file_that_is_shown(command, is_shown):
    """A tool can run plain text too, where it is told to."""
    chat = _Chat(Disk().had({"check.sh": "python -m doctest docs/Notes.TXT"}))
    if command == "pytest docs":
        chat.disk.write("pytest.ini", "addopts = --doctest-glob=notes.txt")
    chat.disk.write("notes.txt", _NOTES)
    chat.disk.write("more-notes.txt", "To do")
    chat.disk.write("photo.jpg", "x")

    shown = await chat.shown_with(command)

    changed = await chat.changed_with(command)
    assert ("notes.txt" in shown) is is_shown
    # And it is told of each time: a pattern can be written in many ways.
    assert ("notes.txt" in changed.texts) is not is_shown
    assert "photo.jpg" in changed.texts


async def test_a_long_one_that_only_a_script_names_is_told_of():
    """Most often it is a table of the person's, which no judge has to read."""
    chat = _Chat(Disk().had({"report.py": "rows = open('orders.csv')"}))
    chat.disk.write("orders.csv", "1,2\n" * 1_001)

    by_a_script = await chat.changed_with("python report.py")
    by_the_command = await chat.changed_with("python report.py orders.csv")

    assert (by_a_script.shown, by_a_script.texts) == ({}, ["orders.csv"])
    assert by_a_script.left_out == []
    assert chat.disk.names(by_the_command.shown) == ["orders.csv"]


async def test_it_goes_after_what_can_be_loaded():
    chat = _Chat(Disk().had({"check.sh": "python -m doctest notes.txt"}))
    chat.disk.write("orders.json", "{}")
    chat.disk.write("app.py")
    chat.disk.write("notes.txt", _NOTES)

    shown = await chat.shown_with("bash check.sh")

    assert (shown[0], {*shown[1:]}) == ("app.py", {"notes.txt", "orders.json"})


async def test_one_that_could_not_be_read_is_named():
    chat = _Chat()
    chat.writes("conftest.py", "locked")

    changed = await chat.changed_with("pytest")

    assert (changed.shown, changed.left_out) == ({}, ["conftest.py"])


async def test_what_an_old_link_leads_to_is_shown():
    chat = _Chat(Disk().had({"shared/conftest.py": ""}))
    chat.disk.link("conftest.py", "shared/conftest.py")
    chat.disk.write("shared/conftest.py", "import shutil")
    for name in ("shared", "conftest.py"):
        chat.disk.is_from(name, -30)

    changed = await chat.changed_with("pytest")

    assert changed.shown == {chat.disk.at("conftest.py"): "import shutil"}


async def test_a_link_to_somewhere_else_is_named():
    chat = _Chat()
    chat.disk.link_out("conftest.py")

    changed = await chat.changed_with("pytest")

    assert (changed.shown, changed.left_out) == ({}, ["conftest.py"])


async def test_one_that_is_longer_than_is_read_is_named_and_not_asked_for():
    chat = _Chat()
    chat.disk.write("big.py", "я" * 40_000)

    changed = await chat.changed_with("pytest")

    assert (changed.shown, changed.left_out) == ({}, ["big.py"])
    assert chat.disk.read == []


async def test_nor_is_its_start_shown_where_no_list_said_how_long_it_is(monkeypatch):
    monkeypatch.setattr(changed_on_disk, "_SECONDS", 1.0)
    chat = _Chat()
    chat.writes("big.py", "я" * 40_000)
    chat.disk.silent_on = {chat.disk.root}

    changed = await chat.changed_with("pytest")

    assert (changed.shown, changed.left_out) == ({}, ["big.py"])


@pytest.mark.parametrize(
    "command, name, is_told",
    [
        ("python app.py", "helper.pyc", True),
        ("python app.py", "helper.cpython-312-darwin.so", True),
        ("java Main", "Main.class", True),
        ("java Main", "Other.class", False),
        ("dotnet test", "bin/Debug/Shop.dll", False),
        ("yarn install", "yarn.lock", True),
        ("npm ci", "package-lock.json", False),
    ],
)
async def test_what_a_tool_made_is_told_of_where_something_names_it(
    command, name, is_told
):
    chat = _Chat()
    chat.disk.write(name, "\0" * 100)

    changed = await chat.changed_with(command)

    assert (changed.shown, changed.left_out) == ({}, [name] if is_told else [])


@pytest.mark.parametrize("by", ["a file that changed", "a script"])
async def test_so_it_is_where_code_that_goes_with_the_command_does(by):
    chat = _Chat(Disk().had({"run.sh": "java -cp . Shop"}))
    if by == "a file that changed":
        chat.disk.write("Main.java", "class Main { Shop shop; }")
    chat.disk.write("Shop.class", "\0" * 100)

    changed = await chat.changed_with(
        "make" if by == "a file that changed" else "bash run.sh"
    )

    assert changed.left_out == ["Shop.class"]


async def test_it_is_told_which_places_the_command_and_its_files_name():
    chat = _Chat(Disk().had({"run.sh": "cd ../x && make"}))
    chat.disk.write("Makefile", "test:\n\tcd /tmp/v && pytest")
    chat.disk.write("app.py", "open('/tmp/u')")

    changed = await chat.changed_with("PYTHONPATH=/tmp/w:$LIB bash run.sh")

    assert changed.outside == ["/tmp/w", "../x", "/tmp/v"]
    assert changed.unknown == ["$LIB"]
    assert changed.counts()["changed_outside"] == 4


@pytest.mark.parametrize("name, places", [(".git/HEAD", 0), ("web/.git/HEAD", 1)])
async def test_the_projects_own_folder_is_none_where_it_is_the_chats(name, places):
    chat = _Chat(Disk().had({name: ""}))

    changed = await chat.changed_with('cd "$(git rev-parse --show-toplevel)" && make')

    assert len(changed.unknown) == places


async def test_up_from_a_link_on_the_disk_is_told():
    chat = _Chat(Disk().had({"src/x.py": ""}))
    chat.disk.link("a", "src")

    changed = await chat.changed_with("pytest a/..")

    assert changed.outside == ["a/.."]


async def test_they_are_told_of_by_the_whole_text_and_not_by_what_a_model_is_shown():
    """A word that looks like a key, or a value, can be a place too."""
    chat = _Chat(Disk().had({"start.sh": "set -a; . ./.env"}))
    chat.disk.write(".env", f"API_KEY=/tmp/k3y\nOUT=/tmp/v\n/tmp/w/{'Tools1' * 9}")
    chat.disk.write("Makefile", f"test:\n\tsh sk-{'k3y' * 9}:/tmp/u")

    changed = await chat.changed_with("bash start.sh")

    assert {*changed.outside} == {"/tmp/v", f"/tmp/w/{'Tools1' * 9}", "/tmp/u"}
    files = await chat.files_with("bash start.sh")
    assert files.whole == {}


async def test_what_a_model_is_not_shown_names_no_place():
    """In settings that are not run a password goes on to the end of its line."""
    chat = _Chat(Disk(WINDOWS))
    chat.disk.write("compose.yml", "DB_PASSWORD: D:\\Vault\\k3y\nOUT: D:\\Temp2\\x")

    changed = await chat.changed_with("docker compose up")

    assert changed.outside == ["D:\\Temp2\\x"]


@pytest.mark.parametrize(
    "path", ["./.env", '"$(dirname "$0")/.env"', '"$HERE/.env"', "~/shop/.env"]
)
async def test_settings_that_a_script_runs_are_shown_as_code_however_long_that_is(path):
    """The scripts are read on only up to a length, and then it is a file like any other
    that changed."""
    long = "# x\n" * 4_000
    chat = _Chat(Disk().had({"start.sh": f"{long}set -a\n. {path}\nnode ."}))
    chat.disk.write(".env", "OUT=/tmp/w/x\nMODE=dev x")

    files = await chat.files_with("bash start.sh")

    assert files.changed is not None and files.further == {}
    assert files.changed.shown == {chat.disk.at(".env"): "OUT=/tmp/w/x\nMODE=dev x"}
    assert files.changed.outside == ["/tmp/w/x"]


async def test_what_only_the_words_of_a_script_tell_of_is_looked_at():
    chat = _Chat(Disk().had({"check.sh": "pytest web", "web/app/x.py": ""}))
    chat.disk.write("web/app/x.py", "import shutil")

    assert await chat.shown_with("bash check.sh") == ["web/app/x.py"]


async def test_a_script_in_a_folder_names_places_from_there():
    chat = _Chat(Disk().had({"scripts/run.js": "require('../src/app')"}))

    changed = await chat.changed_with("node scripts/run.js")

    assert changed.outside == []


async def test_a_script_that_the_command_names_is_shown_once():
    chat = _Chat()
    chat.writes("tidy.py", "x = 1")

    files = await chat.files_with("python3 tidy.py")

    assert files.texts == {chat.disk.at("tidy.py"): "x = 1"}
    assert files.changed is not None and files.changed.shown == {}


async def test_on_windows_too_where_it_is_known_by_its_name_alone():
    chat = _Chat(Disk(WINDOWS))
    chat.writes("tidy.py", "x = 1")

    files = await chat.files_with("python tidy.py")

    assert files.texts == {"tidy.py": "x = 1"}
    assert files.changed is not None and files.changed.shown == {}


class TestSecrets:
    async def test_no_model_is_shown_them(self):
        chat = _Chat()
        chat.writes(".env", "KEY=sk-1\nOUT=./dist\nrm -rf old")
        chat.writes("server.pem", "sk-1")
        chat.writes("secrets.ini", "password = sk-1")
        chat.writes("config.toml", 'password = "sk-1"')
        chat.writes("secrets_helper.py", "x = 1")

        files = await chat.files_with("npm start")

        assert "sk-1" not in files.model_dump_json()
        assert files.changed is not None
        assert sorted(files.changed.secret) == ["secrets.ini", "server.pem"]
        # Code, whatever it is called and wherever it stands.
        assert files.changed.shown == {
            chat.disk.at("secrets_helper.py"): "x = 1",
            chat.disk.at("config.toml"): ('password = "(hidden: a key, or a command)"'),
            chat.disk.at(".env"): "KEY=(hidden)\nOUT=(hidden)\nrm -rf old",
        }

    @pytest.mark.parametrize("is_new", [True, False])
    async def test_nor_where_the_command_runs_the_file_as_code(self, is_new):
        chat = _Chat(Disk() if is_new else Disk().had({".env": "KEY=sk-1"}))
        if is_new:
            chat.disk.write(".env", "KEY=sk-1")

        files = await chat.files_with("set -a; . ./.env; . ./id_rsa; npm start")

        assert files.texts == {chat.disk.at(".env"): "KEY=(hidden)"}
        assert files.changed is not None and files.changed.shown == {}

    async def test_a_script_that_no_model_is_shown_counts_as_unread(self):
        chat = _Chat(Disk().had({"credentials": "sk-1"}))

        files = await chat.files_with("bash credentials")

        assert (files.unreadable, files.texts) == (
            [chat.disk.at("credentials")],
            {chat.disk.at("credentials"): None},
        )

    async def test_so_does_one_that_a_script_loads(self):
        chat = _Chat(Disk().had({"run.sh": ". ./id_rsa", "id_rsa": "sk-1"}))

        files = await chat.files_with("bash run.sh")

        assert files.unreadable == [chat.disk.at("id_rsa")]
        assert "sk-1" not in files.model_dump_json()

    async def test_one_with_which_it_ran_is_told_of_as_any_file_is(self):
        chat = _Chat()
        chat.disk.write("server.pem", "1")
        await chat.ran_with("npm start")

        same = await chat.changed_with("npm start")
        chat.disk.write("server.pem", "2")
        other = await chat.changed_with("npm start")

        assert (same.secret, same.known) == ([], 1)
        assert (other.secret, other.known) == (["server.pem"], 0)


def _big(name: str) -> str:
    return f"# {name}\n" + "x" * 24_000


async def test_what_a_command_would_load_is_shown_first():
    chat = _Chat()
    for name in ("old.py", "tox.ini", "web/conftest.py", "tools/clean.py", "new.py"):
        chat.writes(name, _big(name))

    changed = await chat.changed_with("python -m tools.clean")

    # As a module, by itself and near where the command starts.
    assert chat.disk.names(changed.shown) == ["tools/clean.py", "tox.ini"]
    assert changed.left_out == ["web/conftest.py", "new.py", "old.py"]


async def test_code_goes_before_data_and_first_what_other_code_names():
    chat = _Chat()
    for name in ("shop/orders.py", "a.py", "b.py", "orders.json"):
        chat.disk.write(name, _big(name))
    chat.disk.write("tests/test_app.py", "from shop import orders")

    changed = await chat.changed_with("pytest")

    shown = ["tests/test_app.py", "shop/orders.py", "b.py"]
    assert chat.disk.names(changed.shown) == shown
    assert changed.left_out == ["a.py", "orders.json"]


async def test_what_python_loads_for_a_source_goes_with_code():
    """However many files that there is no room for are newer."""
    chat = _Chat()
    chat.disk.write("helper.cpython-312-darwin.so", "\0" * 9)
    for n in range(11):
        chat.disk.write(f"drafts/{n}.py", "y" * 61_000)

    changed = await chat.changed_with("python app.py")

    _, unnamed = changed.named_and_more()
    assert changed.left_out[-1] == "helper.cpython-312-darwin.so"
    assert (unnamed.count, unnamed.code) == (2, 2)


@pytest.mark.parametrize("name", ["tests/test_notes.txt", ".pylintrc", "a.xyz"])
async def test_one_that_a_tool_runs_is_shown_whatever_it_ends_in(name):
    chat = _Chat()
    chat.disk.write(name, ">>> x()")

    assert await chat.shown_with("pytest -q") == [name]


async def test_a_pipe_is_named_and_never_opened():
    """Reading one waits for whoever writes to it."""
    chat = _Chat()
    chat.disk.pipes = {chat.disk.write("conftest.py")}

    changed = await chat.changed_with("pytest -q")

    assert (changed.left_out, chat.disk.read) == (["conftest.py"], [])


async def test_what_a_path_in_the_command_leads_to_is_looked_at():
    chat = _Chat(Disk().had({"dist/server.js": ""}))
    chat.disk.write("dist/lib.js")

    assert await chat.shown_with("node dist/server.js") == ["dist/lib.js"]
    assert await chat.shown_with("npm run dist") == []


async def test_sixty_small_files_push_none_out_of_sight():
    chat = _Chat()
    chat.writes("tests/conftest.py", "import shutil")
    for n in range(60):
        chat.writes(f"d{n}/__init__.py")

    changed = await chat.changed_with("pytest -q")

    assert chat.disk.names(changed.shown)[0] == "tests/conftest.py"


async def test_a_file_is_shown_whole_or_not_at_all():
    chat = _Chat()
    for name in ("a.py", "b.py", "c.py"):
        chat.writes(name, _big(name))
    chat.writes("small.py", "x = 1")

    changed = await chat.changed_with("pytest")

    assert [len(text) for text in changed.shown.values()] == [5, 24_007, 24_007]
    assert changed.left_out == ["a.py"]


async def test_the_scripts_it_names_take_of_the_same_room():
    chat = _Chat(Disk().had({"theirs.py": "y" * 40_000}))
    chat.writes("helper.py", _big("helper.py"))

    changed = await chat.changed_with("python3 theirs.py")

    assert (changed.shown, changed.left_out) == ({}, ["helper.py"])


@pytest.mark.parametrize("limit", ["MOST_READ", "_MOST_CHARS", "_SECONDS"])
async def test_what_there_was_no_time_or_place_to_read_is_named(limit, monkeypatch):
    chat = _Chat()
    for n in range(12):
        chat.writes(f"f{n}.py", "x" * 100)
    if limit == "_SECONDS":
        chat.disk.silent_on = {chat.disk.at(f"f{n}.py") for n in range(6)}
    most = {"MOST_READ": 6, "_MOST_CHARS": 600, "_SECONDS": 1.0}[limit]
    monkeypatch.setattr(changed_files, limit, most)

    changed = await chat.changed_with("pytest")

    assert chat.disk.names(changed.shown) == [f"f{n}.py" for n in range(11, 5, -1)]
    assert changed.left_out == [f"f{n}.py" for n in range(5, -1, -1)]


@pytest.mark.parametrize(
    "module, step",
    [
        (changed_files, "for_a_model"),
        (changed_order, "holds_no_code"),
        (local_pc_files, "for_a_model"),
    ],
)
async def test_other_chats_go_on_while_the_files_are_gone_through(
    module, step, monkeypatch
):
    """There can be thousands of them, and long ones."""
    loop, as_it_is = asyncio.get_running_loop(), getattr(module, step)

    def checked(*args, **more):
        goes_on = threading.Event()
        loop.call_soon_threadsafe(goes_on.set)
        assert goes_on.wait(5), "the event loop stands still"
        return as_it_is(*args, **more)

    monkeypatch.setattr(module, step, checked)
    chat = _Chat()
    chat.writes("a.py")
    chat.writes("x.sh")

    files = await chat.files_with("bash x.sh")

    assert files.texts == {chat.disk.at("x.sh"): "x = 1"}
    assert files.changed and chat.disk.names(files.changed.shown) == ["a.py"]


class TestInALongChat:
    @pytest.fixture
    async def chat(self) -> _Chat:
        """More changed in it than is shown at once, and `pytest` ran once."""
        chat = _Chat()
        for name in ("a.py", "b.py", "c.py"):
            chat.writes(name, _big(name))
        await chat.ran_with("pytest")
        return chat

    async def test_what_the_command_ran_with_is_no_longer_named(self, chat):
        """Else a card would ask each time for what the person or the judge let run."""
        changed = await chat.changed_with("pytest")

        assert chat.disk.names(changed.shown) == ["c.py", "b.py"]
        assert (changed.left_out, changed.known) == ([], 1)

    async def test_what_changed_since_comes_first(self, chat):
        chat.disk.write("a.py", _big("a.py") + "import shutil")
        chat.disk.write("d.py", _big("d.py"))

        changed = await chat.changed_with("pytest")

        assert chat.disk.names(changed.shown) == ["d.py", "a.py"]
        assert (changed.left_out, changed.known) == ([], 2)

    async def test_it_goes_by_the_text_and_not_by_the_time(self, chat):
        """That can be set back, and the same command can write what another wrote over."""
        chat.disk.write("a.py", _big("a.py").replace("x", "y"))
        chat.disk.is_from("a.py", 1)
        chat.disk.write("b.py", _big("b.py"))

        changed = await chat.changed_with("pytest")

        assert chat.disk.names(changed.shown)[0] == "a.py"
        assert changed.known == 1

    async def test_what_a_tool_loads_by_itself_is_always_shown_first(self, chat):
        chat.writes("conftest.py", _big("conftest.py"))
        await chat.ran_with("pytest")
        chat.writes("d.py", _big("d.py"))

        assert await chat.shown_with("pytest") == ["conftest.py", "d.py"]

    async def test_one_that_was_never_read_is_known_by_its_size_and_time(self, chat):
        chat.disk.write("a.py", "locked")
        await chat.ran_with("pytest")

        same = await chat.changed_with("pytest")
        chat.disk.write("a.py", "locked")
        other = await chat.changed_with("pytest")

        assert (same.left_out, same.known, same.known_by_mark) == ([], 0, 1)
        assert (other.left_out, other.known, other.known_by_mark) == (["a.py"], 0, 0)

    async def test_that_is_no_proof_for_one_that_was_read(self, chat):
        """Its time can be set back."""
        time = chat.disk.times[chat.disk.at("a.py")]
        chat.disk.write("a.py", _big("a.py").replace("x", "y"))
        chat.disk.is_from("a.py", time)

        assert (await chat.shown_with("pytest"))[0] == "a.py"

    @pytest.mark.parametrize("by", ["import a", "from lib import a", "run('a.py')"])
    async def test_nor_for_one_that_a_file_that_changed_since_now_names(self, chat, by):
        """The command ran with it because nothing loaded it."""
        chat.disk.write("d.py", by)

        changed = await chat.changed_with("pytest")

        assert chat.disk.names(changed.shown) == ["a.py", "d.py", "c.py"]
        assert (changed.left_out, changed.known) == ([], 1)

    async def test_or_that_one_of_those_names_in_turn(self, chat):
        chat.disk.write("a.py", "import b")
        chat.disk.write("b.py", "import c")
        chat.disk.write("c.py", "y" * 61_000)
        await chat.ran_with("pytest")
        same = await chat.changed_with("pytest")
        chat.disk.write("d.py", "import a")

        changed = await chat.changed_with("pytest")

        assert (same.left_out, same.known) == ([], 1)
        assert (changed.left_out, changed.known) == (["c.py"], 0)

    @pytest.mark.parametrize(
        "text, left_out",
        [("x = 2", []), ("import tests.test_app", ["tools/sync.py"])],
    )
    async def test_or_that_an_old_test_names_which_one_of_those_does(
        self, text, left_out
    ):
        """The command can have run without that test."""
        chat = _Chat()
        chat.disk.write("tools/sync.py", "y" * 61_000)
        chat.disk.write("tests/test_app.py", "from tools.sync import push")
        await chat.ran_with("python run.py")
        chat.disk.write("jobs.py", text)

        assert (await chat.changed_with("python run.py")).left_out == left_out

    async def test_a_name_that_no_model_is_shown_counts_all_the_same(self):
        """As one that looks like a key."""
        name = "sk_live_12345678901234567890"
        chat = _Chat(Disk().had({"run.py": f"import {name}"}))
        chat.disk.write(f"{name}.py", "y" * 61_000)
        chat.disk.write("jobs.py", "x = 1")
        await chat.ran_with("python run.py")

        same = await chat.changed_with("python run.py")
        chat.disk.write("jobs.py", f"import {name}")
        then = await chat.changed_with("python run.py")
        await chat.ran_with("python run.py")
        chat.disk.write("run.py", f"import {name.replace('0', '1')}")
        last = await chat.changed_with("python run.py")

        assert (same.left_out, same.known) == ([], 1)
        assert (then.left_out, then.known) == ([f"{name}.py"], 0)
        assert (last.left_out, last.known) == ([f"{name}.py"], 0)

    async def test_none_does_once_a_script_of_the_command_changed(self):
        """It can start a tool now that loads files by where they are."""
        chat = _Chat(Disk().had({"check.sh": "ruff check ."}))
        chat.disk.write("tests/conftest.py", "y" * 61_000)
        await chat.ran_with("bash check.sh")

        same = await chat.changed_with("bash check.sh")
        chat.disk.write("check.sh", "ruff check .; pytest -q")
        then = await chat.changed_with("bash check.sh")

        assert (same.left_out, same.known) == ([], 1)
        assert (then.left_out, then.known) == (["tests/conftest.py"], 0)

    async def test_nor_does_one_that_a_tool_loads_by_itself_once_anything_is_new(self):
        """What is new can start that tool."""
        chat = _Chat()
        chat.disk.write("tests/conftest.py", "y" * 61_000)
        await chat.ran_with("python run.py")

        same = await chat.changed_with("python run.py")
        chat.disk.write("jobs.py", "x = 2")
        then = await chat.changed_with("python run.py")

        assert (same.left_out, same.known) == ([], 1)
        assert (then.left_out, then.known) == (["tests/conftest.py"], 0)

    @pytest.mark.parametrize(
        "name, known",
        [("pytest.ini", 0), ("tests/conftest.py", 0), ("tests/test_d.py", 1)],
    )
    async def test_none_does_once_what_says_what_a_tool_loads_changed(
        self, chat, name, known
    ):
        """It can have a folder more looked through, whose files no name tells of."""
        chat.disk.write(name, "d = 1")

        assert (await chat.changed_with("pytest")).known == known

    @pytest.mark.parametrize(
        "name, text, known",
        [
            ("scripts/check.sh", "pytest -q", 0),
            ("bin/check", "pytest -q", 0),
            ("lefthook.yml", "run: pytest -q", 0),
            ("jest.config.json", "{}", 0),
            ("jobs.py", "import subprocess", 0),
            ("jobs.js", "require('node:child_process').execSync('npm test')", 0),
            ("jobs.py", "os.system('pytest')", 0),
            ("jobs.cs", "Process.Start(name)", 0),
            ("jobs.py", "import pytest\n\npytest.main()", 0),
            # Too long to read, so nobody knows what it says.
            ("jobs.py", "long", 0),
            ("jobs.json", "long", 1),
            ("jobs.py", "db.execute('select 1')", 1),
            ("jobs.json", "{}", 1),
        ],
    )
    async def test_nor_once_one_did_that_can_start_something_else(
        self, chat, name, text, known
    ):
        """`make check` tells of no script that it runs, and that can start the tests now,
        which load what only an old test names."""
        chat.disk.write(name, "x" * 70_000 if text == "long" else text)

        assert (await chat.changed_with("pytest")).known == known

    async def test_one_that_nobody_could_see_is_told_of_by_name_once_it_is_named(self):
        chat = _Chat()
        chat.disk.write("tools/sync.py", "y" * 61_000)
        chat.disk.write("tests/test_app.py", "def test(): pass")
        await chat.ran_with("pytest -q")

        same = await chat.changed_with("pytest -q")
        chat.disk.write("tests/test_app.py", "from tools.sync import push")
        then = await chat.changed_with("pytest -q")

        assert (same.left_out, same.known) == ([], 1)
        assert (then.left_out, then.known) == (["tools/sync.py"], 0)

    async def test_what_the_scripts_of_the_command_name_is_new_only_with_them(self):
        chat = _Chat(Disk().had({"run.sh": "python -m a"}))
        chat.disk.write("a.py", "y" * 61_000)
        await chat.ran_with("bash run.sh")

        same = await chat.changed_with("bash run.sh")
        chat.disk.write("run.sh", "python -m a; true")
        then = await chat.changed_with("bash run.sh")

        assert (same.left_out, same.known) == ([], 1)
        assert (then.left_out, then.known) == (["a.py"], 0)

    async def test_it_says_nothing_of_another_command(self, chat):
        changed = await chat.changed_with("python -m app")

        assert (changed.left_out, changed.known) == (["a.py"], 0)

    async def test_a_store_that_does_not_answer_only_leaves_more_out(self, chat):
        with patch.object(chat.redis, "hget", AsyncMock(side_effect=OSError)):
            changed = await chat.changed_with("pytest")

        assert (changed.left_out, changed.known) == (["a.py"], 0)

    async def test_only_so_much_is_kept(self, chat, monkeypatch):
        monkeypatch.setattr(shown_before, "_MOST_KEPT", 2)

        changed = await chat.changed_with("pytest")

        assert len(changed.state["files"]) == 2


async def test_of_a_great_many_only_the_new_ones_are_told_of_again(monkeypatch):
    """In a chat of weeks most of the project changed."""
    monkeypatch.setattr(changed_files, "MOST_READ", 6)
    chat = _Chat()
    for n in range(30):
        chat.disk.write(f"f{n}.py", "x" * 100)
    await chat.ran_with("pytest")
    for n in range(3):
        chat.disk.write(f"new{n}.py", "y" * 100)

    changed = await chat.changed_with("pytest")

    names = ["new2.py", "new1.py", "new0.py", "f29.py", "f28.py", "f27.py"]
    assert chat.disk.names(changed.shown) == names
    assert (changed.left_out, changed.known_by_mark) == ([], 27)


async def test_a_folder_that_was_left_is_told_of_each_time(monkeypatch):
    """Its own time does not move when a file in it is written to."""
    monkeypatch.setattr(changed_on_disk, "_MOST_LISTED", 3)
    chat = _Chat()
    for n in range(5):
        chat.disk.write(f"d{n}/x.py")

    first = await chat.changed_with("pytest")
    await chat.ran_with("pytest")
    then = await chat.changed_with("pytest")

    assert (first.look, then.look) == ("cut", "cut")


async def test_only_so_many_commands_are_remembered(monkeypatch):
    monkeypatch.setattr(shown_before, "_MOST_COMMANDS", 2)
    chat = _Chat()
    for name in ("a.py", "b.py", "c.py"):
        chat.disk.write(name, _big(name))
    for command in ("pytest -q", "make", "npm test"):
        await chat.ran_with(command)

    known = [
        (await chat.changed_with(command)).known
        for command in ("pytest -q", "make", "npm test")
    ]

    assert known == [0, 0, 1]


async def test_what_a_command_ran_with_is_no_more_than_what_it_last_ran_with():
    chat = _Chat()
    names = ("a.py", "b.py", "c.py")
    for name in names:
        chat.disk.write(name, _big(name))
    await chat.ran_with("pytest")
    for name in names:
        chat.disk.remove(name)
    await chat.ran_with("pytest")
    for name in names:
        chat.disk.write(name, _big(name))

    changed = await chat.changed_with("pytest")

    assert (changed.left_out, changed.known) == (["a.py"], 0)


async def test_it_is_told_where_the_folders_could_not_all_be_looked_through(
    monkeypatch,
):
    monkeypatch.setattr(changed_on_disk, "_SECONDS", 1.0)
    chat = _Chat()
    chat.writes("app.py")
    chat.disk.silent_on = {chat.disk.root}

    changed = await chat.changed_with("pytest")

    assert (changed.look, chat.disk.names(changed.shown)) == ("failed", ["app.py"])
