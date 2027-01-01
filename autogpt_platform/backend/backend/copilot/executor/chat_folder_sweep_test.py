"""Each executor removes the folders of chats that are gone, and only those.

The database service is a small HTTP server, asked through the real client."""

import json
import logging
import os
import shutil
import threading
import uuid
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from backend.copilot.context import encode_cwd_for_cli
from backend.copilot.tools.sandbox import make_session_path
from backend.copilot.transcript import clear_project_dir
from backend.data.db_manager import DatabaseManager
from backend.util import clients

from . import chat_folder_sweep
from .chat_folder_sweep import remove_folders_of_gone_chats

Answer = Callable[[list[str]], tuple[int, object]]


class DatabaseService:
    """Answers which of the chats it is asked about still exist."""

    def __init__(self) -> None:
        self.chats: set[str] = set()
        self.questions: list[list[str]] = []
        self.answer: Answer = self._existing

    def _existing(self, asked: list[str]) -> tuple[int, object]:
        return 200, [chat_id for chat_id in asked if chat_id in self.chats]


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Iterator[DatabaseService]:
    asked = DatabaseService()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/existing_chat_ids"
            body = self.rfile.read(int(self.headers["Content-Length"]))
            chat_ids = json.loads(body)["chat_ids"]
            asked.questions.append(chat_ids)
            status, answer = asked.answer(chat_ids)
            content = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    monkeypatch.setattr(DatabaseManager, "get_host", lambda: "127.0.0.1")
    monkeypatch.setattr(DatabaseManager, "get_port", lambda: server.server_port)
    clients.get_database_manager_client.clear_cache()
    try:
        yield asked
    finally:
        clients.get_database_manager_client(should_retry=False).close()
        clients.get_database_manager_client.clear_cache()
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture(autouse=True)
def projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    return tmp_path / "projects"


def _folder(projects: Path, chat_id: str) -> Path:
    """The chat's folder, as the CLI leaves it after a turn."""
    folder = projects / encode_cwd_for_cli(make_session_path(chat_id))
    (folder / chat_id / "tool-results").mkdir(parents=True)
    (folder / f"{chat_id}.jsonl").write_text("{}")
    return folder


def _nobody() -> list[str]:
    return []


def test_only_the_folders_of_chats_that_are_gone_go(
    projects: Path, service: DatabaseService
) -> None:
    gone, kept, running = (str(uuid.uuid4()) for _ in range(3))
    service.chats = {kept}
    folders = {chat_id: _folder(projects, chat_id) for chat_id in (gone, kept, running)}
    no_chats = encode_cwd_for_cli(make_session_path("notes"))
    longer_prefix = encode_cwd_for_cli(make_session_path(f"2-copilot-{gone}"))
    not_this_backends = [
        projects / no_chats,
        projects / f"{no_chats}.cleared-out",
        projects / f"{longer_prefix}.cleared-{uuid.uuid4().hex}",
        projects / f"{no_chats}.kept-back",
        projects / f"{longer_prefix}.kept-{uuid.uuid4().hex}",
        # Another backend's chat, one with its own COPILOT_WORKSPACE_PREFIX.
        projects / encode_cwd_for_cli(f"/tmp/worktree2/copilot-{uuid.uuid4()}"),
        projects / f"-home-me-{uuid.uuid4()}",
        projects / "-home-me.cleared-out",
    ]
    for folder in not_this_backends:
        folder.mkdir()

    assert remove_folders_of_gone_chats(lambda: [running]) == 1

    assert [set(question) for question in service.questions] == [set(folders)]
    left = {folders[kept], folders[running], *not_this_backends}
    assert set(projects.iterdir()) == left
    assert (folders[kept] / f"{kept}.jsonl").exists()


def test_many_chats_are_asked_about_in_parts(
    projects: Path, service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat_folder_sweep, "_IDS_PER_QUESTION", 2)
    chat_ids = [str(uuid.uuid4()) for _ in range(5)]
    folders = [_folder(projects, chat_id) for chat_id in chat_ids]
    service.chats = set(chat_ids[1:])

    assert remove_folders_of_gone_chats(_nobody) == 1

    assert [len(question) for question in service.questions] == [2, 2, 1]
    assert [folder.exists() for folder in folders] == [False, True, True, True, True]


def _older_release(_asked: list[str]) -> tuple[int, object]:
    return 404, {"detail": "Not Found"}


def _failing(_asked: list[str]) -> tuple[int, object]:
    return 500, {"type": "OperationalError", "args": ["the database is away"]}


@pytest.mark.parametrize(
    "answer, level",
    [(_older_release, logging.INFO), (_failing, logging.WARNING)],
    ids=["older release", "failing"],
)
def test_without_an_answer_nothing_goes(
    projects: Path,
    service: DatabaseService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    answer: Answer,
    level: int,
) -> None:
    folder = _folder(projects, str(uuid.uuid4()))
    service.answer = answer

    with caplog.at_level(logging.INFO):
        _sweep_times(2, monkeypatch)

    assert folder.exists()
    # One attempt a sweep, and the next sweep comes all the same.
    assert len(service.questions) == 2
    assert max(record.levelno for record in caplog.records) == level


def test_half_an_answer_removes_nothing(
    projects: Path, service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat_folder_sweep, "_IDS_PER_QUESTION", 1)
    folders = [_folder(projects, str(uuid.uuid4())) for _ in range(2)]
    service.answer = lambda asked: (
        (200, []) if len(service.questions) == 1 else _failing(asked)
    )

    _sweep_times(1, monkeypatch)

    assert len(service.questions) == 2
    assert all(folder.exists() for folder in folders)


def test_a_new_chat_with_the_id_keeps_its_folder(
    projects: Path, service: DatabaseService
) -> None:
    """Made after the answer was given: its turn runs, or has just ended, in a
    folder of its own or in the old one."""
    ended, running, added_to = (str(uuid.uuid4()) for _ in range(3))
    folders = [_folder(projects, chat_id) for chat_id in (ended, running, added_to)]
    turns: list[str] = []

    def the_ids_are_used_again(_asked: list[str]) -> tuple[int, object]:
        clear_project_dir(folders[0].name, "for a new chat")
        _folder(projects, ended)
        turns.append(running)
        (folders[2] / "new").touch()
        # Where the clock is coarse, the time may not have moved on by itself.
        os.utime(folders[2], ns=(0, folders[2].stat().st_mtime_ns + 1_000_000_000))
        return 200, []

    service.answer = the_ids_are_used_again

    assert remove_folders_of_gone_chats(lambda: turns) == 0
    assert all(folder.exists() for folder in folders)


def test_a_folder_made_right_before_the_rename_is_put_back(
    projects: Path, service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    reused, gone = str(uuid.uuid4()), str(uuid.uuid4())
    folders = {chat_id: _folder(projects, chat_id) for chat_id in (reused, gone)}

    def renamed_too_late(name: str, whose: str) -> str | None:
        if name == folders[reused].name:
            clear_project_dir(name, "for a new chat")
            (_folder(projects, reused) / "new").touch()
        return clear_project_dir(name, whose)

    monkeypatch.setattr(chat_folder_sweep, "clear_project_dir", renamed_too_late)

    assert remove_folders_of_gone_chats(_nobody) == 1
    assert (folders[reused] / "new").exists()
    assert not folders[gone].exists()


def test_a_folder_that_cant_be_put_back_stays_and_the_sweep_goes_on(
    projects: Path, service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new chat made a folder before the rename and another one after it."""
    reused, *gone = (str(uuid.uuid4()) for _ in range(4))
    folders = {chat_id: _folder(projects, chat_id) for chat_id in (reused, *gone)}

    def renamed_in_between(name: str, whose: str) -> str | None:
        if name != folders[reused].name:
            return clear_project_dir(name, whose)
        clear_project_dir(name, "for a new chat")
        (_folder(projects, reused) / "first").touch()
        cleared = clear_project_dir(name, whose)
        (_folder(projects, reused) / "second").touch()
        return cleared

    with monkeypatch.context() as racing:
        racing.setattr(chat_folder_sweep, "clear_project_dir", renamed_in_between)
        assert remove_folders_of_gone_chats(_nobody) == len(gone)

    service.chats = {reused}
    assert remove_folders_of_gone_chats(_nobody) == 0
    assert (folders[reused] / "second").exists()
    (aside,) = set(projects.iterdir()) - {folders[reused]}
    assert (aside / "first").exists()

    # Once the chat is gone too, both go.
    service.chats = set()
    assert remove_folders_of_gone_chats(_nobody) == 2
    assert list(projects.iterdir()) == []


@pytest.mark.parametrize("why", ["chat exists", "turn running", "no answer"])
def test_a_folder_set_aside_stays_like_any_other(
    projects: Path,
    service: DatabaseService,
    monkeypatch: pytest.MonkeyPatch,
    why: str,
) -> None:
    """Also when it is all that is left of its chat here."""
    chat_id = str(uuid.uuid4())
    aside = _set_aside(_folder(projects, chat_id))
    if why == "chat exists":
        service.chats = {chat_id}
    if why == "no answer":
        service.answer = _failing

    running = [chat_id] if why == "turn running" else []

    _sweep_times(1, monkeypatch, lambda: running)

    assert service.questions == [[chat_id]]
    assert (aside / f"{chat_id}.jsonl").exists()


def _set_aside(folder: Path) -> Path:
    return folder.rename(f"{folder}.kept-{uuid.uuid4().hex}")


def test_a_folder_that_cant_be_deleted_isnt_counted(
    projects: Path, service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _folder(projects, str(uuid.uuid4()))
    with monkeypatch.context() as failing:
        failing.setattr(shutil, "rmtree", lambda path, ignore_errors: None)
        assert remove_folders_of_gone_chats(_nobody) == 0
    assert not folder.exists()

    # The next sweep tries it again.
    remove_folders_of_gone_chats(_nobody)
    assert list(projects.iterdir()) == []


def test_renamed_leftovers_go_without_asking(
    projects: Path, service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_id = str(uuid.uuid4())
    left = clear_project_dir(_folder(projects, chat_id).name, "for a new chat")
    folder = _folder(projects, chat_id)
    service.answer = _failing

    _sweep_times(1, monkeypatch)

    assert left and not Path(left).exists()
    assert folder.exists()


def test_an_executor_without_folders_asks_nothing(service: DatabaseService) -> None:
    assert remove_folders_of_gone_chats(_nobody) == 0
    assert service.questions == []


def test_the_first_sweep_waits_a_random_while(
    service: DatabaseService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat_folder_sweep, "uniform", lambda low, high: (low, high))
    waits = _sweep_times(2, monkeypatch)
    assert waits == [(0, 300), 300, 300]


class _Enough(BaseException):
    pass


def _sweep_times(
    times: int,
    monkeypatch: pytest.MonkeyPatch,
    running_chats: Callable[[], list[str]] = _nobody,
) -> list[object]:
    """Runs the loop for *times* sweeps. Returns what it waited for."""
    waits: list[object] = []

    def wait(seconds: object) -> None:
        waits.append(seconds)
        if len(waits) > times:
            raise _Enough

    monkeypatch.setattr(chat_folder_sweep, "sleep", wait)
    with pytest.raises(_Enough):
        chat_folder_sweep._sweep_regularly(running_chats)
    return waits
