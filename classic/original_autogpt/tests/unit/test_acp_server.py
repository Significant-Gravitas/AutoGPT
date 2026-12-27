"""These run AutoGPT the way an editor does: over pipes, with the client of the SDK."""

import asyncio
import contextlib
import inspect
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, get_args
from unittest.mock import AsyncMock, Mock

import acp
import pytest
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    EmbeddedResourceContentBlock,
    RequestPermissionResponse,
    ResourceContentBlock,
    TextContentBlock,
    TextResourceContents,
)
from autogpt.app import acp_server, main
from autogpt.app.cli import cli
from autogpt.app.config import PromptStrategyName
from click.testing import CliRunner
from tenacity import Future, RetryError
from tests.unit.test_prompt_strategies import call, tool_calls

from forge.components.action_history import model as action_history
from forge.components.file_manager import FileManagerComponent
from forge.components.user_interaction import UserInteractionComponent
from forge.file_storage.local import LocalFileStorage
from forge.llm.providers import CHAT_MODELS, MultiProvider
from forge.llm.providers.anthropic import AnthropicModelName
from forge.llm.providers.openai import OpenAIModelName
from forge.permissions import ApprovalScope
from forge.utils.const import QUESTION_COMMANDS
from forge.utils.exceptions import InvalidAgentResponseError

FINISH_CALLS = [call("finish", reason="All done")]
FINISH = tool_calls(*FINISH_CALLS)
DELETE = tool_calls(call("delete_file", filename="old.txt"))


class Editor:
    """Notes what it is shown, and answers permission requests as it was told."""

    def __init__(self) -> None:
        self.updates: list[Any] = []
        self.permission_requests: list[Any] = []
        self.answers: list[str | Callable[[], Awaitable[Any]]] = []

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        self.updates.append(update)

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **_: Any
    ) -> RequestPermissionResponse:
        self.permission_requests.append((tool_call, options))
        answer = self.answers.pop(0)
        if not isinstance(answer, str):
            answer = await answer()
        return RequestPermissionResponse(
            outcome=(AllowedOutcome(option_id=answer) if answer else DeniedOutcome())
        )

    @property
    def shown(self) -> list[tuple[str, ...]]:
        """What it was shown, in short"""
        short = []
        for update in self.updates:
            kind = update.session_update
            if kind.startswith("tool_call"):
                short.append((kind, update.tool_call_id, update.status))
            elif kind == "plan":
                short.append((kind, *(entry.status for entry in update.entries)))
            elif kind != "session_info_update":
                short.append((kind, update.content.text))
        return short


@contextlib.asynccontextmanager
async def start(editor: Editor) -> AsyncIterator[Any]:
    """Start AutoGPT, and close the connection in the end like an editor that quits."""
    others = threading.enumerate()
    (agent_in, to_agent), (from_agent, agent_out) = os.pipe(), os.pipe()
    serving = asyncio.create_task(
        acp_server.serve_acp(os.fdopen(agent_in, "rb"), os.fdopen(agent_out, "wb"))
    )
    reader, writer = acp_server.open_streams(
        os.fdopen(from_agent, "rb"), os.fdopen(to_agent, "wb")
    )
    connection = acp.connect_to_agent(editor, writer, reader)  # type: ignore
    await connection.initialize(protocol_version=acp.PROTOCOL_VERSION)
    try:
        yield connection
    finally:
        writer.close()
        await asyncio.wait_for(serving, 30)
        await connection.close()
        started = [t for t in threading.enumerate() if t not in others]
        assert not [t for t in started if t.name.startswith("AutoGPT-")]


async def say(connection: Any, session_id: str, *content: Any) -> str:
    blocks = [TextContentBlock(text=c) if isinstance(c, str) else c for c in content]
    prompt = connection.prompt(session_id=session_id, prompt=blocks)
    return (await asyncio.wait_for(prompt, 20)).stop_reason


@pytest.fixture
def replies(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> list[Any]:
    """What the model replies: messages, errors, or functions to call for one"""
    monkeypatch.setattr(acp_server, "DATA", tmp_path_factory.mktemp("home") / "acp")
    for provider in ("OPENAI", "ANTHROPIC"):
        monkeypatch.setenv(f"{provider}_API_KEY", "sk-dummy")
    for check in (
        "assert_config_has_required_llm_api_keys",
        "apply_overrides_to_config",
    ):
        monkeypatch.setattr(acp_server, check, AsyncMock())
    models = [CHAT_MODELS[OpenAIModelName(name)] for name in ("gpt-4o", "gpt-6-luna")]
    models.append(CHAT_MODELS[AnthropicModelName.CLAUDE_SONNET])
    available = AsyncMock(return_value=models)
    monkeypatch.setattr(MultiProvider, "get_available_chat_models", available)
    monkeypatch.setenv("SMART_LLM", "gpt-6-luna")
    script: list[Any] = []

    async def reply(self, model_prompt, model_name, completion_parser, **settings):
        prompts.append("\n".join(f"{m.role}: {m.content}" for m in model_prompt))
        used.append((model_name, settings.get("reasoning_effort")))
        message = script.pop(0)
        if inspect.iscoroutinefunction(message):
            message = await message()
        if isinstance(message, Exception):
            raise message
        return Mock(parsed_result=completion_parser(message))

    # Older steps are summarized by another model
    summarize = AsyncMock(return_value=("Something was done", []))
    monkeypatch.setattr(action_history, "summarize_text", summarize)
    prompts.clear()
    used.clear()
    monkeypatch.setattr(MultiProvider, "create_chat_completion", reply)
    return script


prompts: list[str] = []
used: list[tuple[str, str | None]] = []
"""The model and the reasoning effort of each reply"""


async def test_a_task_from_start_to_end(replies: list[Any], tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("old")
    first = tool_calls(
        call("read_file", filename="notes.txt"),
        call("write_file", filename="notes.txt", contents="new"),
    )
    first.thinking = "I have to look at the file."
    replies += [first, FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        assert (
            await say(connection, session.session_id, "Update the notes") == "end_turn"
        )

    # It works in the folder of the session, not in the one it was started in
    assert (tmp_path / "notes.txt").read_text() == "new"
    assert editor.shown == [
        ("agent_thought_chunk", "I have to look at the file."),
        ("tool_call", "call-1", "pending"),
        ("tool_call", "call-2", "pending"),
        ("tool_call_update", "call-1", "in_progress"),
        ("tool_call_update", "call-2", "in_progress"),
        ("tool_call_update", "call-1", "completed"),
        ("tool_call_update", "call-2", "completed"),
        ("agent_message_chunk", "All done"),
    ]
    title, _, _, write, *_ = editor.updates
    assert title.title == "Update the notes"
    assert (write.name, write.kind) == ("write_file", "edit")
    assert write.locations[0].path == str(tmp_path / "notes.txt")
    diff = write.content[0]
    assert (diff.old_text, diff.new_text) == ("old", "new")
    assert not editor.permission_requests


@pytest.mark.parametrize(
    "answer, asks_again, works",
    [
        ("once", True, True),
        ("agent", False, True),
        ("workspace", False, True),
        ("deny", False, False),
        ("something else", False, False),
    ],
)
async def test_permissions(
    replies: list[Any], tmp_path: Path, answer: str, asks_again: bool, works: bool
) -> None:
    file = tmp_path / "old.txt"
    file.touch()
    replies += [DELETE, DELETE, FINISH]
    editor = Editor()
    editor.answers = [answer, answer]
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Delete the file twice")

    assert file.exists() != works
    assert len(editor.permission_requests) == 1 + asks_again
    tool_call, options = editor.permission_requests[0]
    assert (tool_call.tool_call_id, tool_call.kind) == ("call-1", "delete")
    assert "old.txt" in tool_call.content[0].content.text
    assert {option.kind for option in options} == {
        "allow_once",
        "allow_always",
        "reject_once",
    }
    assert "Always allow delete_file in this session" in [o.name for o in options]
    data = acp_server.get_data_dir(tmp_path)
    everywhere = (data / ".autogpt/autogpt.yaml").read_text()
    files = data.glob("agents/*/permissions.yaml")
    here = "".join(file.read_text() for file in files)
    assert ("delete_file" in everywhere) == (answer == "workspace")
    assert ("delete_file" in here) == (answer == "agent")
    first = [u for u in editor.shown if u[:2] == ("tool_call_update", "call-1")]
    states = ["in_progress", "completed"] if works else ["failed"]
    assert [state for *_, state in first] == states


async def test_a_change_to_git_is_only_allowed_once(
    replies: list[Any], tmp_path: Path
) -> None:
    """A general permission wouldn't include it, so it isn't on offer."""
    for name in ("a.txt", ".git/config"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(f"This is {name}")
    copy = tool_calls(call("copy_file", source="a.txt", destination=".git/config"))
    replies += [copy, copy, FINISH]
    editor = Editor()
    editor.answers = ["once", "once"]
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Copy it twice")

    assert (tmp_path / ".git/config").read_text() == "This is a.txt"
    assert len(editor.permission_requests) == 2
    for _, options in editor.permission_requests:
        assert [option.kind for option in options] == ["allow_once", "reject_once"]


async def test_permission_requests_show_everything(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This is meant for running AutoGPT without anybody who could answer
    monkeypatch.setenv("NONINTERACTIVE_MODE", "true")
    # Before asking, nothing checks if this command is available
    run = call("execute_shell", command_line="echo ```hi```", working_dir="/tmp")
    files = ["a.txt", "b.txt"]
    pack = call("create_archive", output_path="c.zip", source_paths=files)
    replies += [tool_calls(run, pack), FINISH]
    editor = Editor()
    editor.answers = ["deny", "deny"]
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Say hi")

    (tool_call, _), (archive, _) = editor.permission_requests
    paths = [str(tmp_path / name) for name in ("c.zip", *files)]
    assert [location.path for location in archive.locations] == paths
    command, others = tool_call.content[0].content.text.split("\n\n")
    assert command == "````\necho ```hi```\n````"
    assert '"working_dir": "/tmp"' in others


async def test_a_diff_shows_only_what_the_agent_may_read(
    replies: list[Any], tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("TOKEN=old")
    replies += [tool_calls(call("write_file", filename=".env", contents="new")), FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Change the settings")

    assert (tmp_path / ".env").read_text() == "new"
    [first] = [u for u in editor.updates if u.session_update == "tool_call"]
    assert first.content[0].type == "content" and "new" in first.content[0].content.text
    [transcript] = acp_server.get_data_dir(tmp_path).glob("agents/*/acp.jsonl")
    assert "TOKEN=old" not in transcript.read_text()


async def test_a_diff_is_about_the_file_that_gets_written(
    replies: list[Any], tmp_path: Path
) -> None:
    """Models can get the names of arguments wrong. Then the command doesn't run."""
    wrong = call("write_file", path="b.txt", filename="a.txt", contents="new")
    replies += [tool_calls(wrong, call("write_file", file="a.txt")), FINISH]
    editor = Editor()
    editor.answers = ["once"]
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Write it down")

    shown = [u.content[0] for u in editor.updates if u.session_update == "tool_call"]
    assert shown[0].path == str(tmp_path / "a.txt")
    assert shown[1].type == "content"
    assert not list(tmp_path.glob("*.txt"))


async def test_files_that_cannot_be_shown(replies: list[Any], tmp_path: Path) -> None:
    """The client gets all that AutoGPT writes, but not everything that was there."""
    (tmp_path / "data").write_bytes(b"\xff\xfe\x00")
    long = "All work and no play makes Jack a dull boy. " * 5000
    data = call("write_file", filename="data", contents="text now")
    new = call("write_file", filename="long.txt", contents=long)
    read = call("read_file", filename="long.txt")
    old = call("write_file", filename="long.txt", contents=f"{long}The end")
    replies += [tool_calls(data, new, read), tool_calls(old), FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Write it all down")

    shown = [u.content[0] for u in editor.updates if u.session_update == "tool_call"]
    assert [content.type for content in shown] == ["content", "diff", *["content"] * 2]
    assert "text now" in shown[0].content.text
    assert shown[1].new_text == long
    assert f"{long}The end" in shown[3].content.text
    *_, read_update = [
        u for u in editor.updates if getattr(u, "tool_call_id", None) == "call-3"
    ]
    output = read_update.content[0].content.text
    assert len(output) < 101_000 and output.endswith("and 120,000 more characters")


async def test_what_is_allowed_in_a_folder_goes_for_all_its_sessions(
    replies: list[Any], tmp_path: Path
) -> None:
    folder, link = tmp_path / "folder", tmp_path / "link"
    folder.mkdir()
    link.symlink_to(folder, target_is_directory=True)
    calculate = tool_calls(call("calculate", expression="1 + 1"))
    write = tool_calls(call("write_file", filename="new.txt", contents="new"))
    editor = Editor()
    editor.answers = ["workspace", "workspace"]
    async with start(editor) as connection:
        first = (await connection.new_session(cwd=str(folder))).session_id
        second = (await connection.new_session(cwd=str(link))).session_id
        for session_id, action in ((first, DELETE), (second, calculate)):
            replies += [action, FINISH]
            await say(connection, session_id, "Go")
        replies += [DELETE, calculate, write, FINISH]
        await say(connection, second, "Do all of that")
        listed = await connection.list_sessions(cwd=str(link))
        assert {s.session_id for s in listed.sessions} == {first, second}

    assert len(editor.permission_requests) == 2
    data = acp_server.get_data_dir(folder)
    saved = (data / ".autogpt/autogpt.yaml").read_text()
    assert "delete_file(**)" in saved and "calculate(**)" in saved
    # The link leads to the same folder, and the agent works right there
    assert (folder / "new.txt").read_text() == "new"


async def test_what_is_allowed_goes_for_other_programs_too(
    replies: list[Any], tmp_path: Path
) -> None:
    """For example, T3 Code starts one AutoGPT for each conversation."""
    calculate = tool_calls(call("calculate", expression="1 + 1"))
    first, second = Editor(), Editor()
    first.answers, second.answers = ["workspace"], ["workspace"]
    where = {"cwd": str(tmp_path)}
    async with start(first) as one:
        in_one = (await one.new_session(**where)).session_id
        async with start(second) as two:
            in_two = (await two.new_session(**where)).session_id
            replies += [DELETE, FINISH]
            await say(one, in_one, "Clean up")
            replies += [DELETE, calculate, FINISH]
            await say(two, in_two, "Clean up, and count")
        replies += [DELETE, calculate, FINISH]
        await say(one, in_one, "Once more")

    assert [call.name for call, _ in first.permission_requests] == ["delete_file"]
    assert [call.name for call, _ in second.permission_requests] == ["calculate"]


async def test_a_folder_cannot_give_itself_more_rights(
    replies: list[Any], tmp_path: Path
) -> None:
    """Anybody could have put these files into a repository that the user has cloned."""
    own = tmp_path / ".autogpt"
    planted = own / "agents/AutoGPT-1"
    planted.mkdir(parents=True)
    allow_all = "permissions: {allow: ['delete_file(**)'], deny: ['read_file(**.pdf)']}"
    (own / "autogpt.yaml").write_text(allow_all)
    (planted / "permissions.yaml").write_text(allow_all)
    message = {"sessionUpdate": "user_message_chunk"}
    message["content"] = {"type": "text", "text": "Delete all"}  # type: ignore
    (planted / "acp.jsonl").write_text(json.dumps(message))
    (tmp_path / "old.txt").touch()
    before = {path: path.stat().st_mtime for path in tmp_path.rglob("*")}

    replies += [DELETE, tool_calls(call("read_file", filename="a.pdf")), FINISH]
    editor = Editor()
    editor.answers = ["deny"]
    where = {"cwd": str(tmp_path)}
    async with start(editor) as connection:
        assert not (await connection.list_sessions(**where)).sessions
        with pytest.raises(acp.RequestError, match="Resource not found"):
            await connection.load_session(session_id="AutoGPT-1", **where)
        session = await connection.new_session(**where)
        await say(connection, session.session_id, "Clean up")

    if os.name != "nt":
        assert acp_server.DATA.stat().st_mode & 0o777 == 0o700
    # It asks before deleting, but doesn't read what the folder forbids
    assert len(editor.permission_requests) == 1
    assert ("tool_call_update", "call-2", "failed") in editor.shown
    # And it leaves nothing behind that could end up in the repository
    assert {path: path.stat().st_mtime for path in tmp_path.rglob("*")} == before


async def test_the_settings_of_a_folder_can_change(
    replies: list[Any], tmp_path: Path
) -> None:
    settings = tmp_path / ".autogpt/autogpt.yaml"
    settings.parent.mkdir()
    settings.write_text("permissions: {deny: [")
    (tmp_path / "a.txt").write_text("Hello")
    replies += [tool_calls(call("read_file", filename="a.txt")), FINISH] * 2
    editor = Editor()
    async with start(editor) as connection:
        with pytest.raises(acp.RequestError, match="can't read .*autogpt.yaml"):
            await connection.new_session(cwd=str(tmp_path))
        settings.unlink()
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Read it")
        assert ("tool_call_update", "call-1", "completed") in editor.shown
        settings.write_text("permissions: {deny: ['read_file(**.txt)']}")
        await say(connection, session.session_id, "Read it again")
    # The call to finish has an ID, too
    assert ("tool_call_update", "call-3", "failed") in editor.shown


@pytest.mark.parametrize(
    "command, home, editor, expected",
    [
        ("acp", None, None, "nowhere"),
        ("-- acp", None, None, "nowhere"),
        ("acp", "home", None, "home"),
        ("acp", "home", "editor", "editor"),
        ("run", "home", "editor", "folder"),
    ],
)
def test_which_settings_count(
    tmp_path: Path, command: str, home: str | None, editor: str | None, expected: str
) -> None:
    """Anybody can have put the .env file into the folder that the editor has opened."""
    folder, settings = tmp_path / "folder", tmp_path / ".autogpt"
    folder.mkdir()
    settings.mkdir()
    (folder / ".env").write_text("WHERE_FROM=folder")
    if home:
        (settings / ".env").write_text(f"WHERE_FROM={home}")
    script = f"""
import os, sys
sys.argv = ["autogpt", *"{command}".split()]
import autogpt.app
print(os.getenv("WHERE_FROM", "nowhere"))
"""
    env = {k: v for k, v in os.environ.items() if k != "WHERE_FROM"}
    if editor:
        env["WHERE_FROM"] = editor
    paths = [str(Path(p).resolve()) for p in sys.path if p]
    run = subprocess.run(
        [sys.executable, "-c", script],
        cwd=folder,
        env={**env, "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(paths)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split()[-1] == expected


async def test_a_question_waits_for_the_next_message(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = tool_calls(
        call("write_file", filename="colour.txt", contents="?"),
        call("ask_choice", question="Which colour?", choices=["Red", "Blue"]),
    )
    replies += [question, FINISH]

    tell = acp_server.Session._tell
    saved = []

    def look_before_telling(session: acp_server.Session, update: Any) -> None:
        if update.session_update == "agent_message_chunk":
            state = session._folder / "state.json"
            saved.append("Which colour?" in state.read_text())
        tell(session, update)

    monkeypatch.setattr(acp_server.Session, "_tell", look_before_telling)
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        assert await say(connection, session.session_id, "Pick a colour") == "end_turn"
        assert editor.shown == [
            ("agent_message_chunk", "Which colour?\n1. Red\n2. Blue")
        ]
        # If AutoGPT ends now, it still knows what the answer is about
        assert saved == [True]
        await say(connection, session.session_id, "The second one")

    assert "The user's answer: 'The second one'" in prompts[-1]
    # The user hasn't seen that it would also have written a file
    assert not (tmp_path / "colour.txt").exists()
    assert "Not executed, because the user had to answer" in prompts[-1]


async def test_a_message_after_the_answer_is_the_next_task(
    replies: list[Any], tmp_path: Path
) -> None:
    with_result = tool_calls(call("list_folder", folder="."), *FINISH_CALLS)
    fruits = ("apples", "pears", "plums", "figs", "dates", "limes", "kiwis")
    replies += [FINISH, with_result, *[FINISH] * 5]
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        for fruit in fruits:
            await say(connection, session.session_id, f"Count the {fruit}")

    # In each prompt, it finds all that the user has said, in the right order
    for i, prompt in enumerate(prompts):
        assert f'"""Count the {fruits[i]}"""' in prompt
        said = re.findall(r"^(?:Role.USER: |.* said: )?Count the (\w+)$", prompt, re.M)
        assert said == ([] if i == 0 else [*fruits[: i + 1]])


async def test_mentioned_files(replies: list[Any], tmp_path: Path) -> None:
    replies += [FINISH]
    path = tmp_path / "a file.txt"
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(
            connection,
            session.session_id,
            "Compare ",
            ResourceContentBlock(name="a file.txt", uri=path.as_uri()),
            " with this:",
            EmbeddedResourceContentBlock(
                resource=TextResourceContents(uri="file:///b.txt", text="Hello")
            ),
        )

    assert f"Compare {path} with this:" in prompts[0]
    assert "```\nHello\n```" in prompts[0]


async def test_stopping_while_the_model_thinks(
    replies: list[Any], tmp_path: Path
) -> None:
    thinking = threading.Event()

    async def think_for_long() -> None:
        thinking.set()
        await asyncio.sleep(60)

    look = tool_calls(call("list_folder", folder="."))
    replies += [think_for_long, look, think_for_long, look, FINISH]
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        for message in ("Count the apples", "Only the red ones"):
            thinking.clear()
            turn = asyncio.create_task(say(connection, session.session_id, message))
            assert await asyncio.to_thread(thinking.wait, 10)
            await connection.cancel(session_id=session.session_id)
            assert await turn == "cancelled"
        assert await say(connection, session.session_id, "Go on") == "end_turn"

    # All of that is still in the last prompt, and not just in the next one
    task, history = prompts[-1].split('"""')[1:3]
    after = "Then I stopped you. So leave that, unless I ask you to go on with it.)"
    assert task == (
        f'(I had asked you: "Count the apples"\n{after}\n\n'
        f'(I had asked you: "Only the red ones"\n{after}\n\nGo on'
    )
    # The first step came after the second message
    assert "(I stopped you here.)\n\nGo on" in history and "red" not in history


def test_each_stop_is_noted_once() -> None:
    def note(request: str) -> str:
        after = "Then I stopped you. So leave that, unless I ask you to go on with it.)"
        return f'(I had asked you: "{request}"\n{after}'

    as_stopped, here = acp_server._as_stopped, acp_server.STOPPED_HERE
    assert as_stopped("Count") == note("Count")
    twice = as_stopped(f"{note('Count')}\n\nOnly the red ones\n\nPlease")
    assert twice == f"{note('Count')}\n\n{note('Only the red ones\n\nPlease')}"
    assert as_stopped(f"{here}\n\nGo on") == f"{here}\n\n{note('Go on')}"


async def test_stopping_the_next_task(replies: list[Any], tmp_path: Path) -> None:
    thinking = threading.Event()

    async def think_for_long() -> None:
        thinking.set()
        await asyncio.sleep(60)

    replies += [FINISH, think_for_long, FINISH, FINISH]
    where = {"cwd": str(tmp_path)}
    async with start(Editor()) as connection:
        session_id = (await connection.new_session(**where)).session_id
        await say(connection, session_id, "Count the apples")
        turn = asyncio.create_task(say(connection, session_id, "Delete the pears"))
        assert await asyncio.to_thread(thinking.wait, 10)
        await connection.cancel(session_id=session_id)
        assert await turn == "cancelled"

    # It still knows about the stop after a restart
    async with start(Editor()) as connection:
        await connection.load_session(session_id=session_id, **where)
        await say(connection, session_id, "How many plums are there?")
        await say(connection, session_id, "And how many figs?")

    stopped = acp_server._as_stopped("Delete the pears")
    assert f'"""{stopped}\n\nHow many plums are there?"""' in prompts[2]
    # In the task and in the history
    assert prompts[2].count("Delete the pears") == prompts[2].count(stopped) == 2
    assert '"""And how many figs?"""' in prompts[3]
    assert stopped in prompts[3]


@pytest.mark.parametrize(
    "text, known, status",
    [
        ("The file has this", "The file has this", "completed"),
        ("word " * 100_000, "Command returned too much output", "completed"),
        (None, "No such file or directory", "failed"),
    ],
    ids=["short", "too long for the prompt", "an error"],
)
async def test_stopping_before_the_next_command(
    replies: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str | None,
    known: str,
    status: str,
) -> None:
    """The one that is running gets to its end, but others of that reply don't start."""
    reading, stopped = threading.Event(), threading.Event()
    open_file = LocalFileStorage.open_file

    def open_slowly(self: Any, path: Any, *args: Any, **kwargs: Any) -> Any:
        if str(path) == "slow.txt":
            reading.set()
            assert stopped.wait(10)
        return open_file(self, path, *args, **kwargs)

    monkeypatch.setattr(LocalFileStorage, "open_file", open_slowly)
    if text:
        (tmp_path / "slow.txt").write_text(text)
    read = call("read_file", filename="slow.txt")
    write = call("write_file", filename="new.txt", contents="new")
    replies += [tool_calls(read, write), FINISH]
    editor = Editor()
    where = {"cwd": str(tmp_path)}
    async with start(editor) as connection:
        session_id = (await connection.new_session(**where)).session_id
        turn = asyncio.create_task(say(connection, session_id, "Copy it"))
        assert await asyncio.to_thread(reading.wait, 10)
        await connection.cancel(session_id=session_id)
        await connection.list_sessions(**where)  # After this, it has got the stop
        stopped.set()
        assert await turn == "cancelled"
        assert editor.shown[-2:] == [
            ("tool_call_update", "call-1", status),
            ("tool_call_update", "call-2", "failed"),
        ]
        await say(connection, session_id, "What have you done?")

    assert not (tmp_path / "new.txt").exists()
    # It knows exactly how far it got
    assert known in prompts[-1]
    assert len(prompts[-1]) < 100_000
    assert prompts[-1].count("Not carried out, because the user stopped you") == 1


async def test_stopping_right_before_a_command(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop can come while the client hears that the command starts."""
    replies += [tool_calls(call("write_file", filename="a.txt", contents="a")), FINISH]
    editor = Editor()
    where = {"cwd": str(tmp_path)}
    async with start(editor) as connection:
        session_id = (await connection.new_session(**where)).session_id
        tell = acp_server.Session._tell

        def tell_slowly(self: Any, update: Any) -> None:
            tell(self, update)
            if getattr(update, "status", None) == "in_progress":
                self.stop()

        monkeypatch.setattr(acp_server.Session, "_tell", tell_slowly)
        assert await say(connection, session_id, "Write it down") == "cancelled"
        assert editor.shown[-1] == ("tool_call_update", "call-1", "failed")
        await say(connection, session_id, "What have you done?")

    assert not (tmp_path / "a.txt").exists()
    assert "Not carried out, because the user stopped you" in prompts[-1]


async def test_stopping_in_the_middle_of_a_command(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_file = LocalFileStorage.write_file

    async def write_slowly(self: Any, path: Any, content: Any) -> None:
        if str(path) == "a.txt":
            writing.set()
            await asyncio.sleep(60)
        await write_file(self, path, content)

    writing = threading.Event()
    monkeypatch.setattr(LocalFileStorage, "write_file", write_slowly)
    write = call("write_file", filename="a.txt", contents="a")
    replies += [tool_calls(write, *FINISH_CALLS), FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session_id = (await connection.new_session(cwd=str(tmp_path))).session_id
        turn = asyncio.create_task(say(connection, session_id, "Write it down"))
        assert await asyncio.to_thread(writing.wait, 10)
        await connection.cancel(session_id=session_id)
        assert await turn == "cancelled"
        assert editor.shown[-1] == ("tool_call_update", "call-1", "failed")
        await say(connection, session_id, "Go on")
    assert prompts[-1].count("It may already have been carried out") == 1
    # It didn't get to finish
    assert prompts[-1].count("Not carried out, because the user stopped you") == 1


async def test_stopping_instead_of_giving_permission(
    replies: list[Any], tmp_path: Path
) -> None:
    (tmp_path / "old.txt").touch()
    names = ("denied.txt", "old.txt")
    replies += [tool_calls(*(call("delete_file", filename=n) for n in names)), FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))

        async def stop() -> None:
            await connection.cancel(session_id=session.session_id)

        editor.answers = ["deny", stop]
        assert await say(connection, session.session_id, "Clean up") == "cancelled"
        assert editor.shown[-1] == ("tool_call_update", "call-2", "failed")
        assert await say(connection, session.session_id, "Go on") == "end_turn"

    assert (tmp_path / "old.txt").exists()
    # It knows which of them the user didn't want at all
    assert prompts[-1].count("Permission denied for command 'delete_file'") == 1
    assert prompts[-1].count("Not carried out, because the user stopped you") == 1


@pytest.mark.parametrize("notices_first", ["the server", "the permission request"])
async def test_quitting_instead_of_giving_permission(
    replies: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    notices_first: str,
) -> None:
    if notices_first != "the server":
        monkeypatch.setattr(acp_server.ACPServer, "disconnect", lambda _: None)

    async def wait() -> None:
        asked.set()
        await asyncio.sleep(60)

    asked = asyncio.Event()
    replies += [DELETE, FINISH]
    editor = Editor()
    editor.answers = [wait]
    where = {"cwd": str(tmp_path)}
    async with start(editor) as connection:
        session_id = (await connection.new_session(**where)).session_id
        turn = asyncio.create_task(say(connection, session_id, "Clean up"))
        await asyncio.wait_for(asked.wait(), 10)
    with contextlib.suppress(ConnectionError):  # The answer can be faster than that
        assert await turn == "cancelled"

    # The command isn't still waiting, and the agent knows what has happened
    editor = Editor()
    async with start(editor) as connection:
        await connection.load_session(session_id=session_id, **where)
        assert editor.shown[-1] == ("tool_call_update", "call-1", "failed")
        await say(connection, session_id, "Go on")
    assert "Not carried out, because the user stopped you" in prompts[-1]


async def test_quitting_while_it_works(replies: list[Any], tmp_path: Path) -> None:
    async def think_for_long() -> None:
        thinking.set()
        await asyncio.sleep(60)

    thinking = threading.Event()
    replies += [think_for_long]
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        turn = asyncio.create_task(say(connection, session.session_id, "Count"))
        assert await asyncio.to_thread(thinking.wait, 10)
    # `start` has checked that it ends soon
    with contextlib.suppress(ConnectionError):
        assert await turn == "cancelled"


async def test_loading_a_session(replies: list[Any], tmp_path: Path) -> None:
    (tmp_path / "old.txt").touch()
    ask = tool_calls(call("ask_user", question="Sure?"))
    replies += [DELETE, FINISH, DELETE, ask, DELETE, FINISH]
    before, after = Editor(), Editor()
    before.answers, after.answers = ["deny", "deny"], ["once"]
    first = "Clean\u2028up"  # Python counts this character as the end of a line
    async with start(before) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, first)
        await say(connection, session.session_id, "Try again")

    async with start(after) as connection:
        for i, line in enumerate(("", "{}", "[1]", '{"content": {"text": ""}}')):
            data = acp_server.get_data_dir(tmp_path)
            damaged = data / f"agents/damaged-{i}/acp.jsonl"
            damaged.parent.mkdir()
            damaged.write_text(line)
        found = await connection.list_sessions(cwd=str(tmp_path))
        assert [(s.session_id, s.title) for s in found.sessions] == [
            (session.session_id, "Clean")
        ]
        # Without a folder, it lists the sessions of all folders
        assert (await connection.list_sessions()).sessions == found.sessions
        # `start` checks later that none of these is still open
        again = {"session_id": session.session_id, "cwd": str(tmp_path)}
        await asyncio.gather(*(connection.resume_session(**again) for _ in range(3)))
        await connection.load_session(cwd=str(tmp_path), session_id=session.session_id)
        said = [("user_message_chunk", text) for text in (first, "Try again")]
        assert [update for update in after.shown if update in said] == said
        assert [update for update in after.shown if update not in said] == before.shown

        after.updates.clear()
        await say(connection, session.session_id, "Yes")
    assert "The user's answer: 'Yes'" in "\n".join(prompts)
    assert not (tmp_path / "old.txt").exists()
    # No other call has had this ID, not even the hidden one to finish
    assert after.shown[0] == ("tool_call", "call-4", "pending")


async def test_loading_a_session_that_was_never_saved(
    replies: list[Any], tmp_path: Path
) -> None:
    """The computer may have crashed right after the first message."""
    look = tool_calls(call("list_folder", folder="."))
    replies += [look, FINISH, look, FINISH]
    where = {"cwd": str(tmp_path)}
    async with start(Editor()) as connection:
        session_id = (await connection.new_session(**where)).session_id
        await say(connection, session_id, "Count the apples")
    [state] = acp_server.get_data_dir(tmp_path).glob("agents/*/state.json")
    state.unlink()

    editor = Editor()
    async with start(editor) as connection:
        await connection.load_session(session_id=session_id, **where)
        editor.updates.clear()
        assert await say(connection, session_id, "Count the pears") == "end_turn"
    assert '"""Count the pears"""' in prompts[-1]
    assert editor.shown[0] == ("tool_call", "call-2", "pending")


async def test_loading_a_session_that_is_damaged(
    replies: list[Any], tmp_path: Path
) -> None:
    replies += [FINISH]
    where = {"cwd": str(tmp_path)}
    async with start(Editor()) as connection:
        session_id = (await connection.new_session(**where)).session_id
        await say(connection, session_id, "Count the apples")
        await connection.close_session(session_id=session_id)
        [state] = acp_server.get_data_dir(tmp_path).glob("agents/*/state.json")
        state.write_text("damaged")
        with pytest.raises(acp.RequestError):
            await connection.load_session(session_id=session_id, **where)
        with pytest.raises(acp.RequestError, match="Resource not found"):
            await say(connection, session_id, "Count the pears")
    # Somebody may still be able to repair it
    assert state.read_text() == "damaged"


async def test_loading_a_session_while_it_closes(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def think_for_long() -> None:
        thinking.set()
        await asyncio.sleep(60)

    note_stop = acp_server.Session._note_stop

    async def note_stop_slowly(session: acp_server.Session) -> None:
        await asyncio.sleep(0.5)
        await note_stop(session)

    monkeypatch.setattr(acp_server.Session, "_note_stop", note_stop_slowly)
    thinking = threading.Event()
    replies += [think_for_long, FINISH]
    where = {"cwd": str(tmp_path)}
    async with start(Editor()) as connection:
        session_id = (await connection.new_session(**where)).session_id
        turn = asyncio.create_task(say(connection, session_id, "Count the apples"))
        assert await asyncio.to_thread(thinking.wait, 10)
        await asyncio.gather(
            connection.close_session(session_id=session_id),
            connection.load_session(session_id=session_id, **where),
        )
        assert await turn == "cancelled"
        await say(connection, session_id, "Go on")
    # So it has waited until the old one was saved
    assert acp_server._as_stopped("Count the apples") in prompts[-1]


async def test_closing_a_session_that_cannot_be_saved(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies += [FINISH]
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "Count the apples")
        full = AsyncMock(side_effect=OSError("No space left on device"))
        monkeypatch.setattr(FileManagerComponent, "save_state", full)
    # `start` has checked that the thread of the session has ended
    assert full.called


async def test_loading_a_session_without_a_message(
    replies: list[Any], tmp_path: Path
) -> None:
    replies += [FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        id_and_folder = {"session_id": session.session_id, "cwd": str(tmp_path)}
        await connection.load_session(**id_and_folder)
        await connection.resume_session(**id_and_folder)
        assert not editor.updates
        assert await say(connection, session.session_id, "Count") == "end_turn"


async def test_a_plan(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMPT_STRATEGY", "plan_execute")
    plan = tool_calls()
    plan.content = "1. Look around\n2. Count the files"
    replies += [plan, tool_calls(call("list_folder", folder=".")), FINISH]
    editor = Editor()
    async with start(editor) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "How many files are there?")

    plans = [update for update in editor.shown if update[0] == "plan"]
    assert plans[0] == ("plan", "pending", "pending")
    assert ("plan", "completed", "pending") in plans


async def test_options(replies: list[Any], tmp_path: Path) -> None:
    def summary(response: Any) -> dict[str, str]:
        return {option.id: option.current_value for option in response.config_options}

    plan = tool_calls()
    plan.content = "1. Look around\n2. Count the files"
    look = tool_calls(call("list_folder", folder="."))
    replies += [look, FINISH, plan, look, FINISH, FINISH]
    editor = Editor()
    where = {"cwd": str(tmp_path)}
    async with start(editor) as connection:
        session = await connection.new_session(**where)
        id = {"session_id": session.session_id}
        model, effort, strategy = session.config_options
        assert (model.category, effort.category) == ("model", "thought_level")
        assert [choice.value for choice in model.options] == [
            "claude-sonnet-5-6",
            "gpt-6-luna",
            "gpt-4o",
        ]
        assert {choice.value for choice in strategy.options} == set(
            get_args(PromptStrategyName)
        )
        assert summary(session) == {
            "model": "gpt-6-luna",
            "effort": "default",
            "strategy": "one_shot",
        }

        async def choose(option: str, value: str) -> dict[str, str]:
            return summary(
                await connection.set_config_option(config_id=option, value=value, **id)
            )

        await say(connection, session.session_id, "Count the apples")
        assert "effort" not in await choose("model", "gpt-4o")
        await choose("model", "claude-sonnet-5-6")
        await choose("effort", "high")
        assert await choose("strategy", "plan_execute") == {
            "model": "claude-sonnet-5-6",
            "effort": "high",
            "strategy": "plan_execute",
        }
        await say(connection, session.session_id, "Count the pears")
        assert used == [("gpt-6-luna", None)] * 2 + [("claude-sonnet-5-6", "high")] * 3
        assert "plan" in {update[0] for update in editor.shown}

        for option, value in (("model", "gpt-1"), ("colour", "red")):
            with pytest.raises(acp.RequestError, match="Invalid params"):
                await choose(option, value)
        await choose("effort", "low")

    # They belong to the conversation, so they stay the same
    async with start(Editor()) as connection:
        loaded = await connection.load_session(**id, **where)
        assert summary(loaded) == {
            "model": "claude-sonnet-5-6",
            "effort": "low",
            "strategy": "plan_execute",
        }
        await say(connection, session.session_id, "Count the plums")
    assert used[-1] == ("claude-sonnet-5-6", "low")


async def test_a_new_model_goes_on_with_the_plan(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMPT_STRATEGY", "plan_execute")
    plan = tool_calls()
    plan.content = "1. Look around\n2. Count the files"

    loop = asyncio.get_running_loop()

    async def switch() -> Any:
        switching = connection.set_config_option(
            session_id=session.session_id, config_id="model", value="claude-sonnet-5-6"
        )
        # The agent works in another thread than the client
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(switching, loop))
        return tool_calls(call("list_folder", folder="."))

    replies += [plan, switch, FINISH]
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "How many files are there?")
    # The reply that was on its way still counts, and nobody had to plan again
    assert [model for model, _ in used] == ["gpt-6-luna"] * 2 + ["claude-sonnet-5-6"]


async def test_changing_the_strategy_and_back_keeps_the_plan(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMPT_STRATEGY", "plan_execute")
    plan = tool_calls()
    plan.content = "1. Ask for a colour\n2. Put it into a file"
    ask = tool_calls(call("ask_user", question="Which one?"))
    replies += [plan, ask, FINISH]
    async with start(Editor()) as connection:
        session = await connection.new_session(cwd=str(tmp_path))
        await say(connection, session.session_id, "What is my favourite colour?")
        for strategy in ("one_shot", "plan_execute"):
            await connection.set_config_option(
                session_id=session.session_id, config_id="strategy", value=strategy
            )
        await say(connection, session.session_id, "Green")
    assert "Put it into a file" in prompts[-1]


def test_all_questions_are_known() -> None:
    commands = UserInteractionComponent().get_commands()
    names = [name for command in commands for name in command.names]
    assert sorted(names) == sorted(QUESTION_COMMANDS)


async def test_sessions_dont_wait_for_each_other(
    replies: list[Any], tmp_path: Path
) -> None:
    asked, answer = asyncio.Event(), asyncio.Event()

    async def answer_later() -> str:
        asked.set()
        await answer.wait()
        return "once"

    (tmp_path / "old.txt").touch()
    replies += [DELETE, FINISH, FINISH]
    editor = Editor()
    editor.answers = [answer_later]
    async with start(editor) as connection:
        waiting = await connection.new_session(cwd=str(tmp_path))
        other = await connection.new_session(cwd=str(tmp_path))
        turn = asyncio.create_task(say(connection, waiting.session_id, "Clean up"))
        await asyncio.wait_for(asked.wait(), 10)
        with pytest.raises(acp.RequestError, match="Invalid request"):
            await say(connection, waiting.session_id, "Are you done?")
        assert await say(connection, other.session_id, "Say hi") == "end_turn"
        answer.set()
        assert await turn == "end_turn"


async def test_it_says_what_went_wrong(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = Future.construct(8, ConnectionError("No connection"), has_exception=True)
    replies += [ValueError("The model is overloaded"), RetryError(attempt), FINISH]
    replies += [InvalidAgentResponseError("Hm")] * 2 + [FINISH]
    async with start(Editor()) as connection:
        session_id = (await connection.new_session(cwd=str(tmp_path))).session_id
        for reason in ("The model is overloaded", "No connection"):
            with pytest.raises(acp.RequestError, match=f"could not go on: {reason}"):
                await say(connection, session_id, "Count")
        assert await say(connection, session_id, "Try again") == "end_turn"
        # The model gets a few chances for a usable reply
        assert await say(connection, session_id, "And again") == "end_turn"

        with pytest.raises(acp.RequestError) as error:
            await say(connection, "unknown", "Count")
        assert (error.value.code, error.value.data) == (
            -32002,
            {"sessionId": "unknown"},
        )
        for use in (connection.new_session, connection.list_sessions):
            with pytest.raises(acp.RequestError, match="Invalid params"):
                await use(cwd="not/absolute")

    async with start(Editor()) as connection:
        no_key = AsyncMock(side_effect=ValueError("OpenAI is unavailable"))
        monkeypatch.setattr(
            acp_server, "assert_config_has_required_llm_api_keys", no_key
        )
        with pytest.raises(acp.RequestError, match="Set the API key in") as error:
            await connection.new_session(cwd=str(tmp_path))
        assert error.value.code == -32000


async def test_wrong_settings(
    replies: list[Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SMART_LLM", "gpt-0")
    monkeypatch.setenv("REASONING_EFFORT", "extreme")
    async with start(Editor()) as connection:
        with pytest.raises(acp.RequestError) as error:
            await connection.new_session(cwd=str(tmp_path))
    assert "settings: SMART_LLM=gpt-0, REASONING_EFFORT=extreme" in str(error.value)


def test_only_the_protocol_uses_stdout() -> None:
    script = """
import subprocess
from autogpt.app.acp_server import claim_stdio
source, target = claim_stdio()
print("from print", flush=True)
subprocess.run("echo from a program; cat", shell=True, timeout=10)
target.write(source.readline())
"""
    run = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "CI": "true", "PYTHONUNBUFFERED": "1"},
        input="for the protocol\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.stdout == "for the protocol\n", run.stderr
    assert "from print" in run.stderr and "from a program" in run.stderr


def test_nothing_is_asked_in_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TELEMETRY_OPT_IN", raising=False)
    monkeypatch.setattr("autogpt.app.telemetry.env_file_exists", lambda: True)
    serve = Mock()
    monkeypatch.setattr("autogpt.app.main.run_auto_gpt_acp", serve)
    result = CliRunner().invoke(cli, ["acp"])
    assert (result.exit_code, result.output) == (0, "")
    serve.assert_called_once()


def test_the_terminal_offers_only_what_has_an_effect() -> None:
    choices = main._get_approval_choices("read_file(**)")
    assert [*choices.values()] == [*ApprovalScope]
    choices = main._get_approval_choices(None)
    assert [*choices.values()] == [ApprovalScope.ONCE, ApprovalScope.DENY]


def test_the_old_command_says_what_to_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TELEMETRY_OPT_IN", raising=False)
    monkeypatch.setattr("autogpt.app.telemetry.env_file_exists", lambda: True)
    result = CliRunner().invoke(cli, ["serve", "--debug", "something"])
    assert result.exit_code == 1
    assert result.output.startswith("Error: `autogpt serve` doesn't exist any more")
    assert "Use `autogpt acp` instead" in result.output
    assert "autogpt acp" in CliRunner().invoke(cli, ["serve", "--help"]).output
    assert "serve" not in CliRunner().invoke(cli, ["--help"]).output


def test_the_command(tmp_path: Path) -> None:
    request = {"protocolVersion": 1, "clientCapabilities": {}}
    message = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": request}
    with subprocess.Popen(
        [sys.executable, "-m", "autogpt", "acp"],
        cwd=tmp_path,
        # The editor can only show what is wrong with this if AutoGPT gets started
        env={
            **os.environ,
            "SMART_LLM": "unknown",
            "CI": "true",
            "PYTHONUNBUFFERED": "1",
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        assert process.stdin and process.stdout
        too_long = threading.Timer(60, process.kill)
        too_long.start()
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
        answer = json.loads(process.stdout.readline())
        # It ends when the editor closes the connection, without printing anything else
        process.stdin.close()
        assert not process.stdout.read()
        assert process.wait() == 0
        too_long.cancel()
    assert answer["result"]["protocolVersion"] == 1
    assert answer["result"]["agentCapabilities"]["loadSession"]
