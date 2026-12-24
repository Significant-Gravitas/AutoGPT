"""A chat's first turn starts with an empty CLI folder on its server, and never
empties one that something still needs."""

import contextlib
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import StreamError
from backend.copilot.transcript import cli_session_path
from backend.copilot.transcript_builder import TranscriptBuilder

from .retry_scenarios_test import _make_sdk_patches
from .service import (
    _make_sdk_cwd,
    _restore_cli_session_for_turn,
    stream_chat_completion_sdk,
)

_SVC = "backend.copilot.sdk.service"


class Folders(BaseModel):
    chat_id: str
    sdk_cwd: str
    transcript: Path
    tool_result: Path
    attachment: Path
    another_chats: Path


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Folders:
    """A chat id with a transcript and a tool result on this server already, a
    file its message brought along, and another chat's transcript."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    chat_id, another_id = str(uuid.uuid4()), str(uuid.uuid4())
    sdk_cwd = _make_sdk_cwd(chat_id)
    transcript = Path(cli_session_path(sdk_cwd, chat_id))
    made = Folders(
        chat_id=chat_id,
        sdk_cwd=sdk_cwd,
        transcript=transcript,
        tool_result=transcript.parent / chat_id / "tool-results" / "result.txt",
        attachment=Path(sdk_cwd) / "attached.txt",
        another_chats=Path(cli_session_path(_make_sdk_cwd(another_id), another_id)),
    )
    for file in (
        made.transcript,
        made.tool_result,
        made.attachment,
        made.another_chats,
    ):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}")
    return made


def _session(*contents: str) -> ChatSession:
    session = ChatSession.new(user_id="user-1", dry_run=False)
    session.messages = [ChatMessage(role="user", content=text) for text in contents]
    return session


@pytest.mark.parametrize(
    "contents, own_results",
    [(["hi"], False), (["hi", "hello", "and then?"], True)],
    ids=["first turn", "later turn"],
)
async def test_a_first_turn_starts_with_an_empty_folder(
    folders: Folders, contents: list[str], own_results: bool
) -> None:
    with patch(f"{_SVC}.download_transcript", AsyncMock(return_value=None)):
        result = await _restore_cli_session_for_turn(
            "user-1",
            folders.chat_id,
            _session(*contents),
            folders.sdk_cwd,
            TranscriptBuilder(),
            "[t]",
        )

    assert result.use_resume is False
    # Either way the CLI can take the id; a later turn keeps its own results.
    assert not folders.transcript.exists()
    assert folders.tool_result.exists() is own_results
    assert folders.attachment.exists()
    assert folders.another_chats.exists()


@pytest.mark.parametrize("holder", ["another-stream", None], ids=["held", "unknown"])
async def test_a_first_turn_leaves_the_folder_of_one_still_running(
    folders: Folders, holder: str | None
) -> None:
    """A retry of the first message, or another server's try, while the chat's
    lock is held or can't be read."""
    session = _session("hi")
    lock = MagicMock(try_acquire=AsyncMock(return_value=holder), release=AsyncMock())
    with contextlib.ExitStack() as stack:
        for target, kwargs in _make_sdk_patches(session, "", None, AssertionError):
            if not target.endswith(("_make_sdk_cwd", "os.makedirs")):
                stack.enter_context(patch(target, **kwargs))
        stack.enter_context(patch(f"{_SVC}.AsyncClusterLock", return_value=lock))
        events = [
            event
            async for event in stream_chat_completion_sdk(
                session_id=folders.chat_id,
                message="hi",
                user_id="user-1",
                session=session,
            )
        ]

    assert [e.code for e in events if isinstance(e, StreamError)] == [
        "stream_already_active"
    ]
    lock.release.assert_not_awaited()
    assert folders.transcript.exists() and folders.tool_result.exists()
