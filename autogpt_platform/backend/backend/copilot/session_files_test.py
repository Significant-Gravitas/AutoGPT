import logging

import pytest
from pytest_mock import MockerFixture

from backend.copilot import session_files

USER = "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
CHATS = [
    "11111111-1111-4111-8111-111111111111",
    "22222222-2222-4222-8222-222222222222",
    "33333333-3333-4333-8333-333333333333",
]


@pytest.mark.asyncio
async def test_deletes_each_chats_session_file(mocker: MockerFixture):
    delete = mocker.patch.object(session_files, "delete_transcript", autospec=True)

    assert await session_files.delete_session_files(USER, CHATS) == 3

    assert sorted(c.args for c in delete.await_args_list) == [
        (USER, chat) for chat in CHATS
    ]


@pytest.mark.asyncio
async def test_a_file_it_cannot_delete_is_logged_by_type_and_never_raised(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
):
    async def delete(user_id: str, session_id: str) -> None:
        if session_id == CHATS[1]:
            raise PermissionError(f"gcs://bucket/workspaces/cli-sessions/{user_id}")

    mocker.patch.object(session_files, "delete_transcript", side_effect=delete)

    with caplog.at_level(logging.WARNING):
        assert await session_files.delete_session_files(USER, CHATS) == 2

    assert "PermissionError" in caplog.text
    assert USER not in caplog.text
    assert not any(chat in caplog.text for chat in CHATS)
