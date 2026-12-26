"""Mock-only: a removed member's chats take their Otto session files with them.
The rows themselves are tested against a database in `org_segment_db_test.py`."""

from contextlib import asynccontextmanager

import pytest
from pytest_mock import MockerFixture

from backend.data.account_erasure import org_segment

USER = "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
ORG = "org-1"
CHATS = ["11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"]


def _mock_steps(mocker: MockerFixture, deleted_chats: list[str]):
    mocker.patch.object(org_segment, "_delete_memory", return_value=0)
    mocker.patch.object(org_segment, "_delete_stored_files", return_value=0)
    mocker.patch.object(org_segment, "_delete_runs", return_value=0)

    @asynccontextmanager
    async def transaction(**_kwargs):
        yield object()

    mocker.patch.object(org_segment, "transaction", transaction)
    mocker.patch.object(org_segment, "execute_raw_with_schema", return_value=0)
    query = mocker.patch.object(
        org_segment,
        "query_raw_with_schema",
        return_value=[{"id": chat} for chat in deleted_chats],
    )
    delete_files = mocker.patch.object(
        org_segment, "delete_session_files", mocker.MagicMock(return_value="coro")
    )
    spawn = mocker.patch.object(org_segment, "spawn_background_task")
    return query, delete_files, spawn


@pytest.mark.asyncio
async def test_the_deleted_chats_session_files_go_once_the_rows_are_gone(
    mocker: MockerFixture,
):
    query, delete_files, spawn = _mock_steps(mocker, CHATS)

    counts = await org_segment.delete_org_segment(USER, ORG)

    statement = query.await_args.args[0]
    assert statement.startswith('DELETE FROM {schema_prefix}"ChatSession"')
    assert statement.endswith('RETURNING "id"')
    assert counts["chats"] == 2
    delete_files.assert_called_once_with(USER, CHATS)
    assert spawn.call_args.args == ("coro",)


@pytest.mark.asyncio
async def test_a_removal_that_rolls_back_keeps_the_session_files(
    mocker: MockerFixture,
):
    _query, delete_files, spawn = _mock_steps(mocker, CHATS)

    @asynccontextmanager
    async def commit_fails(**_kwargs):
        yield object()
        raise ConnectionError("the commit failed")

    mocker.patch.object(org_segment, "transaction", commit_fails)

    with pytest.raises(ConnectionError):
        await org_segment.delete_org_segment(USER, ORG)

    delete_files.assert_not_called()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_no_chats_deleted_starts_no_file_deletion(mocker: MockerFixture):
    _query, delete_files, spawn = _mock_steps(mocker, [])

    counts = await org_segment.delete_org_segment(USER, ORG, "team-1")

    assert counts["chats"] == 0
    delete_files.assert_not_called()
    spawn.assert_not_called()
