"""Starting a suggested task records a task, and changes nothing else.

The row lives in memory and the task is a stand-in; the journey against
Postgres, with real tasks, is ``starter_tasks_db_test.py``.
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.models import OnboardingBrainDump
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import starter_tasks, suggested_tasks
from backend.api.features.onboarding_dump.models import (
    SuggestedTasksResponse,
    SuggestedTasksUpdate,
)
from backend.copilot.tasks import gating
from backend.util.exceptions import NotFoundError

USER = "user-1"
NOW = datetime(2026, 11, 2, 9, 30, tzinfo=UTC)

OPEN = {"title": "Chase unpaid invoices", "prompt": "Chase my invoices."}
SECOND = {"title": "Draft the newsletter", "prompt": "Draft it."}
SENT = {**SECOND, "state": "sent", "session_id": "chat-old"}
DISMISSED = {**SECOND, "state": "dismissed"}
HIDDEN_STARTED = {**SECOND, "state": "dismissed", "session_id": "chat-old"}

# Each case: the rows stored before, then the change asked for.
START = {"state": "sent", "session_id": "chat-new"}
CASES: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "start an open row": ([OPEN, SECOND], {"task_ids": ["0"], **START}),
    "start a hidden row": ([OPEN, DISMISSED], {"task_ids": ["1"], **START}),
    "start one row while another is sent": (
        [OPEN, SENT],
        {"task_ids": ["0", "1"], **START},
    ),
    "send a row already sent": ([OPEN, SENT], {"task_ids": ["1"], **START}),
    "hide an open row": ([OPEN, SECOND], {"task_ids": ["0"], "state": "dismissed"}),
    "undo a hidden row": ([OPEN, DISMISSED], {"task_ids": ["1"], "state": "open"}),
    "undo a hidden started row": (
        [OPEN, HIDDEN_STARTED],
        {"task_ids": ["1"], "state": "open"},
    ),
    "hide a started row": ([OPEN, SENT], {"task_ids": ["1"], "state": "dismissed"}),
    "an unknown row": ([OPEN, SECOND], {"task_ids": ["7"], **START}),
}
STARTS = {
    "start an open row",
    "start a hidden row",
    "start one row while another is sent",
}


class OneRow:
    """The user's brain-dump row, in memory; every write lands."""

    def __init__(self, prompts: list[dict[str, Any]]) -> None:
        self.row = self._row(prompts, NOW - timedelta(days=1))

    async def get_dump(self, user_id: str) -> OnboardingBrainDump:
        return self.row

    async def replace_suggested_prompts(
        self, user_id: str, read_at: datetime, prompts: list[dict[str, Any]]
    ) -> bool:
        self.row = self._row(prompts, read_at + timedelta(milliseconds=1))
        return True

    @staticmethod
    def _row(prompts: list[dict[str, Any]], at: datetime) -> OnboardingBrainDump:
        return OnboardingBrainDump.model_construct(
            userId=USER, suggestedPrompts=prompts, updatedAt=at
        )


@pytest.fixture(autouse=True)
def frozen_clock(mocker: MockerFixture) -> None:
    """One instant for every write, so two answers can be compared whole."""
    clock = mocker.patch.object(suggested_tasks, "datetime")
    clock.now.return_value = NOW


@pytest.fixture(autouse=True)
def chats(mocker: MockerFixture) -> AsyncMock:
    """Every chat in these tests is with the user's Expert ``expert-1``."""
    read = AsyncMock(
        side_effect=lambda user_id, ids: {chat: "expert-1" for chat in ids}
    )
    mocker.patch.object(suggested_tasks, "get_chat_session_expert_ids", new=read)
    return read


@pytest.fixture
def switch(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(gating, "tasks_enabled", return_value=True)


@pytest.fixture
def start(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(starter_tasks, "start_starter_task", return_value=None)


async def _change(
    mocker: MockerFixture, name: str, **overrides: Any
) -> SuggestedTasksResponse | type[Exception]:
    prompts, change = CASES[name]
    store = OneRow(prompts)
    module = "backend.api.features.onboarding_dump.db"
    mocker.patch(f"{module}.get_dump", new=store.get_dump)
    mocker.patch(
        f"{module}.replace_suggested_prompts", new=store.replace_suggested_prompts
    )
    update = SuggestedTasksUpdate(**{**change, **overrides})
    try:
        return await suggested_tasks.update_suggested_tasks(USER, update)
    except Exception as error:
        return type(error)


async def test_starting_a_suggested_task_records_it_with_its_chats_expert(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    await _change(mocker, "start an open row")

    switch.assert_awaited_once_with(USER)
    start.assert_awaited_once_with(
        user_id=USER,
        session_id="chat-new",
        title="Chase unpaid invoices",
        prompt="Chase my invoices.",
        expert_id="expert-1",
        source="onboarding",
    )


async def test_a_task_otto_is_doing_is_recorded_with_no_expert(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock, chats: AsyncMock
):
    chats.side_effect = lambda user_id, ids: {chat: None for chat in ids}

    await _change(mocker, "start an open row")

    assert start.await_args is not None
    assert start.await_args.kwargs["expert_id"] is None


async def test_only_the_row_that_newly_started_is_recorded(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    await _change(mocker, "start one row while another is sent")

    start.assert_awaited_once()
    assert start.await_args is not None
    assert start.await_args.kwargs["title"] == "Chase unpaid invoices"


@pytest.mark.parametrize("name", sorted(set(CASES) - STARTS))
async def test_a_change_that_starts_nothing_records_nothing(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock, name: str
):
    await _change(mocker, name)

    start.assert_not_awaited()
    switch.assert_not_awaited()


async def test_a_row_sent_without_a_chat_records_nothing(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    await _change(mocker, "start an open row", session_id=None)

    start.assert_not_awaited()
    switch.assert_not_awaited()


async def test_with_tasks_off_only_the_switch_is_read(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    switch.return_value = False

    await _change(mocker, "start an open row")

    switch.assert_awaited_once_with(USER)
    start.assert_not_awaited()


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("outcome", ["off", "recorded", "refused", "failed"])
async def test_the_answer_is_what_it_was_before_tasks_existed(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock, name: str, outcome: str
):
    without_tasks = mocker.patch.object(starter_tasks, "start_newly_sent")
    before = await _change(mocker, name)
    mocker.stop(without_tasks)
    switch.return_value = outcome != "off"
    start.return_value = None if outcome == "refused" else mocker.sentinel.task
    if outcome == "failed":
        start.side_effect = RuntimeError("database down")

    after = await _change(mocker, name)

    assert after == before
    expected = NotFoundError if name == "an unknown row" else SuggestedTasksResponse
    assert before is expected or isinstance(before, expected)
