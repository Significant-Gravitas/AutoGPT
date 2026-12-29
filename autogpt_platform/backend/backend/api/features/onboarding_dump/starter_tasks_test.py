"""Starting a suggested task records a task, and changes nothing else.

The row lives in memory and the task is a stand-in; the journey against
Postgres, with real tasks, is ``starter_tasks_db_test.py``.
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.models import OnboardingBrainDump
from pytest_mock import MockerFixture

from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.api.features.onboarding_dump import (
    intro,
    service,
    starter_tasks,
    suggested_tasks,
)
from backend.api.features.onboarding_dump.models import (
    SuggestedTasksResponse,
    SuggestedTasksUpdate,
)
from backend.copilot.tasks import gating
from backend.util.exceptions import NotFoundError

USER = "user-1"
# The organization the request works in: Home's ideas show on the person's
# personal one.
ORG = "org-personal"
NOW = datetime(2026, 11, 2, 9, 30, tzinfo=UTC)

OPEN = {"title": "Chase unpaid invoices", "prompt": "Chase my invoices."}
SECOND = {"title": "Draft the newsletter", "prompt": "Draft it."}
OWNED = {**OPEN, "expert_template_id": "tmpl-1"}
SECOND_OWNED = {**SECOND, "expert_template_id": "tmpl-1"}
SENT = {**SECOND, "state": "sent", "session_id": "chat-old"}
DISMISSED = {**SECOND, "state": "dismissed"}
HIDDEN_STARTED = {**SECOND, "state": "dismissed", "session_id": "chat-old"}

# Each case: the rows stored before (none: the generic starters), then the
# change asked for.
START = {"state": "sent", "session_id": "chat-new"}
CASES: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    "start an open row": ([OPEN, SECOND], {"task_ids": ["0"], **START}),
    "start a hidden row": ([OPEN, DISMISSED], {"task_ids": ["1"], **START}),
    "start one row while another is sent": (
        [OPEN, SENT],
        {"task_ids": ["0", "1"], **START},
    ),
    "start an owned row": ([OWNED, SECOND], {"task_ids": ["0"], **START}),
    "start a row while an owned one waits": (
        [OPEN, SECOND_OWNED],
        {"task_ids": ["0"], **START},
    ),
    "start a generic starter with nothing stored": ([], {"task_ids": ["0"], **START}),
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
    "start an owned row",
    "start a row while an owned one waits",
    "start a generic starter with nothing stored",
}

# What each change answered before tasks existed (084232b2c): whether the
# list is stored, then each row as (id, state, chat, Expert); or the error.
Row = tuple[str, str, str | None, str | None]
NEW_SENT: Row = ("0", "sent", "chat-new", "expert-1")
OLD_SENT: Row = ("1", "sent", "chat-old", "expert-1")
FIRST_OPEN: Row = ("0", "open", None, None)
SECOND_OPEN: Row = ("1", "open", None, None)
GENERIC_REST: list[Row] = [
    (str(index), "open", None, None)
    for index in range(1, len(intro.fallback_prompts()))
]
ANSWERS: dict[str, tuple[bool, list[Row]] | type[Exception]] = {
    "start an open row": (True, [NEW_SENT, SECOND_OPEN]),
    "start a hidden row": (True, [FIRST_OPEN, ("1", "sent", "chat-new", "expert-1")]),
    "start one row while another is sent": (True, [NEW_SENT, OLD_SENT]),
    "start an owned row": (True, [NEW_SENT, SECOND_OPEN]),
    "start a row while an owned one waits": (True, [NEW_SENT, SECOND_OPEN]),
    "start a generic starter with nothing stored": (True, [NEW_SENT, *GENERIC_REST]),
    "send a row already sent": (True, [FIRST_OPEN, OLD_SENT]),
    "hide an open row": (True, [("0", "dismissed", None, None), SECOND_OPEN]),
    "undo a hidden row": (True, [FIRST_OPEN, SECOND_OPEN]),
    "undo a hidden started row": (True, [FIRST_OPEN, OLD_SENT]),
    "hide a started row": (
        True,
        [FIRST_OPEN, ("1", "dismissed", "chat-old", "expert-1")],
    ),
    "an unknown row": NotFoundError,
}


class OneRow:
    """The user's brain-dump row, in memory; every write lands, every call
    is kept in ``calls``."""

    def __init__(self, prompts: list[dict[str, Any]]) -> None:
        self.row = self._row(prompts, NOW - timedelta(days=1))
        self.calls: list[tuple[Any, ...]] = []

    async def get_dump(self, user_id: str) -> OnboardingBrainDump:
        self.calls.append(("get_dump", user_id))
        return self.row

    async def ensure_dump(self, user_id: str) -> OnboardingBrainDump:
        self.calls.append(("ensure_dump", user_id))
        return self.row

    async def replace_suggested_prompts(
        self, user_id: str, read_at: datetime, prompts: list[dict[str, Any]]
    ) -> bool:
        self.calls.append(("replace_suggested_prompts", user_id, read_at, prompts))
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
    """Every chat in these tests is with the user's Expert ``expert-1``,
    whether the list or the task hook reads it."""
    read = AsyncMock(
        side_effect=lambda user_id, ids: {chat: "expert-1" for chat in ids}
    )
    mocker.patch.object(suggested_tasks, "get_chat_session_expert_ids", new=read)
    mocker.patch.object(starter_tasks, "get_chat_session_expert_ids", new=read)
    return read


@pytest.fixture(autouse=True)
def roster(mocker: MockerFixture) -> AsyncMock:
    """Nobody hired unless a test says."""
    return mocker.patch.object(experts_db, "list_experts", return_value=[])


@pytest.fixture(autouse=True)
def wizard(mocker: MockerFixture) -> AsyncMock:
    """No role picked, so a user with nothing stored has the generic set."""
    return mocker.patch.object(service, "read_wizard_answers", return_value=(None, []))


@pytest.fixture
def switch(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(gating, "tasks_enabled", return_value=True)


@pytest.fixture
def start(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(starter_tasks, "start_starter_task", return_value=None)


def _given(mocker: MockerFixture, name: str) -> OneRow:
    store = OneRow(CASES[name][0])
    module = "backend.api.features.onboarding_dump.db"
    mocker.patch(f"{module}.get_dump", new=store.get_dump)
    mocker.patch(f"{module}.ensure_dump", new=store.ensure_dump)
    mocker.patch(
        f"{module}.replace_suggested_prompts", new=store.replace_suggested_prompts
    )
    return store


async def _change(
    mocker: MockerFixture, name: str, *, store: OneRow | None = None, **overrides: Any
) -> SuggestedTasksResponse | type[Exception]:
    """Make the case's change to *store* (a fresh copy of its rows if none).

    An unknown row or a failed read answers with its error's type; any other
    error is a broken call and fails the test."""
    if store is None:
        _given(mocker, name)
    update = SuggestedTasksUpdate(**{**CASES[name][1], **overrides})
    try:
        return await suggested_tasks.update_suggested_tasks(
            USER, update, organization_id=ORG
        )
    except (NotFoundError, RuntimeError) as error:
        return type(error)


def _summary(
    answer: SuggestedTasksResponse | type[Exception],
) -> tuple[bool, list[Row]] | type[Exception]:
    if not isinstance(answer, SuggestedTasksResponse):
        return answer
    return answer.stored, [
        (task.id, task.state, task.session_id, task.expert_id) for task in answer.tasks
    ]


def _hired(template_id: str, expert_id: str) -> Expert:
    return Expert.model_construct(
        id=expert_id, name=expert_id, source_template_id=template_id
    )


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


async def test_a_generic_starter_is_recorded_when_nothing_was_stored(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    await _change(mocker, "start a generic starter with nothing stored")

    [generic, *_] = intro.fallback_prompts()
    start.assert_awaited_once_with(
        user_id=USER,
        session_id="chat-new",
        title=generic.title,
        prompt=generic.prompt,
        expert_id="expert-1",
        source="onboarding",
    )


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


async def test_the_owner_is_the_chats_expert_when_the_list_has_to_guess(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock, roster: AsyncMock
):
    """The list falls back to the row's hire when it cannot read the chat;
    the task reads the chat itself, which the page sent to Otto."""
    roster.return_value = [_hired("tmpl-1", "hire-1")]
    mocker.patch.object(
        suggested_tasks,
        "get_chat_session_expert_ids",
        side_effect=RuntimeError("connection reset"),
    )
    mocker.patch.object(
        starter_tasks, "get_chat_session_expert_ids", return_value={"chat-new": None}
    )

    answer = await _change(mocker, "start an owned row")

    roster.assert_awaited_once_with(USER, with_metrics=False, organization_id=ORG)
    assert start.await_args is not None
    assert start.await_args.kwargs["expert_id"] is None
    assert _summary(answer) == (
        True,
        [("0", "sent", "chat-new", "hire-1"), SECOND_OPEN],
    )


async def test_a_chat_the_task_cannot_read_records_nothing(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    mocker.patch.object(
        starter_tasks,
        "get_chat_session_expert_ids",
        side_effect=RuntimeError("connection reset"),
    )

    answer = await _change(mocker, "start an open row")

    start.assert_not_awaited()
    assert _summary(answer) == ANSWERS["start an open row"]


async def test_a_chat_that_is_not_the_users_records_nothing(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock
):
    mocker.patch.object(starter_tasks, "get_chat_session_expert_ids", return_value={})

    answer = await _change(mocker, "start an open row")

    start.assert_not_awaited()
    assert _summary(answer) == ANSWERS["start an open row"]


async def test_a_start_is_recorded_even_when_its_answer_then_fails(
    mocker: MockerFixture, switch: AsyncMock, start: AsyncMock, roster: AsyncMock
):
    """The roster fails after the row is stored as sent: the request fails
    as it did before, and the retry finds the row already sent."""
    name = "start a row while an owned one waits"
    store = _given(mocker, name)
    roster.side_effect = RuntimeError("roster read timed out")

    failed = await _change(mocker, name, store=store)
    roster.side_effect = None
    retried = await _change(mocker, name, store=store)

    assert failed is RuntimeError
    assert _summary(retried) == ANSWERS[name]
    start.assert_awaited_once()
    assert start.await_args is not None
    assert start.await_args.kwargs["session_id"] == "chat-new"


async def test_with_tasks_off_nothing_but_the_switch_is_read(
    mocker: MockerFixture,
    switch: AsyncMock,
    start: AsyncMock,
    chats: AsyncMock,
    roster: AsyncMock,
    wizard: AsyncMock,
    caplog: pytest.LogCaptureFixture,
):
    """Every outside call matches a run with no task hook at all."""
    name = "start a generic starter with nothing stored"
    switch.return_value = False
    reads = [chats, roster, wizard]

    without_tasks = mocker.patch.object(starter_tasks, "start_newly_sent")
    store = _given(mocker, name)
    await _change(mocker, name, store=store)
    expected = [store.calls, *[read.await_args_list for read in reads]]
    mocker.stop(without_tasks)
    for read in reads:
        read.reset_mock()

    store = _given(mocker, name)
    with caplog.at_level(logging.WARNING):
        await _change(mocker, name, store=store)

    assert [store.calls, *[read.await_args_list for read in reads]] == expected
    switch.assert_awaited_once_with(USER)
    start.assert_not_awaited()
    assert caplog.records == []


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize(
    "outcome", ["off", "recorded", "refused", "failed", "unreadable"]
)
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
    if outcome == "unreadable":
        mocker.patch.object(
            starter_tasks,
            "get_chat_session_expert_ids",
            side_effect=RuntimeError("connection reset"),
        )

    after = await _change(mocker, name)

    assert _summary(after) == ANSWERS[name]
    assert after == before
