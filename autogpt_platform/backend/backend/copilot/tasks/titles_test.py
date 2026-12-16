"""A task's short title: the chat's own title for its first task, the same
cheap call for any other, and nothing at all while tasks are off."""

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pytest_mock import MockerFixture

from backend.copilot.tasks import plain_titles, titles
from backend.copilot.tasks.chat_rows_fixtures import user_row
from backend.copilot.tasks.keeper_fixtures import make_task
from backend.copilot.tasks.signals import handoff_ref
from backend.copilot.tasks.title_fixtures import title_answer, title_response
from backend.copilot.tasks.words import GETTING_STARTED, UNTITLED, fallback_title
from backend.data.expert_task_fixtures import task_draft

pytestmark = pytest.mark.asyncio

ASK = (
    "Plan it as a to-do list, then create a folder in my workspace for each "
    "client and put last week's notes in it"
)
CUT = fallback_title([], ASK)
# A chat that began with a plain question; the task starts at a later message.
QUESTION = "What do two and two make?"
LATER = "Compare three invoicing apps for a small studio on price and support"
# Only stops a hung test: every wait here is expected to finish quickly.
_HANG_S = 30


@pytest.fixture
def db(mocker: MockerFixture) -> MagicMock:
    store = MagicMock()
    store.list_chat_tasks = AsyncMock(return_value=[])
    store.update_expert_task = AsyncMock(side_effect=lambda *a, **k: make_task())
    store.get_expert_task = AsyncMock(return_value=None)
    mocker.patch.object(titles, "expert_tasks_db", return_value=store)
    return store


@pytest.fixture
def tasks_on(mocker: MockerFixture) -> None:
    mocker.patch.object(titles, "tasks_may_be_on", return_value=True)
    mocker.patch.object(titles, "tasks_enabled", AsyncMock(return_value=True))


@pytest.fixture
def first_row(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(
        titles, "first_typed_row", AsyncMock(return_value=user_row(0, ASK))
    )


async def test_the_chat_title_lands_on_its_first_task_still_on_the_cut_ask(
    db, tasks_on, first_row
):
    db.list_chat_tasks.return_value = [make_task(title=CUT, version=3)]

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    db.update_expert_task.assert_awaited_once()
    args, kwargs = db.update_expert_task.await_args
    assert args == ("task-1", "user-1")
    assert kwargs["expected_version"] == 3
    assert kwargs["changes"].title == "Client Folders"


@pytest.mark.parametrize(
    "task",
    [
        make_task(title="Client folders for last week"),
        make_task(title="Plan the offsite", origin=ExpertTaskOrigin.STARTER),
        make_task(title=GETTING_STARTED),
        make_task(title=CUT, status=ExpertTaskStatus.DONE),
    ],
    ids=["written", "starter", "getting-started", "closed"],
)
async def test_the_chat_title_leaves_a_task_whose_title_was_written(
    db, tasks_on, first_row, task
):
    db.list_chat_tasks.return_value = [task]

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    db.update_expert_task.assert_not_awaited()


@pytest.mark.parametrize(
    "draft",
    [
        task_draft(
            "user-1",
            "chat-1",
            origin=ExpertTaskOrigin.WAITING,
            title=GETTING_STARTED,
            steps=(),
        ),
        task_draft(
            "user-1",
            "chat-1",
            origin=ExpertTaskOrigin.STARTER,
            title="Plan the offsite",
        ),
    ],
    ids=["getting-started", "starter"],
)
@pytest.mark.parametrize("first", [True, False], ids=["first", "later"])
async def test_a_task_created_with_a_title_of_its_own_keeps_it(
    db, mocker: MockerFixture, draft, first
):
    """Neither the chat's title nor a short title replaces "Getting started"
    or a starter task's picked title as the task is created."""
    if not first:
        db.list_chat_tasks.return_value = [
            make_task(id="task-0", status=ExpertTaskStatus.DONE)
        ]
    chat = mocker.patch.object(titles, "chat_db")
    chat.return_value.get_chat_session_metadata = AsyncMock(
        return_value=MagicMock(title="Scout's First Steps")
    )
    spawn = mocker.patch.object(titles, "spawn_background_task")
    create = AsyncMock(
        side_effect=lambda made: make_task(title=made.title, origin=made.origin)
    )

    task = await titles.create_titled(draft, ask="Which outcome?", create=create)

    [made] = create.await_args_list
    assert task.title == made.args[0].title == draft.title
    spawn.assert_not_called()
    db.update_expert_task.assert_not_awaited()


async def test_the_chat_title_lands_only_on_the_chats_first_task(
    db, tasks_on, first_row
):
    later = make_task(id="task-2", title="New task")
    db.list_chat_tasks.return_value = [
        make_task(title="Weekly digest", status=ExpertTaskStatus.DONE),
        later,
    ]

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    db.update_expert_task.assert_not_awaited()


async def test_the_chat_title_never_lands_on_a_task_that_started_at_a_later_message(
    db, tasks_on, first_row, mocker: MockerFixture
):
    """The chat's title is made from its first message. A first task that
    started at a later one (after a plain question) names its own request,
    so a chat title that lands late leaves it."""
    later = "Compare three invoicing apps for a small studio on price and support"
    db.list_chat_tasks.return_value = [
        make_task(title=fallback_title([], later), start_sequence=2)
    ]
    chat = mocker.patch.object(plain_titles, "chat_db")
    chat.return_value.get_chat_messages_paginated = AsyncMock(
        return_value=MagicMock(messages=[user_row(2, later)])
    )

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    db.update_expert_task.assert_not_awaited()


async def test_a_first_task_at_a_later_message_not_saved_yet_names_its_own_request(
    db, first_row, title_model, title_writes, mocker: MockerFixture
):
    """During the reply the turn's own message may not be saved yet, so the
    task has no start row. Its plain title, cut from that later message, says
    it did not start at the chat's first one: it never takes the chat's
    title, and its short title is asked from its own request."""
    first_row.return_value = user_row(0, QUESTION)
    chat = mocker.patch.object(titles, "chat_db")
    chat.return_value.get_chat_session_metadata = AsyncMock(
        return_value=MagicMock(title="Two And Two")
    )
    draft = task_draft("user-1", "chat-1", title=fallback_title([], LATER))
    create = AsyncMock(side_effect=lambda made: make_task(title=made.title))

    task = await titles.create_titled(draft, ask=LATER, create=create)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    assert draft.start_sequence is None
    [made] = create.await_args_list
    assert task.title == made.args[0].title == fallback_title([], LATER)
    title_model.assert_awaited_once_with(LATER, "user-1", "chat-1")


async def test_a_handed_over_task_and_its_chat_both_take_a_title_that_came_late(
    db, title_model, title_writes, mocker: MockerFixture
):
    """The title call answers near its limit. The chat it runs in and the
    task are both named, never the chat alone, which would leave the two
    on different titles for good."""
    mocker.patch.object(titles.config, "task_title_timeout_s", 0.5)

    async def answers_late(*args: Any) -> Any:
        await asyncio.sleep(0.3)
        return title_answer("Weekly Sales Report")

    title_model.side_effect = answers_late
    claim = mocker.patch.object(
        titles, "update_session_title", AsyncMock(return_value=True)
    )
    chat = mocker.patch.object(titles, "chat_db")
    chat.return_value.get_chat_session_metadata = AsyncMock(
        return_value=MagicMock(title=None)
    )
    written: list[str | None] = []

    async def write(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.3)
        title = kwargs["changes"].title
        written.append(title)
        return make_task(title=title)

    db.update_expert_task.side_effect = write
    given = {
        "origin": ExpertTaskOrigin.HANDOFF,
        "origin_ref": handoff_ref("otto-chat"),
        "from_session_id": "otto-chat",
    }
    draft = task_draft("user-1", "chat-1", title=CUT, steps=(), **given)
    create = AsyncMock(side_effect=lambda made: make_task(title=made.title, **given))

    task = await titles.create_titled(draft, ask=ASK, create=create)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    claim.assert_awaited_once_with(
        "chat-1", "user-1", "Weekly Sales Report", only_if_empty=True
    )
    assert written == ["Weekly Sales Report"]
    assert not titles.short_title_pending(task.id)


async def test_an_untitled_first_task_takes_the_chat_title(db, tasks_on, first_row):
    db.list_chat_tasks.return_value = [make_task(title=UNTITLED)]

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    assert db.update_expert_task.await_args.kwargs["changes"].title == (
        "Client Folders"
    )


async def test_an_off_copy_chat_title_never_reaches_the_task(db, tasks_on, first_row):
    db.list_chat_tasks.return_value = [make_task(title=CUT)]

    await titles.chat_title_landed("chat-1", "user-1", "Agent Builder Setup")

    db.update_expert_task.assert_not_awaited()


@pytest.mark.parametrize("may_be_on, enabled", [(False, True), (True, False)])
async def test_with_tasks_off_the_chat_title_reads_no_task(
    db, first_row, mocker: MockerFixture, may_be_on, enabled
):
    mocker.patch.object(titles, "tasks_may_be_on", return_value=may_be_on)
    mocker.patch.object(titles, "tasks_enabled", AsyncMock(return_value=enabled))

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    db.list_chat_tasks.assert_not_awaited()
    first_row.assert_not_awaited()
    db.update_expert_task.assert_not_awaited()


async def test_a_write_that_raises_is_logged_and_swallowed(
    db, tasks_on, first_row, caplog
):
    db.list_chat_tasks.return_value = [make_task(title=CUT)]
    db.update_expert_task.side_effect = RuntimeError("db down")

    with caplog.at_level(logging.WARNING, logger=titles.logger.name):
        await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    assert "chat's title" in caplog.text


async def test_a_lost_write_reads_the_task_again_and_tries_once_more(
    db, tasks_on, first_row
):
    db.list_chat_tasks.return_value = [make_task(title=CUT, version=1)]
    db.update_expert_task.side_effect = [None, make_task(title="Client Folders")]
    db.get_expert_task.return_value = make_task(title=CUT, version=2)

    await titles.chat_title_landed("chat-1", "user-1", "Client Folders")

    assert [
        c.kwargs["expected_version"] for c in db.update_expert_task.await_args_list
    ] == [1, 2]


async def test_the_short_title_is_the_title_models_answer_cleaned(
    mocker: MockerFixture,
):
    response = title_response('"Client folders."')
    model = mocker.patch.object(
        titles, "_generate_session_title", AsyncMock(return_value=("x", response))
    )
    cost = mocker.patch.object(titles, "_record_title_generation_cost", AsyncMock())

    title = await titles.short_title(ASK, "user-1", "chat-1")

    assert title == "Client folders"
    model.assert_awaited_once_with(ASK, "user-1", "chat-1")
    cost.assert_awaited_once_with(
        response=response, user_id="user-1", session_id="chat-1"
    )


@pytest.mark.parametrize(
    "content",
    [
        "",
        None,
        "Set up an agent",
        "See https://example.com",
        "One two three four five six seven eight nine",
    ],
)
async def test_a_short_title_off_the_rules_is_none(mocker: MockerFixture, content):
    mocker.patch.object(
        titles,
        "_generate_session_title",
        AsyncMock(return_value=("fallback", title_response(content))),
    )
    mocker.patch.object(titles, "_record_title_generation_cost", AsyncMock())

    assert await titles.short_title(ASK, "user-1", "chat-1") is None


async def test_a_short_title_that_fails_is_none_and_records_no_cost(
    mocker: MockerFixture,
):
    mocker.patch.object(
        titles, "_generate_session_title", AsyncMock(return_value=("Plan it", None))
    )
    cost = mocker.patch.object(titles, "_record_title_generation_cost", AsyncMock())

    assert await titles.short_title(ASK, "user-1", "chat-1") is None
    cost.assert_not_awaited()


async def test_a_cost_record_that_fails_still_gives_the_title(mocker: MockerFixture):
    mocker.patch.object(
        titles,
        "_generate_session_title",
        AsyncMock(return_value=("x", title_response("Client folders"))),
    )
    mocker.patch.object(
        titles,
        "_record_title_generation_cost",
        AsyncMock(side_effect=RuntimeError("cost log down")),
    )

    assert await titles.short_title(ASK, "user-1", "chat-1") == "Client folders"


def test_a_title_is_the_fallback_only_while_it_is_the_ask_cut_or_new_task():
    asks = plain_titles.asks_of([user_row(0, ASK)])

    assert plain_titles.is_fallback_title(make_task(title=CUT), asks)
    assert plain_titles.is_fallback_title(make_task(title=UNTITLED), [])
    assert not plain_titles.is_fallback_title(make_task(title="Client folders"), asks)
    assert not plain_titles.is_fallback_title(
        make_task(title=CUT, origin=ExpertTaskOrigin.STARTER), asks
    )
    assert not plain_titles.is_fallback_title(make_task(title=GETTING_STARTED), asks)


def test_work_another_chat_sent_is_read_without_its_notes():
    sent = user_row(
        0,
        "[Delegated task from Otto, a teammate.]\n\n[Context: none]\n\n" + ASK,
        from_session_id="otto-chat",
    )

    assert plain_titles.is_fallback_title(
        make_task(title=CUT), plain_titles.asks_of([sent])
    )
