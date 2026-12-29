"""The keeper keeps tasks only for the creator's own turns, and never in a
team's chat (against the real Postgres)."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import ExpertTask as PrismaExpertTask
from pytest_mock import MockerFixture

from backend.copilot import turn_queue
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    at,
    save_rows,
    todo_call,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_db_test import _ended, _turn
from backend.copilot.tasks.start import ChatRead
from backend.data.expert_task_fixtures import task_user
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def creator() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def guest() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(keeper, "tasks_enabled", AsyncMock(return_value=True))


@pytest.fixture
def delivered(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(keeper, "log_delivered", AsyncMock())


async def _chat(user_id: str, **metadata: object) -> str:
    """A chat of *user_id*'s where a to-do list went through."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "metadata": SafeJson(metadata),
        }
    )
    await save_rows(
        row.id,
        [
            user_row(0, "Email the three venues"),
            *todo_call(1, "todo-1", ("Draft", "in_progress"), ("Send", "pending")),
            assistant_row(3, "Drafting now."),
        ],
    )
    return row.id


async def _tasks_of(chat_id: str) -> int:
    return await PrismaExpertTask.prisma().count(where={"sessionId": chat_id})


async def test_the_creators_own_turn_keeps_its_task(creator):
    chat_id = await _chat(creator)

    await keep_tasks_after_turn(_turn(creator, chat_id))

    assert await _tasks_of(chat_id) == 1


async def test_a_turn_another_participant_sent_writes_no_task(
    creator, guest, mocker: MockerFixture
):
    """A task is its creator's own; in a chat others take part in, their turns
    touch none. The chat read is the creator's here, so only the check on
    whose turn it is keeps the task from starting."""
    chat_id = await _chat(creator)
    read_chat = keeper.read_chat

    async def read_as_creator(turn: TurnEnd, **kwargs) -> ChatRead | None:
        return await read_chat(turn.model_copy(update={"user_id": creator}), **kwargs)

    mocker.patch.object(keeper, "read_chat", side_effect=read_as_creator)

    await keep_tasks_after_turn(_turn(guest, chat_id))

    assert await _tasks_of(chat_id) == 0


async def test_a_participants_own_to_do_list_never_reaches_the_creators_task(
    creator, guest
):
    """Another participant's turn runs no keeper, so the chat's reading point
    stays put: the creator's next turn reads past it, and the participant's
    rows must neither start a task nor replace the open task's steps."""
    chat_id = await _chat(creator)
    await keep_tasks_after_turn(_turn(creator, chat_id, ended_at=_ended(3)))
    [first] = await PrismaExpertTask.prisma().find_many(where={"sessionId": chat_id})
    await save_rows(
        chat_id,
        [
            user_row(4, "Book a caterer too").model_copy(
                update={"author_user_id": guest}
            ),
            *todo_call(5, "todo-2", ("Book a caterer", "in_progress")),
            assistant_row(7, "Booking the caterer."),
            user_row(8, "How is it going?"),
            assistant_row(9, "Still drafting."),
        ],
    )

    await keep_tasks_after_turn(
        _turn(creator, chat_id, turn_id="turn-2", started_at=at(8))
    )

    [task] = await PrismaExpertTask.prisma().find_many(where={"sessionId": chat_id})
    assert task.id == first.id
    assert [step["name"] for step in task.steps] == ["Draft", "Send"]


async def test_a_read_that_starts_inside_a_participants_turn_leaves_it_out(
    creator, guest
):
    """A read can begin partway through another participant's turn (a task
    that lags, or a turn longer than one read). Its leading rows are that
    turn's, whose sender the user row before them names."""
    chat_id = await _chat(creator)
    await keep_tasks_after_turn(_turn(creator, chat_id, ended_at=_ended(3)))
    await PrismaChatSession.prisma().update(
        where={"id": chat_id}, data={"isMultiplayer": True}
    )
    await save_rows(
        chat_id,
        [
            user_row(4, "Can you help me plan lunch?").model_copy(
                update={"author_user_id": guest}
            ),
            assistant_row(5, "Sure."),
            *todo_call(6, "todo-2", ("Book a caterer", "in_progress")),
            assistant_row(8, "Booking the caterer."),
            user_row(9, "How is it going?").model_copy(
                update={"author_user_id": creator}
            ),
            assistant_row(10, "Still drafting."),
        ],
    )
    await PrismaExpertTask.prisma().update_many(
        where={"sessionId": chat_id}, data={"lastSequence": 5}
    )

    await keep_tasks_after_turn(
        _turn(creator, chat_id, turn_id="turn-2", started_at=at(9))
    )

    [task] = await PrismaExpertTask.prisma().find_many(where={"sessionId": chat_id})
    assert [step["name"] for step in task.steps] == ["Draft", "Send"]


async def test_a_participants_follow_up_mid_turn_stays_theirs(creator, guest):
    """A follow-up sent while a turn runs is saved with no author. The guest's
    follow-up, and the to-do list after it, are still the guest's turn."""
    chat_id = await _chat(creator)
    await keep_tasks_after_turn(_turn(creator, chat_id, ended_at=_ended(3)))
    await save_rows(
        chat_id,
        [
            user_row(4, "Can you help me plan lunch?").model_copy(
                update={"author_user_id": guest}
            ),
            assistant_row(5, "Sure."),
            user_row(6, "Book a caterer too"),
            *todo_call(7, "todo-2", ("Book a caterer", "in_progress")),
            assistant_row(9, "Booking the caterer."),
            user_row(10, "How is it going?").model_copy(
                update={"author_user_id": creator}
            ),
            assistant_row(11, "Still drafting."),
        ],
    )

    await keep_tasks_after_turn(
        _turn(creator, chat_id, turn_id="turn-2", started_at=at(10))
    )

    [task] = await PrismaExpertTask.prisma().find_many(where={"sessionId": chat_id})
    assert [step["name"] for step in task.steps] == ["Draft", "Send"]


async def test_the_creators_queued_row_after_a_participants_turn_is_kept(
    creator, guest
):
    """A turn that waited in the queue saves its row with no author before
    the turn starts. After another participant's named turn, that row is
    still the creator's: the turn it starts is theirs, so the keeper reads it
    (here, the creator's answer to their task's question)."""
    chat_id = await _chat(creator)
    await keep_tasks_after_turn(_turn(creator, chat_id, ended_at=_ended(3)))
    await save_rows(
        chat_id,
        [
            user_row(4, "Can you help me plan lunch?").model_copy(
                update={"author_user_id": guest}
            ),
            assistant_row(5, "Sure."),
            user_row(6, "Yes, send the drafts"),
            assistant_row(7, "Sending them now."),
        ],
    )
    turn = _turn(
        creator,
        chat_id,
        turn_id="turn-2",
        started_at=at(7),
        own_row_id=f"{chat_id}:msg-6",
    )

    read = await keeper.read_chat(turn, watermark=3, has_task=True)

    assert read is not None
    assert [row.sequence for row in read.rows] == [6, 7]


async def test_the_creators_queued_row_names_them_after_a_participants_turn(
    creator, guest
):
    """A turn that waited in the queue saves its row before the turn starts,
    with no author as dev saves it, under the creator's usage. After another
    participant's named turn, the keeper reads that row as the creator's even
    when the turn cannot say which row it answers."""
    chat_id = await _chat(creator)
    await keep_tasks_after_turn(_turn(creator, chat_id, ended_at=_ended(3)))
    await save_rows(
        chat_id,
        [
            user_row(4, "Can you help me plan lunch?").model_copy(
                update={"author_user_id": guest}
            ),
            assistant_row(5, "Sure."),
        ],
    )
    organization_id, team_id = await tenancy_for_new_row(creator, None)
    queued = await turn_queue.enqueue_turn(
        user_id=creator,
        session_id=chat_id,
        organization_id=organization_id,
        team_id=team_id,
        message="Yes, send the drafts",
    )
    assert queued is not None and queued.sequence == 6
    await PrismaChatMessage.prisma().update(
        where={"id": queued.id}, data={"createdAt": at(6)}
    )
    await save_rows(chat_id, [assistant_row(7, "Sending them now.")])
    turn = _turn(creator, chat_id, turn_id="turn-2", started_at=at(7))

    read = await keeper.read_chat(turn, watermark=3, has_task=True)

    assert read is not None
    assert [row.sequence for row in read.rows] == [6, 7]


async def test_a_participants_queued_turn_stays_theirs(
    creator, guest, mocker: MockerFixture
):
    """Another participant's turn that waited in the queue is saved with no
    author, as dev saves it, under their usage: it and the to-do list after
    it are theirs, so the creator's next turn neither reads nor ties them."""
    # Who may take part in the chat is the chat route's check, not this one's.
    mocker.patch.object(turn_queue, "require_exact_chat_session_scope", AsyncMock())
    chat_id = await _chat(creator)
    await keep_tasks_after_turn(_turn(creator, chat_id, ended_at=_ended(3)))
    organization_id, team_id = await tenancy_for_new_row(guest, None)
    queued = await turn_queue.enqueue_turn(
        user_id=guest,
        session_id=chat_id,
        organization_id=organization_id,
        team_id=team_id,
        message="Book a caterer too",
    )
    assert queued is not None and queued.sequence == 4
    await PrismaChatMessage.prisma().update(
        where={"id": queued.id}, data={"createdAt": at(4)}
    )
    await save_rows(
        chat_id,
        [
            *todo_call(5, "todo-2", ("Book a caterer", "in_progress")),
            assistant_row(7, "Booking the caterer."),
            user_row(8, "How is it going?").model_copy(
                update={"author_user_id": creator}
            ),
            assistant_row(9, "Still drafting."),
        ],
    )
    turn = _turn(creator, chat_id, turn_id="turn-2", started_at=at(8))

    read = await keeper.read_chat(turn, watermark=3, has_task=True)

    assert read is not None
    assert [row.sequence for row in read.rows] == [8, 9]


@pytest.mark.parametrize(
    "metadata",
    [
        {"team_expert": True},
        {"team_expert": True, "team_routine_id": "routine-1"},
    ],
    ids=["a chat with a team's expert", "a run of its routine"],
)
async def test_a_turn_in_a_teams_chat_writes_no_task(creator, delivered, metadata):
    chat_id = await _chat(creator, **metadata)

    await keep_tasks_after_turn(_turn(creator, chat_id, scheduled=True))

    assert await _tasks_of(chat_id) == 0
    delivered.assert_not_awaited()


async def test_a_run_of_a_teams_routine_reads_nothing(creator, delivered, tasks_on):
    """Known from the scheduled turn alone, before the switch or the chat is
    read: its routine is the team's, which no task of the person's follows."""
    chat_id = await _chat(creator)

    await keep_tasks_after_turn(
        _turn(
            creator,
            chat_id,
            scheduled=True,
            routine_id="routine-1",
            team_expert_id="expert-1",
        )
    )

    assert await _tasks_of(chat_id) == 0
    tasks_on.assert_not_awaited()
    delivered.assert_not_awaited()
