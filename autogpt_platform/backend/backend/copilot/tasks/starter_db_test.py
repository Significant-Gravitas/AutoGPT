"""Tasks a person starts on purpose: a starter task, a tracked chat."""

from collections.abc import AsyncIterator
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession

from backend.copilot.tasks import starter
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def other_user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def tasks_on(mocker):
    return mocker.patch.object(starter, "tasks_enabled", return_value=True)


@pytest.fixture
def tasks_off(mocker):
    mocker.patch.object(starter, "tasks_enabled", return_value=False)
    return mocker.patch.object(starter, "expert_tasks_db")


async def _say(session_id: str, sequence: int, role: str, text: str) -> None:
    await PrismaChatMessage.prisma().create(
        data={
            "sessionId": session_id,
            "role": role,
            "content": text,
            "sequence": sequence,
        }
    )


async def test_a_starter_task_starts_once_for_its_chat(user_id, tasks_on):
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    await _say(chat_id, 0, "user", "Find me three venues")

    kwargs = dict(
        user_id=user_id,
        session_id=chat_id,
        title="Find three venues",
        prompt="Find me three venues",
        expert_id=expert_id,
        source="onboarding",
    )
    first = await starter.start_starter_task(**kwargs)
    again = await starter.start_starter_task(**kwargs)

    assert first is not None and again is not None and first.id == again.id
    assert (first.origin, first.title, first.expert_id, first.start_sequence) == (
        ExpertTaskOrigin.STARTER,
        "Find three venues",
        expert_id,
        0,
    )


async def test_a_starter_task_without_a_title_is_named_by_its_prompt(user_id, tasks_on):
    chat_id = await new_chat(user_id)

    task = await starter.start_starter_task(
        user_id=user_id,
        session_id=chat_id,
        title="  ",
        prompt="Summarise my inbox every morning",
        expert_id=None,
        source="home",
    )

    assert task is not None and task.title == "Summarise my inbox every morning"


async def test_a_starter_task_in_someone_elses_chat_is_refused(
    user_id, other_user_id, tasks_on
):
    chat_id = await new_chat(other_user_id)

    task = await starter.start_starter_task(
        user_id=user_id,
        session_id=chat_id,
        title="Mine now",
        prompt="x",
        expert_id=None,
        source="home",
    )

    assert task is None
    assert await expert_tasks.list_chat_tasks(chat_id, other_user_id) == []


async def test_tracking_a_chat_names_the_task_by_its_last_ask(user_id, tasks_on):
    chat_id = await new_chat(user_id)
    await _say(chat_id, 0, "user", "Hi")
    await _say(chat_id, 1, "assistant", "Hello")
    await _say(chat_id, 2, "user", "Keep an eye on the supplier quotes")
    await _say(chat_id, 3, "assistant", "Will do")

    task = await starter.track_chat(user_id=user_id, session_id=chat_id)
    again = await starter.track_chat(user_id=user_id, session_id=chat_id)

    assert task is not None and again is not None and task.id == again.id
    assert (task.origin, task.status, task.title, task.start_sequence) == (
        ExpertTaskOrigin.TRACKED,
        ExpertTaskStatus.WORKING,
        "Keep an eye on the supplier quotes",
        2,
    )
    assert task.last_sequence == 3


async def test_tracking_from_the_chat_that_handed_it_out_points_back_there(
    user_id, tasks_on
):
    otto_chat = await new_chat(user_id)
    expert_chat = await new_chat(user_id, await new_expert(user_id))
    await _say(expert_chat, 0, "user", "Follow up with the quote requests")

    task = await starter.track_chat(
        user_id=user_id, session_id=expert_chat, from_session_id=otto_chat
    )

    assert task is not None and task.from_session_id == otto_chat
    pointers = await expert_tasks.list_pointer_tasks(otto_chat, user_id)
    assert [pointer.id for pointer in pointers] == [task.id]


async def test_tracking_again_after_a_stop_starts_a_new_task(user_id, tasks_on):
    """Nothing new said since the stop: the stopped task stays stopped and
    tracking starts a new one."""
    chat_id = await new_chat(user_id)
    await _say(chat_id, 0, "user", "Keep an eye on the supplier quotes")
    first = await starter.track_chat(user_id=user_id, session_id=chat_id)
    assert first is not None
    await expert_tasks.cancel_chat_tasks(user_id, [chat_id], "untracked")

    again = await starter.track_chat(user_id=user_id, session_id=chat_id)
    twice = await starter.track_chat(user_id=user_id, session_id=chat_id)

    assert again is not None and again.id != first.id
    assert again.status == ExpertTaskStatus.WORKING
    assert twice is not None and twice.id == again.id


async def test_tracking_someone_elses_chat_is_refused(user_id, other_user_id, tasks_on):
    chat_id = await new_chat(other_user_id)

    assert await starter.track_chat(user_id=user_id, session_id=chat_id) is None


@pytest.mark.parametrize("call", ["start", "track"])
async def test_with_tasks_off_nothing_is_read_or_written(user_id, tasks_off, call):
    chat_id = await new_chat(user_id)

    if call == "start":
        task = await starter.start_starter_task(
            user_id=user_id,
            session_id=chat_id,
            title="x",
            prompt="x",
            expert_id=None,
            source="home",
        )
    else:
        task = await starter.track_chat(user_id=user_id, session_id=chat_id)

    assert task is None
    tasks_off.assert_not_called()
    assert isinstance(tasks_off, MagicMock)


async def test_a_chat_with_a_teams_expert_is_never_tracked(user_id, tasks_on):
    """A team's expert works alone in the member's chat; its work keeps no
    task of theirs."""
    chat_id = await new_chat(user_id)
    await PrismaChatSession.prisma().update(
        where={"id": chat_id}, data={"metadata": SafeJson({"team_expert": True})}
    )
    await _say(chat_id, 0, "user", "Keep an eye on the supplier quotes")

    assert await starter.track_chat(user_id=user_id, session_id=chat_id) is None
    assert await expert_tasks.list_chat_tasks(chat_id, user_id) == []
