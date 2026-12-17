"""The contract onboarding calls: what ``start_starter_task`` takes and answers.

Onboarding knows tasks only through this one function, and the call-style
onboarding will call it the same way. These tests pin its arguments, the task
it answers, that a second call answers the first call's task, that a call
made before the chat's first message gets that message as its start on the
first turn, that it is silent while tasks are off, and that it refuses a chat
or an Expert that is not the user's.
"""

import inspect
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from inspect import Parameter

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage

from backend.copilot.tasks import keeper, starter
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.expert_task_models import ExpertTask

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


async def _start(user_id: str, session_id: str, **overrides: str | None):
    arguments: dict[str, str | None] = {
        "title": "Find three venues",
        "prompt": "Find me three venues for the team offsite",
        "expert_id": None,
        "source": "onboarding",
        **overrides,
    }
    return await starter.start_starter_task(
        user_id=user_id, session_id=session_id, **arguments
    )


async def test_it_takes_six_named_arguments_and_answers_a_task_or_none():
    signature = inspect.signature(starter.start_starter_task)

    assert {
        name: (parameter.kind, parameter.annotation)
        for name, parameter in signature.parameters.items()
    } == {
        "user_id": (Parameter.KEYWORD_ONLY, str),
        "session_id": (Parameter.KEYWORD_ONLY, str),
        "title": (Parameter.KEYWORD_ONLY, str),
        "prompt": (Parameter.KEYWORD_ONLY, str),
        "expert_id": (Parameter.KEYWORD_ONLY, str | None),
        "source": (Parameter.KEYWORD_ONLY, str),
    }
    assert signature.return_annotation == ExpertTask | None


async def test_it_answers_the_task_it_stored_for_the_chat(user_id, tasks_on):
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    await PrismaChatMessage.prisma().create(
        data={
            "sessionId": chat_id,
            "role": "user",
            "content": "Find me three venues for the team offsite",
            "sequence": 0,
        }
    )

    task = await _start(user_id, chat_id, expert_id=expert_id)

    assert isinstance(task, ExpertTask)
    assert (
        task.user_id,
        task.session_id,
        task.expert_id,
        task.origin,
        task.origin_ref,
        task.title,
        task.status,
        task.start_sequence,
    ) == (
        user_id,
        chat_id,
        expert_id,
        ExpertTaskOrigin.STARTER,
        starter.STARTER_REF,
        "Find three venues",
        ExpertTaskStatus.WORKING,
        0,
    )
    stored = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert [row.id for row in stored] == [task.id]


async def test_called_before_the_first_message_it_takes_that_message_on_the_first_turn(
    user_id, tasks_on, mocker
):
    """Onboarding marks a row sent as soon as its chat exists, before the
    starter's message is saved: the task has no start until the keeper's
    first run after that message."""
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    chat_id = await new_chat(user_id)
    started_at = datetime.now(UTC)

    task = await _start(user_id, chat_id)
    message = await PrismaChatMessage.prisma().create(
        data={
            "sessionId": chat_id,
            "role": "user",
            "content": "Find me three venues for the team offsite",
            "sequence": 0,
        }
    )
    await PrismaChatMessage.prisma().create(
        data={
            "sessionId": chat_id,
            "role": "assistant",
            "content": "On it.",
            "sequence": 1,
        }
    )
    await keeper.keep_tasks_after_turn(
        keeper.TurnEnd(
            user_id=user_id,
            session_id=chat_id,
            turn_id="turn-1",
            started_at=started_at,
            ended_at=datetime.now(UTC),
            outcome="completed",
        )
    )

    assert task is not None
    assert (task.start_message_id, task.start_sequence) == (None, None)
    [after_turn] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (
        after_turn.id,
        after_turn.origin,
        after_turn.start_message_id,
        after_turn.start_sequence,
    ) == (task.id, ExpertTaskOrigin.STARTER, message.id, 0)


async def test_otto_is_named_by_no_expert(user_id, tasks_on):
    chat_id = await new_chat(user_id)

    task = await _start(user_id, chat_id, expert_id=None)

    assert task is not None and task.expert_id is None


async def test_a_blank_title_is_taken_from_the_prompt(user_id, tasks_on):
    chat_id = await new_chat(user_id)

    task = await _start(user_id, chat_id, title=" ", prompt="Plan my week")

    assert task is not None and task.title == "Plan my week"


async def test_a_second_call_for_the_chat_answers_the_first_task(user_id, tasks_on):
    chat_id = await new_chat(user_id)

    first = await _start(user_id, chat_id)
    again = await _start(user_id, chat_id, title="Something else", source="home")

    assert first is not None and again is not None
    assert (again.id, again.title) == (first.id, "Find three venues")
    assert len(await expert_tasks.list_chat_tasks(chat_id, user_id)) == 1


async def test_with_tasks_off_it_answers_none_and_touches_nothing(user_id, mocker):
    read = mocker.patch.object(starter, "tasks_enabled", return_value=False)
    chat_reads = mocker.patch.object(starter, "first_typed_row")
    task_writes = mocker.patch.object(starter, "expert_tasks_db")
    chat_id = await new_chat(user_id)

    assert await _start(user_id, chat_id) is None

    read.assert_awaited_once_with(user_id)
    chat_reads.assert_not_called()
    task_writes.assert_not_called()


async def test_someone_elses_chat_is_refused(user_id, other_user_id, tasks_on):
    chat_id = await new_chat(other_user_id)

    assert await _start(user_id, chat_id) is None
    assert await expert_tasks.list_chat_tasks(chat_id, other_user_id) == []


async def test_someone_elses_expert_is_refused(user_id, other_user_id, tasks_on):
    chat_id = await new_chat(user_id)
    their_expert = await new_expert(other_user_id)

    assert await _start(user_id, chat_id, expert_id=their_expert) is None
    assert await expert_tasks.list_chat_tasks(chat_id, user_id) == []
