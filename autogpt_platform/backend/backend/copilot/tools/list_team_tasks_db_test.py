"""``list_team_tasks``: Otto reads the team's task records, never their chats
(against the real Postgres)."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus

from backend.copilot.model import ChatSession
from backend.copilot.tools import list_team_tasks
from backend.copilot.tools.list_team_tasks import ListTeamTasksTool
from backend.copilot.tools.models import ErrorResponse, TeamTasksResponse
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_team_org,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import ExpertTaskChanges

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(list_team_tasks, "tasks_enabled", return_value=True)


async def _list(
    user_id: str, organization_id: str | None = None, team_id: str | None = None
):
    session = ChatSession.new(
        user_id=user_id,
        dry_run=False,
        organization_id=organization_id,
        team_id=team_id,
    )
    return await ListTeamTasksTool()._execute(user_id=user_id, session=session)


async def test_otto_sees_each_experts_tasks_and_its_own(user_id):
    expert_id = await new_expert(user_id)
    expert_chat = await new_chat(user_id, expert_id)
    otto_chat = await new_chat(user_id)
    await expert_tasks.create_expert_task(
        task_draft(
            user_id,
            expert_chat,
            title="Book the venue",
            expert_id=expert_id,
            waiting_on="Your OK on 1 action",
            status=ExpertTaskStatus.NEEDS_YOU,
        )
    )
    done = await expert_tasks.create_expert_task(
        task_draft(user_id, otto_chat, title="Draft the agenda")
    )
    await expert_tasks.update_expert_task(
        done.id,
        user_id,
        expected_version=done.version,
        changes=ExpertTaskChanges(status=ExpertTaskStatus.DONE),
        events=[],
    )

    result = await _list(user_id)

    assert isinstance(result, TeamTasksResponse)
    by_title = {task.title: task for task in result.tasks}
    assert by_title["Book the venue"].expert_name == "Scout"
    assert by_title["Book the venue"].status == "NEEDS_YOU"
    assert by_title["Book the venue"].waiting_on == "Your OK on 1 action"
    assert by_title["Draft the agenda"].expert_name == "Otto"
    assert by_title["Draft the agenda"].status == "DONE"
    assert '"Book the venue" (Scout): Needs you' in result.message


@pytest.mark.parametrize(
    "in_team", [True, False], ids=["in a team's chat", "in the organization's"]
)
async def test_a_chat_in_a_team_organization_lists_only_that_organizations_tasks(
    in_team: bool,
):
    """As Home does for the workspace in view: a person's task in their
    personal organization is not the team's."""
    async with task_user() as person:
        org_id, team_id = await new_team_org(person)
        personal = await new_chat(person)
        acme = await new_chat(person, organization_id=org_id, team_id=team_id)
        await expert_tasks.create_expert_task(
            task_draft(person, personal, title="Plan my holiday")
        )
        await expert_tasks.create_expert_task(
            task_draft(person, acme, title="Ship the launch")
        )

        result = await _list(person, org_id, team_id if in_team else None)

    assert isinstance(result, TeamTasksResponse)
    assert [task.title for task in result.tasks] == ["Ship the launch"]


async def test_another_users_tasks_are_never_listed(user_id):
    async with task_user() as other:
        chat = await new_chat(other)
        await expert_tasks.create_expert_task(
            task_draft(other, chat, title="Not yours")
        )

        result = await _list(user_id)

    assert isinstance(result, TeamTasksResponse)
    assert "Not yours" not in [task.title for task in result.tasks]


async def test_a_team_with_no_tasks_says_so():
    async with task_user() as fresh:
        result = await _list(fresh)

    assert isinstance(result, TeamTasksResponse)
    assert result.tasks == []
    assert "No tasks" in result.message


async def test_with_tasks_off_nothing_is_read(user_id, tasks_on):
    tasks_on.return_value = False

    assert isinstance(await _list(user_id), ErrorResponse)
