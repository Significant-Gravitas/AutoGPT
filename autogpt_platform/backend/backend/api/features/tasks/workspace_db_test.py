"""The tasks API in a person's organizations, against the real database: Home
shows the tasks of the organization in view, named from its roster; ideas
and the trial's receipt are the person's own, so only their personal Home
shows them; a task of another organization reads as missing, and a chat
outside the workspace the request names takes no message."""

from datetime import UTC, datetime, timedelta

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatMessage, ExpertTask, TeamMember

from backend.api.features.orgs import team_db
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    new_team_org,
    personal_ctx,
    task_draft,
)
from backend.util.exceptions import NotFoundError

from .chat_send import send_to_chat
from .receipt_fixtures import save_task, save_trial

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _task(
    user_id: str,
    title: str,
    status: ExpertTaskStatus,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    expert_id: str | None = None,
) -> str:
    chat = await new_chat(
        user_id, expert_id, organization_id=organization_id, team_id=team_id
    )
    task_id = await new_task(
        task_draft(user_id, chat, title=title, expert_id=expert_id), status
    )
    if status == ExpertTaskStatus.DONE:
        await ExpertTask.prisma().update(
            where={"id": task_id}, data={"finishedAt": datetime.now(UTC)}
        )
    return task_id


async def _feed(
    client_for, user_id: str, org_id: str | None = None, team_id: str | None = None
) -> dict:
    async with client_for(user_id, org_id, team_id) as client:
        response = await client.get("/api/tasks/home")
    assert response.status_code == 200, response.text
    return response.json()


def _titles(feed: dict) -> set[str]:
    return {
        *(card["task"]["title"] for card in feed["cards"]),
        *(view["title"] for view in feed["in_motion"]),
        *(view["title"] for view in feed["finished"]),
    }


async def test_home_shows_only_the_tasks_of_the_organization_in_view(
    user_id, client_for, tasks_on
):
    org_id, team_id = await new_team_org(user_id)
    for status in (ExpertTaskStatus.NEEDS_YOU, ExpertTaskStatus.DONE):
        await _task(user_id, f"Mine {status.value}", status)
        await _task(
            user_id,
            f"Acme {status.value}",
            status,
            organization_id=org_id,
            team_id=team_id,
        )

    personal = await _feed(client_for, user_id)
    acme = await _feed(client_for, user_id, org_id)

    assert _titles(personal) == {"Mine NEEDS_YOU", "Mine DONE"}
    assert _titles(acme) == {"Acme NEEDS_YOU", "Acme DONE"}
    assert personal["finished_this_week"] == acme["finished_this_week"] == 1


async def test_a_team_in_view_shows_its_tasks_and_the_organization_all_of_them(
    user_id, client_for, tasks_on
):
    """With no team in view, Home is the organization's: its own space and
    every team the person is in. With a team in view, that team only, so
    every card it shows can be acted on there."""
    org_id, team_id = await new_team_org(user_id)
    in_team = await _task(
        user_id,
        "In the team",
        ExpertTaskStatus.NEEDS_YOU,
        organization_id=org_id,
        team_id=team_id,
    )
    await _task(
        user_id,
        "In the organization",
        ExpertTaskStatus.NEEDS_YOU,
        organization_id=org_id,
    )

    whole = await _feed(client_for, user_id, org_id)
    team = await _feed(client_for, user_id, org_id, team_id)
    async with client_for(user_id, org_id, team_id) as client:
        skipped = await client.post(f"/api/tasks/{in_team}/skip")

    assert _titles(whole) == {"In the team", "In the organization"}
    assert _titles(team) == {"In the team"}
    assert skipped.status_code == 200, skipped.text


async def test_home_names_the_experts_of_the_organization_in_view(
    user_id, client_for, tasks_on
):
    org_id, team_id = await new_team_org(user_id)
    expert_id = await new_expert(user_id, org_id, team_id)
    await _task(
        user_id,
        "Draft the launch note",
        ExpertTaskStatus.NEEDS_YOU,
        organization_id=org_id,
        team_id=team_id,
        expert_id=expert_id,
    )

    acme = await _feed(client_for, user_id, org_id)

    [card] = acme["cards"]
    assert card["expert"]["id"] == expert_id and card["expert"]["name"] == "Scout"
    assert expert_id in {row["expert"]["id"] for row in acme["team"] if row["expert"]}


async def test_home_names_the_team_of_each_tasks_chat(user_id, client_for, tasks_on):
    """Home's cards and a teammate's working rows say which organization and
    team their chat is in, so opening one switches there."""
    org_id, _ = await new_team_org(user_id)
    beta = await team_db.create_team(org_id, "Beta", user_id)
    expert_id = await new_expert(user_id, org_id, beta.id)
    for title, status in (
        ("Draft the launch note", ExpertTaskStatus.NEEDS_YOU),
        ("Read the signups", ExpertTaskStatus.WORKING),
    ):
        await _task(
            user_id,
            title,
            status,
            organization_id=org_id,
            team_id=beta.id,
            expert_id=expert_id,
        )

    acme = await _feed(client_for, user_id, org_id)

    [card] = acme["cards"]
    assert (card["task"]["organization_id"], card["task"]["team_id"]) == (
        org_id,
        beta.id,
    )
    [row] = [
        row for row in acme["team"] if (row["expert"] or {}).get("id") == expert_id
    ]
    [working] = row["working_tasks"]
    assert (working["organization_id"], working["team_id"]) == (org_id, beta.id)


async def test_a_pointer_to_a_chat_in_another_team_names_it_until_it_is_closed_off(
    user_id, client_for, tasks_on
):
    """Work handed from a chat in one team to an Expert in another shows as a
    pointer naming the other team's chat; once the person is no longer in
    that team, they cannot open it, and the pointer is left out."""
    org_id, team_id = await new_team_org(user_id)
    beta = await team_db.create_team(org_id, "Beta", user_id)
    otto_chat = await new_chat(user_id, organization_id=org_id, team_id=team_id)
    expert_id = await new_expert(user_id, org_id, beta.id)
    beta_chat = await new_chat(
        user_id, expert_id, organization_id=org_id, team_id=beta.id
    )
    pointer = await new_task(
        task_draft(user_id, beta_chat, expert_id=expert_id, from_session_id=otto_chat)
    )

    async with client_for(user_id, org_id, team_id) as client:
        shown = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()
        await TeamMember.prisma().update_many(
            where={"teamId": beta.id, "userId": user_id}, data={"status": "REMOVED"}
        )
        closed_off = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()

    [view] = shown["pointers"]
    assert view["id"] == pointer
    assert (view["organization_id"], view["team_id"]) == (org_id, beta.id)
    assert closed_off["pointers"] == []


async def test_ideas_show_only_on_the_personal_home(user_id, client_for, tasks_on):
    org_id, _ = await new_team_org(user_id)

    personal = await _feed(client_for, user_id)
    acme = await _feed(client_for, user_id, org_id)

    assert personal["idea"] is not None
    assert acme["idea"] is None and acme["other_ideas"] == []


async def test_the_trial_receipt_shows_only_on_the_personal_home(
    user_id, client_for, tasks_on
):
    await save_trial(user_id, ends_in=timedelta(hours=6))
    await save_task(user_id, ExpertTaskStatus.DONE, finishedAt=datetime.now(UTC))
    org_id, _ = await new_team_org(user_id)

    personal = await _feed(client_for, user_id)
    acme = await _feed(client_for, user_id, org_id)

    assert personal["receipt"] is not None and personal["receipt"]["finished"] == 1
    assert acme["receipt"] is None


async def test_the_personal_receipt_and_repeats_leave_out_another_organizations(
    user_id, client_for, tasks_on
):
    await save_trial(user_id, ends_in=timedelta(hours=6))
    await save_task(
        user_id, ExpertTaskStatus.DONE, title="Mine", finishedAt=datetime.now(UTC)
    )
    org_id, team_id = await new_team_org(user_id)
    for status in (ExpertTaskStatus.DONE, ExpertTaskStatus.SCHEDULED):
        await _task(
            user_id,
            f"Acme {status.value}",
            status,
            organization_id=org_id,
            team_id=team_id,
        )

    personal = await _feed(client_for, user_id)
    acme = await _feed(client_for, user_id, org_id)

    receipt = personal["receipt"]
    assert (receipt["finished"], receipt["scheduled"], receipt["started"]) == (1, 0, 1)
    assert [view["title"] for view in receipt["finished_tasks"]] == ["Mine"]
    assert receipt["scheduled_tasks"] == [] and personal["scheduled"] == []
    assert [view["title"] for view in acme["scheduled"]] == ["Acme SCHEDULED"]


async def test_a_task_of_another_organization_reads_as_missing(
    user_id, client_for, tasks_on
):
    org_id, team_id = await new_team_org(user_id)
    task_id = await _task(
        user_id,
        "Draft the launch note",
        ExpertTaskStatus.NEEDS_YOU,
        organization_id=org_id,
        team_id=team_id,
    )

    async with client_for(user_id) as client:
        missing = [
            (await client.get(f"/api/tasks/{task_id}")).status_code,
            (await client.post(f"/api/tasks/{task_id}/skip")).status_code,
            (await client.post(f"/api/tasks/{task_id}/stop-tracking")).status_code,
        ]
    async with client_for(user_id, org_id) as client:
        found = (await client.get(f"/api/tasks/{task_id}")).status_code

    assert missing == [404, 404, 404] and found == 200
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.status == ExpertTaskStatus.NEEDS_YOU
    assert task.skipped_at is None


async def test_a_home_answer_to_a_chat_outside_the_workspace_is_refused(user_id):
    """The chat is looked up in the workspace the request names, so a Home in
    the personal organization sends nothing to a chat in a team one."""
    org_id, team_id = await new_team_org(user_id)
    chat = await new_chat(user_id, organization_id=org_id, team_id=team_id)

    with pytest.raises(NotFoundError):
        await send_to_chat(
            user_id=user_id,
            session_id=chat,
            message="Yes, go ahead",
            message_id="home-answer-1",
            ctx=await personal_ctx(user_id),
        )

    assert await ChatMessage.prisma().count(where={"sessionId": chat}) == 0
