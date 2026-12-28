"""Give a task to another Expert, against the real database."""

from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession

from backend.api.features.orgs import team_db
from backend.copilot import db as chat_db
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import kickoff_row, onboarding_card
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.data import expert_tasks, tenancy
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    new_team_org,
    task_draft,
)
from backend.data.expert_task_models import ExpertTaskLinkDraft
from backend.util.json import SafeJson

from . import chat_send, reassign

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _task(user_id: str, chat: str, status=ExpertTaskStatus.WORKING, **fields):
    return await new_task(task_draft(user_id, chat, **fields), status)


async def test_give_it_to_someone_else_moves_the_task(
    user_id, client_for, tasks_on, mocker
):
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    max_chat = await new_chat(user_id, max_id)
    task_id = await _task(
        user_id,
        max_chat,
        ExpertTaskStatus.STUCK,
        expert_id=max_id,
        from_session_id=otto_chat,
    )
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )
        pointers = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()

    moved = response.json()
    assert response.status_code == 200, response.text
    assert moved["expert"]["id"] == remy_id and moved["origin"] == "HANDOFF"
    assert moved["session_id"] not in (max_chat, otto_chat)
    assert moved["from_session_id"] == otto_chat
    assert send.await_args.kwargs["session_id"] == moved["session_id"]
    old = await expert_tasks.get_expert_task(task_id, user_id)
    assert old is not None and old.status == ExpertTaskStatus.CANCELLED
    assert {view["id"] for view in pointers["pointers"]} == {task_id, moved["id"]}
    open_pointers = [v for v in pointers["pointers"] if v["status"] != "CANCELLED"]
    assert [v["id"] for v in open_pointers] == [moved["id"]]
    [closed] = [v for v in pointers["pointers"] if v["id"] == task_id]
    assert closed["cancel_reason"] == "reassigned"
    new_chat_row = await ChatSession.prisma().find_unique(
        where={"id": moved["session_id"]}
    )
    assert new_chat_row is not None
    assert closed["moved_to"] == {
        "task_id": moved["id"],
        "session_id": moved["session_id"],
        "organization_id": new_chat_row.organizationId,
        "team_id": new_chat_row.teamId,
        "expert_id": remy_id,
        "expert_name": "Scout",
    }


async def test_an_opening_question_given_to_someone_else_says_where_it_went(
    user_id, client_for, tasks_on, mocker
):
    """An Expert's opening question handed to a teammate stays in its chat
    as a closed card pointing to the new owner; it was not closed quietly."""
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    max_chat = await new_chat(user_id, max_id)
    kickoff = [kickoff_row(0, max_id), *onboarding_card(1, "card")]
    await turn_ends(user_id, max_chat, 1, kickoff)
    [task] = await expert_tasks.list_chat_tasks(max_chat, user_id)
    mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task.id}/reassign", json={"expert_id": remy_id}
        )
        listed = (await client.get(f"/api/tasks/chat/{max_chat}")).json()

    assert response.status_code == 200, response.text
    [view] = listed["tasks"]
    assert (view["id"], view["cancel_reason"]) == (task.id, "reassigned")
    assert view["moved_to"]["task_id"] == response.json()["id"]
    assert view["moved_to"]["expert_id"] == remy_id


async def test_a_moved_task_keeps_its_chats_approval_mode(
    user_id, client_for, tasks_on, mocker
):
    """An Ask-first chat cannot hand its work to a chat that runs it unasked."""
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    max_chat = await new_chat(user_id, max_id)
    await ChatSession.prisma().update(
        where={"id": max_chat},
        data={"metadata": SafeJson({"autopilot_mode": "ask_first"})},
    )
    task_id = await _task(user_id, max_chat, ExpertTaskStatus.STUCK, expert_id=max_id)
    mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )

    assert response.status_code == 200, response.text
    moved_chat = await chat_db.get_chat_session_metadata(response.json()["session_id"])
    assert moved_chat is not None
    assert moved_chat.metadata.autopilot_mode == "ask_first"


async def test_a_task_in_a_team_moves_to_an_expert_of_that_team(
    user_id, client_for, tasks_on, mocker
):
    """Seen from a team's Home, the task goes to the person's Expert in the
    same team: the new chat is made in the old chat's organization and team,
    where the moved task's links open, and the handover message reaches it."""
    org_id, team_id = await new_team_org(user_id)
    max_id = await new_expert(user_id, org_id, team_id)
    remy_id = await new_expert(user_id, org_id, team_id)
    max_chat = await new_chat(user_id, max_id, organization_id=org_id, team_id=team_id)
    task_id = await _task(user_id, max_chat, ExpertTaskStatus.STUCK, expert_id=max_id)
    mocker.patch.object(chat_send, "_admit", new=AsyncMock())
    start = mocker.patch.object(
        chat_send, "_start_turn", new=AsyncMock(return_value="turn-1")
    )

    async with client_for(user_id, org_id, team_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )

    assert response.status_code == 200, response.text
    new_chat_id = response.json()["session_id"]
    assert start.await_args.args[0].session_id == new_chat_id
    new_row = await ChatSession.prisma().find_unique(where={"id": new_chat_id})
    assert new_row is not None
    assert (new_row.organizationId, new_row.teamId) == (org_id, team_id)
    assert response.json()["organization_id"] == org_id
    assert response.json()["team_id"] == team_id
    old = await expert_tasks.get_expert_task(task_id, user_id)
    assert old is not None and old.status == ExpertTaskStatus.CANCELLED


async def test_a_task_moves_to_an_expert_of_another_team_of_its_organization(
    user_id, client_for, tasks_on, mocker
):
    """Given to the person's Expert in another team of the organization, from
    a team's Home, the task moves: the new chat is made in that Expert's team,
    the handover message reaches it there, and the moved task and the old
    card's notice name the new chat's organization and team, so their links
    open it where it is."""
    org_id, team_id = await new_team_org(user_id)
    beta = await team_db.create_team(org_id, "Beta", user_id)
    max_id = await new_expert(user_id, org_id, team_id)
    remy_id = await new_expert(user_id, org_id, beta.id)
    max_chat = await new_chat(user_id, max_id, organization_id=org_id, team_id=team_id)
    task_id = await _task(user_id, max_chat, ExpertTaskStatus.STUCK, expert_id=max_id)
    mocker.patch.object(chat_send, "_admit", new=AsyncMock())
    start = mocker.patch.object(
        chat_send, "_start_turn", new=AsyncMock(return_value="turn-1")
    )

    async with client_for(user_id, org_id, team_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )
        listed = (await client.get(f"/api/tasks/chat/{max_chat}")).json()

    assert response.status_code == 200, response.text
    moved = response.json()
    assert start.await_args.args[0].session_id == moved["session_id"]
    new_row = await ChatSession.prisma().find_unique(where={"id": moved["session_id"]})
    assert new_row is not None
    assert (new_row.organizationId, new_row.teamId) == (org_id, beta.id)
    assert (moved["organization_id"], moved["team_id"]) == (org_id, beta.id)
    [closed] = listed["tasks"]
    assert (closed["organization_id"], closed["team_id"]) == (org_id, team_id)
    assert closed["moved_to"]["session_id"] == moved["session_id"]
    assert closed["moved_to"]["organization_id"] == org_id
    assert closed["moved_to"]["team_id"] == beta.id


async def _refused_move(user_id: str, client_for, mocker, *, running=False, link=None):
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    max_chat = await new_chat(user_id, max_id)
    status = ExpertTaskStatus.SCHEDULED if link else ExpertTaskStatus.NEEDS_YOU
    task_id = await _task(user_id, max_chat, status, expert_id=max_id)
    if running:
        await ChatSession.prisma().update(
            where={"id": max_chat}, data={"chatStatus": "running"}
        )
    if link:
        await expert_tasks.link_task(
            task_id, user_id, ExpertTaskLinkDraft(kind=link, ref_id=f"{link}-1")
        )
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())
    chats_before = await ChatSession.prisma().count(where={"userId": user_id})
    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )
    assert response.status_code == 409, response.text
    send.assert_not_awaited()
    assert await ChatSession.prisma().count(where={"userId": user_id}) == chats_before
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.status == status
    return response.json()["detail"]


async def test_a_task_mid_step_does_not_move(user_id, client_for, tasks_on, mocker):
    detail = await _refused_move(user_id, client_for, mocker, running=True)
    assert "current step" in detail


@pytest.mark.parametrize("kind", ["routine", "followup"])
async def test_a_repeating_task_does_not_move(
    user_id, client_for, tasks_on, mocker, kind
):
    detail = await _refused_move(user_id, client_for, mocker, link=kind)
    assert "repeat" in detail


async def test_an_expert_of_another_organization_does_not_take_the_task(
    user_id, client_for, tasks_on, mocker
):
    """A task moves only within its organization: the person's Expert in
    their team organization is not found for a task in their personal one."""
    max_id = await new_expert(user_id)
    max_chat = await new_chat(user_id, max_id)
    task_id = await _task(user_id, max_chat, ExpertTaskStatus.STUCK, expert_id=max_id)
    org_id, team_id = await new_team_org(user_id)
    elsewhere = await new_expert(user_id, org_id, team_id)
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())
    chats_before = await ChatSession.prisma().count(where={"userId": user_id})

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": elsewhere}
        )

    assert response.status_code == 404, response.text
    send.assert_not_awaited()
    assert await ChatSession.prisma().count(where={"userId": user_id}) == chats_before
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.status == ExpertTaskStatus.STUCK


async def test_an_expert_in_a_team_the_person_may_only_view_does_not_take_the_task(
    user_id, client_for, tasks_on, mocker
):
    """The person may see their Expert in a team they can only look at, but
    cannot run work there: the Expert reads as missing, and no chat is made
    for the task."""
    org_id, team_id = await new_team_org(user_id)
    beta = await team_db.create_team(org_id, "Beta", user_id)
    max_id = await new_expert(user_id, org_id, team_id)
    remy_id = await new_expert(user_id, org_id, beta.id)
    max_chat = await new_chat(user_id, max_id, organization_id=org_id, team_id=team_id)
    task_id = await _task(user_id, max_chat, ExpertTaskStatus.STUCK, expert_id=max_id)
    _only_views(mocker, beta.id)
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())
    chats_before = await ChatSession.prisma().count(where={"userId": user_id})

    async with client_for(user_id, org_id, team_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )

    assert response.status_code == 404, response.text
    send.assert_not_awaited()
    assert await ChatSession.prisma().count(where={"userId": user_id}) == chats_before
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.status == ExpertTaskStatus.STUCK


def _only_views(mocker, team_id: str) -> None:
    """The person's place in *team_id* as one who may only look at it, with
    their roles in its organization: every check of their access there reads
    it so."""
    live = tenancy._get_live_context

    async def viewing(user_id, organization_id, team, client=None):
        context = await live(user_id, organization_id, team, client)
        if context is None or team != team_id:
            return context
        return RequestContext(
            user_id=user_id,
            org_id=organization_id,
            team_id=team,
            is_org_owner=context.is_org_owner,
            is_org_admin=context.is_org_admin,
            is_org_billing_manager=context.is_org_billing_manager,
            is_team_admin=False,
            is_team_billing_manager=False,
            seat_status=context.seat_status,
            org_is_personal=context.org_is_personal,
            team_view_only=True,
        )

    mocker.patch.object(tenancy, "_get_live_context", side_effect=viewing)


async def test_a_task_in_a_chat_with_a_teams_expert_does_not_move(
    user_id, client_for, tasks_on, mocker
):
    """Work in a chat with a team's expert never moves to a private one."""
    remy_id = await new_expert(user_id)
    chat = await new_chat(user_id)
    await ChatSession.prisma().update(
        where={"id": chat}, data={"metadata": SafeJson({"team_expert": True})}
    )
    task_id = await _task(user_id, chat, ExpertTaskStatus.NEEDS_YOU)
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())
    chats_before = await ChatSession.prisma().count(where={"userId": user_id})

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )

    assert response.status_code == 409, response.text
    assert "team" in response.json()["detail"]
    send.assert_not_awaited()
    assert await ChatSession.prisma().count(where={"userId": user_id}) == chats_before
