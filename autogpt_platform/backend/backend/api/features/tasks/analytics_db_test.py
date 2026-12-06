"""The task events the tasks API sends, against the real database: a next
step accepted with where, and the app opened from a task email
(``POST /api/tasks/email-opened``)."""

from unittest.mock import AsyncMock, Mock

import pytest
from prisma.enums import ExpertTaskStatus

from backend.data import expert_tasks
from backend.data.expert_task_email_fixtures import record_sent
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskNextStep
from backend.util import task_analytics
from backend.util.task_analytics_fixtures import (
    capture_events,
    sent,
    switch_tasks,
    task_events,
)

from . import email_opened, next_step, routes

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch, tasks_on) -> Mock:
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


async def _finished_with_a_step(user_id: str, cron: str | None = None) -> str:
    chat = await new_chat(user_id)
    task_id = await new_task(task_draft(user_id, chat), ExpertTaskStatus.DONE)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    step = ExpertTaskNextStep(
        ask="Want this every weekday?",
        button="Yes, every weekday",
        title="Morning digest",
        prompt="Send me the digest",
        cron=cron,
    )
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(next_step=step),
        events=[],
    )
    return task_id


@pytest.mark.parametrize("surface", ["home", "chat", "email"])
async def test_a_next_step_accepted_says_where_once(
    user_id, client_for, capture, mocker, surface
):
    task_id = await _finished_with_a_step(user_id)
    mocker.patch.object(next_step, "send_to_chat", new=AsyncMock())
    capture.reset_mock()

    async with client_for(user_id) as client:
        for _ in range(2):
            answer = await client.post(
                f"/api/tasks/{task_id}/next-step",
                json={"accept": True, "surface": surface},
            )
            assert answer.status_code == 200, answer.text

    [accepted] = sent(capture, "expert_task_next_step_accepted")
    assert accepted["task_id"] == task_id
    assert (accepted["surface"], accepted["is_recurring"]) == (surface, False)
    [created] = sent(capture, "expert_task_created")
    assert (created["origin"], created["via"]) == ("starter", "next_step")


async def test_a_next_step_accepted_with_no_surface_reads_other(
    user_id, client_for, capture, mocker
):
    task_id = await _finished_with_a_step(user_id)
    mocker.patch.object(next_step, "send_to_chat", new=AsyncMock())
    capture.reset_mock()

    async with client_for(user_id) as client:
        await client.post(f"/api/tasks/{task_id}/next-step", json={"accept": True})

    [accepted] = sent(capture, "expert_task_next_step_accepted")
    assert accepted["surface"] == "other"


async def test_a_next_step_declined_sends_no_acceptance(user_id, client_for, capture):
    task_id = await _finished_with_a_step(user_id)
    capture.reset_mock()

    async with client_for(user_id) as client:
        await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": False, "surface": "home"}
        )

    assert task_events(capture) == []


_EMAIL_ID = "4f9c2b1e-8d3a-4c67-9e21-5b7a0d6f3c18"


async def _opened(client, **body) -> int:
    answer = await client.post("/api/tasks/email-opened", json=body)
    return answer.status_code


async def _emailed_task(user_id: str, status: ExpertTaskStatus) -> tuple[str, str]:
    """A task the task email ``_EMAIL_ID`` told the user about."""
    chat = await new_chat(user_id)
    task_id = await new_task(task_draft(user_id, chat), status)
    await record_sent(user_id, task_id, _EMAIL_ID, status)
    return chat, task_id


async def test_the_app_opened_from_a_task_emails_link_is_sent_once(
    user_id, client_for, capture
):
    chat, task_id = await _emailed_task(user_id, ExpertTaskStatus.NEEDS_YOU)
    capture.reset_mock()

    async with client_for(user_id) as client:
        opened = dict(email_id=_EMAIL_ID, task_id=task_id, link="task")
        assert await _opened(client, **opened) == 204
        assert await _opened(client, **opened) == 204

    first, again = sent(capture, "expert_task_email_opened")
    assert first == again
    assert first["$insert_id"] == f"{_EMAIL_ID}:{task_id}"
    assert (first["task_id"], first["chat_session_id"]) == (task_id, chat)
    assert (first["email_id"], first["link"], first["opened"]) == (
        _EMAIL_ID,
        "task",
        "task",
    )
    assert (first["owner"], first["status"], first["tasks_group"]) == (
        "otto",
        "needs_you",
        "flag",
    )


async def test_the_home_button_of_a_task_email_is_sent_with_no_task(
    user_id, client_for, capture
):
    await _emailed_task(user_id, ExpertTaskStatus.DONE)
    capture.reset_mock()

    async with client_for(user_id) as client:
        assert await _opened(client, email_id=_EMAIL_ID, link="button") == 204

    [opened] = sent(capture, "expert_task_email_opened")
    assert (opened["opened"], opened["link"]) == ("home", "button")
    assert "task_id" not in opened
    assert opened["$insert_id"] == f"{_EMAIL_ID}:home"


async def test_another_users_task_from_an_email_sends_nothing(
    user_id, other_user_id, client_for, capture
):
    _, theirs = await _emailed_task(other_user_id, ExpertTaskStatus.DONE)
    capture.reset_mock()

    async with client_for(user_id) as client:
        status = await _opened(client, email_id=_EMAIL_ID, task_id=theirs, link="task")

    assert status == 204
    assert task_events(capture) == []


async def test_an_email_the_person_was_never_sent_sends_nothing(
    user_id, other_user_id, client_for, capture
):
    """A forwarded email's Home button, or a made-up id: no task email with
    that id told this person about anything."""
    await _emailed_task(other_user_id, ExpertTaskStatus.DONE)
    _, mine = await _emailed_task(user_id, ExpertTaskStatus.DONE)
    capture.reset_mock()
    never_sent = "0b7d3c2a-1e4f-4a5b-8c6d-7e8f9a0b1c2d"

    async with client_for(user_id) as client:
        assert await _opened(client, email_id=never_sent, link="button") == 204
        assert (
            await _opened(client, email_id=never_sent, task_id=mine, link="task") == 204
        )

    assert task_events(capture) == []


async def test_a_task_the_email_did_not_tell_about_sends_nothing(
    user_id, client_for, capture
):
    await _emailed_task(user_id, ExpertTaskStatus.DONE)
    chat = await new_chat(user_id)
    untold = await new_task(task_draft(user_id, chat), ExpertTaskStatus.DONE)
    capture.reset_mock()

    async with client_for(user_id) as client:
        status = await _opened(client, email_id=_EMAIL_ID, task_id=untold, link="task")

    assert status == 204
    assert task_events(capture) == []


@pytest.mark.parametrize(
    "body",
    [
        {"email_id": "Quote follow-ups for the Q3 list", "link": "button"},
        {"email_id": _EMAIL_ID, "link": "footer"},
        {"email_id": _EMAIL_ID, "link": "task", "task_id": "x" * 65},
    ],
)
async def test_only_an_emails_id_and_known_link_are_taken(
    user_id, client_for, capture, body
):
    async with client_for(user_id) as client:
        assert await _opened(client, **body) == 422

    assert task_events(capture) == []


async def test_the_email_opened_route_is_missing_while_tasks_are_off(
    user_id, client_for, tasks_off, monkeypatch: pytest.MonkeyPatch
):
    switch_tasks(monkeypatch, on=False)
    capture = capture_events(monkeypatch)

    async with client_for(user_id) as client:
        assert await _opened(client, email_id=_EMAIL_ID, link="button") == 404

    assert task_events(capture) == []


async def test_with_no_posthog_key_the_email_opened_route_reads_nothing(
    user_id, client_for, tasks_on, monkeypatch: pytest.MonkeyPatch
):
    switch_tasks(monkeypatch, on=True)
    group = AsyncMock(return_value="flag")
    read = AsyncMock()
    monkeypatch.setattr(task_analytics, "tasks_group", group)
    monkeypatch.setattr(email_opened.expert_tasks, "get_expert_task", read)
    monkeypatch.setattr(email_opened.expert_tasks, "task_email_was_sent", read)

    async with client_for(user_id) as client:
        status = await _opened(
            client, email_id=_EMAIL_ID, task_id="task-1", link="button"
        )

    assert status == 204
    group.assert_not_awaited()
    read.assert_not_awaited()


@pytest.mark.parametrize("group", ["on", "flag"])
async def test_home_names_the_group_its_card_events_carry(
    user_id, client_for, tasks_on, monkeypatch: pytest.MonkeyPatch, group
):
    switch_tasks(monkeypatch, on=True)
    monkeypatch.setattr(routes, "tasks_group", AsyncMock(return_value=group))

    async with client_for(user_id) as client:
        feed = await client.get("/api/tasks/home")

    assert feed.status_code == 200, feed.text
    assert feed.json()["tasks_group"] == group
