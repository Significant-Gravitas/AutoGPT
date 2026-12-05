"""Every task event at once, against the real Postgres: no event carries what
the customer or their Expert wrote, and with tasks off for the account none
is sent at all.

The task, its steps, standing, waiting line, result, files, next step, the
Expert's name, the approval card and the words written into the event log
(a question's answer and an accepted next step name a made-up surface) all
hold a marker; every sender is driven; no captured property may hold the
marker, and each is an id, a known word, a number or a boolean.
"""

import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import Expert

from backend.api.features.tasks import email_opened
from backend.api.features.tasks.request_models import TaskEmailOpened
from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import GateReviewPayload, Subject
from backend.copilot.tasks.answer_analytics import track_review_answers
from backend.data import expert_tasks
from backend.data.expert_task_email_fixtures import record_sent
from backend.data.expert_task_emails import TaskEmailDue
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskFile,
    ExpertTaskLinkDraft,
    ExpertTaskNextStep,
    ExpertTaskResult,
    ExpertTaskStep,
)
from backend.notifications import task_update_runner
from backend.notifications.task_updates import build_task_update
from backend.util.task_analytics_fixtures import (
    capture_events,
    switch_tasks,
    task_events,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")

MARK = "Zebra Quartz"
_EVERY_EVENT = {
    "expert_task_created",
    "expert_task_waiting_started",
    "expert_task_answered",
    "expert_task_finished",
    "expert_task_stuck",
    "expert_task_cancelled",
    "expert_task_next_step_offered",
    "expert_task_next_step_accepted",
    "expert_task_email_sent",
    "expert_task_email_opened",
}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# What is left of a text property once its ids are taken out: a word or two
# of lowercase letters, digits and joiners. Free text has spaces or capitals.
_WORDS = re.compile(r"^[a-z0-9_:\-]{0,40}$")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


def _said(what: str) -> str:
    return f"{MARK} {what}"


async def _write(
    task: ExpertTask, *events: ExpertTaskEventDraft, **changes: object
) -> ExpertTask:
    written = await expert_tasks.update_expert_task(
        task.id,
        task.user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges.model_validate(changes),
        events=list(events),
    )
    assert written is not None
    return written


def _entered(old: ExpertTaskStatus, new: ExpertTaskStatus) -> ExpertTaskEventDraft:
    return ExpertTaskEventDraft(
        kind="status_changed",
        data={"from": old.value, "to": new.value, "reason": _said("reason")},
    )


async def _new_task(user_id: str, expert_id: str, ref: str) -> ExpertTask:
    chat = await new_chat(user_id, expert_id)
    return await expert_tasks.create_expert_task(
        task_draft(
            user_id,
            chat,
            origin_ref=_said(ref),
            title=_said("title"),
            steps=(_said("first step"), _said("second step")),
            standing=_said("standing"),
            expert_id=expert_id,
        )
    )


async def _every_event(user_id: str) -> None:
    """Drive each task event once, through the code that sends it."""
    expert_id = await new_expert(user_id)
    await Expert.prisma().update(where={"id": expert_id}, data={"name": _said("x")})
    task = await _new_task(user_id, expert_id, "first")
    S = ExpertTaskStatus

    task = await _write(
        task,
        _entered(S.WORKING, S.NEEDS_YOU),
        ExpertTaskEventDraft(kind="needs_you", data={"ask": _said("ask")}),
        status=S.NEEDS_YOU,
        waiting_on=_said("waiting on"),
    )
    task = await _write(
        task,
        ExpertTaskEventDraft(
            kind="answered", data={"kind": "question", "surface": _said("surface")}
        ),
    )
    await _answer_an_approval(user_id, task)
    task = await _write(
        task,
        _entered(S.NEEDS_YOU, S.DONE),
        ExpertTaskEventDraft(kind="finished"),
        status=S.DONE,
        finished_at=datetime.now(UTC),
        steps=[ExpertTaskStep(name=_said("step"), state="done")],
        result=ExpertTaskResult(
            summary=_said("result"),
            files=[ExpertTaskFile(id="file-1", name=_said("file.pdf"))],
        ),
    )
    task = await _write(
        task,
        ExpertTaskEventDraft(kind="next_step_offered", data={"repeats": True}),
        next_step=ExpertTaskNextStep(
            ask=_said("ask"),
            button=_said("button"),
            title=_said("next title"),
            prompt=_said("prompt"),
            cron="0 9 * * 1-5",
        ),
    )
    await _write(
        task,
        ExpertTaskEventDraft(
            kind="next_step_accepted",
            data={"repeats": True, "surface": _said("surface")},
        ),
    )
    other = await _new_task(user_id, expert_id, "second")
    other = await _write(
        other, _entered(S.WORKING, S.STUCK), ExpertTaskEventDraft(kind="stuck")
    )
    await _write(
        other,
        ExpertTaskEventDraft(
            kind="cancelled", data={"reason": _said("why"), "from": _said("from")}
        ),
        status=S.CANCELLED,
    )
    email_id = await _send_the_email(user_id, task)
    for opened_task in (task.id, None):
        await email_opened.record_email_opened(
            user_id,
            TaskEmailOpened(
                email_id=email_id,
                task_id=opened_task,
                link="task" if opened_task else "button",
            ),
        )


async def _answer_an_approval(user_id: str, task: ExpertTask) -> None:
    await expert_tasks.link_task(
        task.id,
        user_id,
        ExpertTaskLinkDraft(kind="approval", ref_id="review-1", tool_call_id="call-1"),
    )
    payload = GateReviewPayload(
        tool="send_email",
        arguments={"to": _said("to")},
        tool_call_id="call-1",
        subject=Subject(key="gmail:send", name=_said("subject"), effect="send"),
        headline=Headline(ask=_said("headline"), object=_said("object")),
    ).model_dump()
    await track_review_answers(
        user_id,
        surface=_said("surface"),
        payloads={"review-1": payload},
        approved={"review-1": True},
    )


async def _send_the_email(user_id: str, task: ExpertTask) -> str:
    due = TaskEmailDue(
        task_id=task.id,
        user_id=user_id,
        session_id=task.session_id,
        title=task.title,
        status=ExpertTaskStatus.DONE,
        expert_name=_said("name"),
        expert_id=task.expert_id,
        origin=task.origin,
        waiting_on=task.waiting_on,
        result=task.result,
        untold_at=datetime.now(UTC),
        state_key=f"done:{task.version}",
    )
    email = build_task_update([due], base_url="https://example.invalid", max_tasks=5)
    await record_sent(user_id, task.id, email.email_id, ExpertTaskStatus.DONE)
    await task_update_runner.on_task_email_sent(user_id, email)
    return email.email_id


def _properties(capture: Mock) -> list[tuple[str, dict[str, Any]]]:
    return [
        (call.kwargs["event"], call.kwargs["properties"])
        for call in capture.call_args_list
    ]


async def test_no_task_event_carries_what_anyone_wrote(
    user_id, monkeypatch: pytest.MonkeyPatch
):
    switch_tasks(monkeypatch, on=True)
    capture = capture_events(monkeypatch)

    await _every_event(user_id)

    assert set(task_events(capture)) == _EVERY_EVENT
    for event, properties in _properties(capture):
        for key, value in properties.items():
            assert isinstance(value, (str, int, float, bool)), (event, key)
            if not isinstance(value, str):
                continue
            assert "zebra" not in value.lower(), (event, key, value)
            assert _WORDS.match(_UUID.sub("", value)), (event, key, value)


async def test_with_tasks_off_no_task_event_is_sent_and_no_task_read(
    user_id, monkeypatch: pytest.MonkeyPatch
):
    switch_tasks(monkeypatch, on=False)
    capture = capture_events(monkeypatch)
    by_card = AsyncMock(wraps=expert_tasks.find_tasks_by_approvals)
    monkeypatch.setattr(expert_tasks, "find_tasks_by_approvals", by_card)
    opened_read = AsyncMock(wraps=expert_tasks.get_expert_task)
    monkeypatch.setattr(email_opened.expert_tasks, "get_expert_task", opened_read)

    await _every_event(user_id)

    assert task_events(capture) == []
    by_card.assert_not_awaited()
    opened_read.assert_not_awaited()
