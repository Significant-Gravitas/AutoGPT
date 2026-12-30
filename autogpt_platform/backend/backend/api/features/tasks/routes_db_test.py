"""The tasks API against the real database: the switch, whose tasks a caller
reaches, skip, the empty feed and a busy one."""

import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.routing import APIRoute
from prisma.enums import ExpertTaskStatus, ReviewStatus
from prisma.models import (
    ChatMessage,
    ChatSession,
    ExpertTask,
    ExpertTaskEvent,
    PendingHumanReview,
)

from backend.api.features.home.models import HomeDashboardResponse
from backend.api.features.home.routes import get_home_dashboard
from backend.api.rest_api import app
from backend.copilot.tasks.words import QUESTION, approvals_line
from backend.copilot.tools.models import ExpertOnboardingResponse, ExpertOnboardingStep
from backend.data import expert_task_questions, expert_task_reads, expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
)
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskLinkDraft,
)
from backend.data.human_review import process_all_reviews_for_execution
from backend.util.json import SafeJson

from . import sources, view_reads
from .models import HomeFeed

pytestmark = pytest.mark.asyncio(loop_scope="session")

_TASK_ROUTES = (
    ("get", "/api/tasks/{id}", None),
    ("post", "/api/tasks/{id}/skip", None),
    ("post", "/api/tasks/{id}/seen", None),
    ("post", "/api/tasks/{id}/stop-tracking", None),
    ("post", "/api/tasks/{id}/reassign", {"expert_id": "someone"}),
    ("post", "/api/tasks/{id}/next-step", {"accept": True}),
    (
        "post",
        "/api/tasks/{id}/answer",
        {"option": "Yes", "asked_at": "2026-12-03T09:30:00+00:00"},
    ),
)


async def _task(user_id: str, status=ExpertTaskStatus.STUCK, **fields) -> str:
    chat = await new_chat(user_id, fields.pop("expert_id", None))
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat, **fields))
    await ExpertTask.prisma().update(where={"id": task.id}, data={"status": status})
    return task.id


async def _call(client, method: str, path: str, body=None):
    if method == "get":
        return await client.get(path)
    return await client.post(path, json=body or {})


async def test_with_tasks_off_every_route_is_missing_and_reads_no_task(
    user_id, client_for, tasks_off, mocker
):
    task_id = await _task(user_id)
    chat = await new_chat(user_id)
    touched = [
        mocker.patch.object(expert_tasks, name, side_effect=AssertionError(name))
        for name in ("get_expert_task", "list_expert_tasks", "list_chat_tasks")
    ]
    calls = [
        ("get", "/api/tasks/home", None),
        ("get", f"/api/tasks/chat/{chat}", None),
        ("post", "/api/tasks/track", {"session_id": chat}),
        (
            "post",
            "/api/tasks/email-opened",
            {"email_id": str(uuid4()), "task_id": task_id, "link": "task"},
        ),
        *((m, p.format(id=task_id), b) for m, p, b in _TASK_ROUTES),
    ]
    async with client_for(user_id) as client:
        for method, path, body in calls:
            response = await _call(client, method, path, body)
            assert response.status_code == 404, path
    assert tasks_off.await_count == len(calls)
    assert not any(mock.called for mock in touched)
    assert _tasks_routes() == {_route_of(method, path) for method, path, _ in calls}


def _tasks_routes() -> set[str]:
    """Every route the app serves under /api/tasks, so a new one joins the
    flag-off check above or fails it."""
    return {
        f"{method} {route.path}"
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/tasks/")
        for method in route.methods
    }


def _route_of(method: str, path: str) -> str:
    """The route a request reaches: the first that matches, as the app picks."""
    route = next(
        route
        for route in app.routes
        if isinstance(route, APIRoute)
        and method.upper() in route.methods
        and route.path_regex.match(path)
    )
    return f"{method.upper()} {route.path}"


async def test_home_keeps_its_own_route_and_shape():
    """The tasks feed is a route of its own: /api/home is today's dashboard."""
    by_path = {
        (route.path, method): route
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert by_path[("/api/home", "GET")].endpoint is get_home_dashboard
    assert by_path[("/api/home", "GET")].response_model is HomeDashboardResponse
    assert by_path[("/api/tasks/home", "GET")].response_model is HomeFeed


async def test_another_users_task_or_chat_reads_as_missing(
    user_id, other_user_id, client_for, tasks_on
):
    theirs = await _task(other_user_id, ExpertTaskStatus.DONE)
    their_chat = await new_chat(other_user_id)
    async with client_for(user_id) as client:
        for method, path, body in _TASK_ROUTES:
            response = await _call(client, method, path.format(id=theirs), body)
            assert response.status_code == 404, path
        for method, path, body in (
            ("get", f"/api/tasks/chat/{their_chat}", None),
            ("post", "/api/tasks/track", {"session_id": their_chat}),
        ):
            assert (await _call(client, method, path, body)).status_code == 404
        feed = (await client.get("/api/tasks/home")).json()
    assert feed["cards"] == [] and feed["finished"] == []
    untouched = await expert_tasks.get_expert_task(theirs, other_user_id)
    assert untouched is not None and untouched.seen_at is None


async def test_reassign_to_another_users_expert_is_refused(
    user_id, other_user_id, client_for, tasks_on
):
    mine = await _task(user_id)
    their_expert = await new_expert(other_user_id)
    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{mine}/reassign", json={"expert_id": their_expert}
        )
    assert response.status_code == 404
    task = await expert_tasks.get_expert_task(mine, user_id)
    assert task is not None and task.status == ExpertTaskStatus.STUCK


async def test_skip_sends_the_card_to_the_back_and_keeps_it(
    user_id, client_for, tasks_on
):
    older = await _task(user_id)
    newer = await _task(user_id)
    async with client_for(user_id) as client:
        before = (await client.get("/api/tasks/home")).json()
        skipped = await client.post(f"/api/tasks/{older}/skip")
        after = (await client.get("/api/tasks/home")).json()

    assert [card["task"]["id"] for card in before["cards"]] == [older, newer]
    assert skipped.status_code == 200 and skipped.json()["skipped"] is True
    assert [card["task"]["id"] for card in after["cards"]] == [newer, older]
    assert after["cards"][-1]["skipped"] is True
    assert after["summary"]["needs_you"] == 2
    task = await expert_tasks.get_expert_task(older, user_id)
    assert task is not None and task.status == ExpertTaskStatus.STUCK
    events = await expert_tasks.list_task_events(older, user_id)
    assert [event.kind for event in events][-1] == "skipped"


async def test_an_empty_feed_is_quick_and_offers_an_idea(user_id, client_for, tasks_on):
    async with client_for(user_id) as client:
        # CPU time, not wall time: a stalled runner must not fail a quick feed.
        started = time.thread_time()
        response = await client.get("/api/tasks/home")
        took = time.thread_time() - started

    feed = response.json()
    assert response.status_code == 200
    assert feed["cards"] == [] and feed["scheduled"] == [] and feed["finished"] == []
    assert feed["idea"] is not None and feed["idea"]["ask"].startswith("Want me to")
    assert feed["finished_this_week"] == 0
    assert [row["state"] for row in feed["team"]] == ["ready"]
    assert took < 2


async def test_fifty_open_items_come_back_with_a_fixed_number_of_reads(
    user_id, client_for, tasks_on, mocker
):
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    ids = []
    for n in range(50):
        task = await expert_tasks.create_expert_task(
            task_draft(user_id, chat, origin_ref=f"call-{n}", expert_id=expert)
        )
        ids.append(task.id)
    await ExpertTask.prisma().update_many(
        where={"id": {"in": ids}}, data={"status": ExpertTaskStatus.NEEDS_YOU}
    )
    for n, task_id in enumerate(ids):
        await _park(user_id, chat, task_id, f"review-{n}")
    spies = [
        mocker.spy(expert_task_reads, name)
        for name in ("list_links_for_tasks", "get_task_chats")
    ] + [mocker.spy(view_reads.review_db, "get_reviews_by_node_exec_ids")]
    per_task = [
        mocker.spy(expert_tasks, name)
        for name in ("get_expert_task", "list_task_links")
    ]

    async with client_for(user_id) as client:
        # CPU time, not wall time: a stalled runner must not fail a quick feed.
        started = time.thread_time()
        response = await client.get("/api/tasks/home")
        took = time.thread_time() - started

    feed = response.json()
    assert response.status_code == 200
    assert took < 2
    assert len(feed["cards"]) == 50
    assert feed["attention"] == []
    assert all(len(card["approvals"]) == 1 for card in feed["cards"])
    assert [spy.call_count for spy in spies] == [1, 1, 1]
    assert not any(spy.called for spy in per_task)
    max_row = next(row for row in feed["team"] if row["expert"])
    assert max_row["needs_you"] == 50 == feed["summary"]["needs_you"]


async def test_home_reads_no_start_messages(user_id, client_for, tasks_on, mocker):
    """Only the chat quotes the message a task started from; Home, read every
    minute, never reads those messages."""
    chat = await new_chat(user_id)
    ask = await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "user", "content": "Book it", "sequence": 0}
    )
    task_id = await new_task(
        task_draft(user_id, chat, start_message_id=ask.id, start_sequence=0),
        ExpertTaskStatus.STUCK,
    )
    starts = mocker.spy(expert_task_reads, "get_start_texts")

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
        chat_tasks = (await client.get(f"/api/tasks/chat/{chat}")).json()

    assert [card["task"]["id"] for card in feed["cards"]] == [task_id]
    assert feed["cards"][0]["task"]["start_text"] is None
    assert chat_tasks["tasks"][0]["start_text"] == "Book it"
    assert starts.call_count == 1


async def test_home_leads_an_opening_question_card_with_its_first_question(
    user_id, client_for, tasks_on, mocker
):
    """An Expert's opening question card stores no question on the chat:
    Home reads it from the card's row and leads with the first question,
    the choices staying in the chat. Only Home reads it."""
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await new_task(
        task_draft(
            user_id,
            chat,
            expert_id=expert,
            title="Getting started",
            steps=(),
            waiting_on=QUESTION,
        ),
        ExpertTaskStatus.NEEDS_YOU,
    )
    opening = ExpertOnboardingResponse(
        message="Which product outcome should I start with?",
        expert_id=expert,
        greeting="Hi, I'm Scout.",
        steps=[
            ExpertOnboardingStep(
                question=question, keyword=keyword, options=["One", "Two"]
            )
            for question, keyword in (
                ("Which product outcome should I start with?", "outcome"),
                ("Which calendar should I read?", "calendar"),
            )
        ],
    )
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "tool",
            "content": opening.model_dump_json(),
            "sequence": 1,
        }
    )
    # The keeper read the chat after the card's turn ended: nothing answered.
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"lastTurnAt": datetime.now(UTC)}
    )
    reads = mocker.spy(expert_task_questions, "get_asked_questions")

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
        await client.get(f"/api/tasks/chat/{chat}")
        await client.get(f"/api/tasks/{task_id}")

    [card] = feed["cards"]
    assert (card["task"]["id"], card["kind"]) == (task_id, "question")
    assert card["ask"] == "Which product outcome should I start with?"
    assert card["options"] == []
    assert reads.call_count == 1


async def test_the_oldest_asks_stay_on_home_however_many_tasks_repeat(
    user_id, client_for, tasks_on, mocker
):
    """Open tasks are read newest first under a cap; asks are read apart, so
    a pile of scheduled repeats never pushes the oldest ask off Home."""
    mocker.patch.object(sources, "OPEN_LIMIT", 2)
    oldest_ask = await _task(user_id, ExpertTaskStatus.STUCK)
    repeats = [await _task(user_id, ExpertTaskStatus.SCHEDULED) for _ in range(3)]
    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
    assert [card["task"]["id"] for card in feed["cards"]] == [oldest_ask]
    assert len(feed["scheduled"]) == 2
    assert {view["id"] for view in feed["scheduled"]} <= set(repeats)


async def test_a_repeat_on_home_counts_its_weeks_from_its_delivered_runs(
    user_id, client_for, tasks_on, mocker
):
    """Home reads the repeats' delivered runs in one read; the chat reads
    none. A failed read costs only the weeks in a row."""
    task_id = await _task(user_id, ExpertTaskStatus.SCHEDULED)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(),
        events=[ExpertTaskEventDraft(kind="delivered", turn_id="run-2")],
    )
    await ExpertTaskEvent.prisma().create(
        data={
            "taskId": task_id,
            "userId": user_id,
            "kind": "delivered",
            "turnId": "run-1",
            "createdAt": datetime.now(UTC) - timedelta(weeks=1),
        }
    )
    reads = mocker.spy(expert_task_reads, "list_deliveries")

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
        await client.get(f"/api/tasks/chat/{task.session_id}")
        mocker.patch.object(
            expert_task_reads, "list_deliveries", side_effect=RuntimeError("down")
        )
        unread = await client.get("/api/tasks/home")

    [repeat] = feed["scheduled"]
    assert (repeat["id"], repeat["weeks_in_a_row"]) == (task_id, 2)
    assert reads.call_count == 1
    assert unread.status_code == 200
    assert unread.json()["scheduled"][0]["weeks_in_a_row"] == 0


async def _park(user_id: str, chat: str, task_id: str, review_id: str) -> None:
    tenancy = await ChatSession.prisma().find_unique(where={"id": chat})
    assert tenancy is not None
    await PendingHumanReview.prisma().create(
        data={
            "nodeExecId": review_id,
            "userId": user_id,
            "organizationId": tenancy.organizationId,
            "teamId": tenancy.teamId,
            "chatSessionId": chat,
            "payload": SafeJson(
                {
                    "tool": "send_email",
                    "tool_call_id": f"call-{review_id}",
                    "headline": {"ask": "Send an email", "object": review_id},
                }
            ),
        }
    )
    await expert_tasks.link_task(
        task_id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval",
            ref_id=review_id,
            tool_call_id=f"call-{review_id}",
            state="waiting",
            data={"subject_key": "email", "turn": review_id},
        ),
    )


async def test_a_running_chat_shows_working_not_a_card(user_id, client_for, tasks_on):
    task_id = await _task(user_id, ExpertTaskStatus.NEEDS_YOU)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await ChatSession.prisma().update(
        where={"id": task.session_id}, data={"chatStatus": "running"}
    )
    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
        detail = (await client.get(f"/api/tasks/{task_id}")).json()
    assert feed["cards"] == [] and feed["summary"]["working"] == 1
    assert detail["status"] == "NEEDS_YOU" and detail["live_status"] == "WORKING"
    assert [event["kind"] for event in detail["events"]] == ["created"]


async def test_an_old_task_row_with_no_words_reads_with_the_plain_ones(
    user_id, client_for, tasks_on
):
    """A row saved before the keeper wrote a standing or a result line, on
    the chat card, the task page and Home, with nothing written back."""
    working = await _task(user_id, ExpertTaskStatus.WORKING)
    done = await _task(user_id, ExpertTaskStatus.DONE)
    stored = await expert_tasks.get_expert_task(working, user_id)
    assert stored is not None
    async with client_for(user_id) as client:
        chat = (await client.get(f"/api/tasks/chat/{stored.session_id}")).json()
        finished = (await client.get(f"/api/tasks/{done}")).json()
        feed = (await client.get("/api/tasks/home")).json()

    assert chat["tasks"][0]["standing"] == "Find flights"
    assert finished["standing"] is None
    assert finished["result"]["summary"] == "Finished"
    [card] = [card for card in feed["cards"] if card["task"]["id"] == done]
    assert card["ask"] == "I finished “Plan the trip”."
    for task_id in (working, done):
        row = await expert_tasks.get_expert_task(task_id, user_id)
        assert row is not None and row.standing is None and row.result is None


async def test_tracking_from_the_chat_that_handed_it_out_shows_its_pointer(
    user_id, client_for, tasks_on
):
    otto_chat = await new_chat(user_id)
    expert_chat = await new_chat(user_id, await new_expert(user_id))
    async with client_for(user_id) as client:
        tracked = await client.post(
            "/api/tasks/track",
            json={"session_id": expert_chat, "from_session_id": otto_chat},
        )
        pointers = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()

    assert tracked.status_code == 200
    assert tracked.json()["from_session_id"] == otto_chat
    assert [view["id"] for view in pointers["pointers"]] == [tracked.json()["id"]]


async def test_tracking_again_in_the_chat_keeps_the_chat_it_was_handed_out_from(
    user_id, client_for, tasks_on
):
    """Stopped from the pointer, then tracked again from the Expert's own
    chat: the pointer comes back in the chat that handed the work out."""
    otto_chat = await new_chat(user_id)
    expert_chat = await new_chat(user_id, await new_expert(user_id))
    async with client_for(user_id) as client:
        first = await client.post(
            "/api/tasks/track",
            json={"session_id": expert_chat, "from_session_id": otto_chat},
        )
        await client.post(f"/api/tasks/{first.json()['id']}/stop-tracking")
        again = await client.post("/api/tasks/track", json={"session_id": expert_chat})
        pointers = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()

    assert again.status_code == 200
    assert again.json()["id"] != first.json()["id"]
    assert again.json()["from_session_id"] == otto_chat
    assert again.json()["id"] in [view["id"] for view in pointers["pointers"]]


async def test_tracking_again_keeps_no_handing_chat_that_is_gone(
    user_id, client_for, tasks_on
):
    otto_chat = await new_chat(user_id)
    expert_chat = await new_chat(user_id, await new_expert(user_id))
    async with client_for(user_id) as client:
        first = await client.post(
            "/api/tasks/track",
            json={"session_id": expert_chat, "from_session_id": otto_chat},
        )
        await client.post(f"/api/tasks/{first.json()['id']}/stop-tracking")
        await ChatSession.prisma().update(
            where={"id": otto_chat}, data={"archivedAt": datetime.now(UTC)}
        )
        again = await client.post("/api/tasks/track", json={"session_id": expert_chat})

    assert again.status_code == 200
    assert again.json()["from_session_id"] is None


async def test_tracking_a_chat_tracked_another_way_shows_its_pointer_here(
    user_id, client_for, tasks_on
):
    """The Expert's chat has an open task of its own (tracked there, or a new
    to-do list): "Track it" in the chat that handed it out points to that
    task, so the stopped pointer there gives way to it."""
    otto_chat = await new_chat(user_id)
    expert_chat = await new_chat(user_id, await new_expert(user_id))
    async with client_for(user_id) as client:
        own = await client.post("/api/tasks/track", json={"session_id": expert_chat})
        tracked = await client.post(
            "/api/tasks/track",
            json={"session_id": expert_chat, "from_session_id": otto_chat},
        )
        pointers = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()

    assert tracked.status_code == 200
    assert tracked.json()["id"] == own.json()["id"]
    assert tracked.json()["from_session_id"] == otto_chat
    assert [view["id"] for view in pointers["pointers"]] == [own.json()["id"]]


async def test_a_chat_handed_out_elsewhere_keeps_its_own_handing_chat(
    user_id, client_for, tasks_on
):
    first_otto, second_otto = await new_chat(user_id), await new_chat(user_id)
    expert_chat = await new_chat(user_id, await new_expert(user_id))
    async with client_for(user_id) as client:
        own = await client.post(
            "/api/tasks/track",
            json={"session_id": expert_chat, "from_session_id": first_otto},
        )
        other = await client.post(
            "/api/tasks/track",
            json={"session_id": expert_chat, "from_session_id": second_otto},
        )

    assert other.json()["id"] == own.json()["id"]
    assert other.json()["from_session_id"] == first_otto


async def test_tracking_from_a_chat_that_is_not_theirs_or_itself_is_refused(
    user_id, other_user_id, client_for, tasks_on
):
    chat = await new_chat(user_id)
    their_chat = await new_chat(other_user_id)
    archived = await new_chat(user_id)
    await ChatSession.prisma().update(
        where={"id": archived}, data={"archivedAt": datetime.now(UTC)}
    )
    async with client_for(user_id) as client:
        itself, theirs, gone = [
            await client.post(
                "/api/tasks/track",
                json={"session_id": chat, "from_session_id": source},
            )
            for source in (chat, their_chat, archived)
        ]

    assert itself.status_code == 422
    assert theirs.status_code == 404 and gone.status_code == 404
    assert await expert_tasks.list_chat_tasks(chat, user_id) == []


async def test_a_chats_closed_tasks_say_why_in_one_read_each(
    user_id, client_for, tasks_on, mocker
):
    chat = await new_chat(user_id)
    asks = [
        await ChatMessage.prisma().create(
            data={
                "sessionId": chat,
                "role": "user",
                "content": f"<user_context>\nplan: pro\n</user_context>\n\n{text}",
                "sequence": n,
            }
        )
        for n, text in enumerate(("Follow up on the quotes", "Book the venue"))
    ]
    ids = [
        await new_task(
            task_draft(
                user_id,
                chat,
                origin_ref=f"call-{n}",
                start_message_id=ask.id,
                start_sequence=n,
            )
        )
        for n, ask in enumerate(asks)
    ]
    spies = [
        mocker.spy(expert_task_reads, name)
        for name in ("list_close_events", "get_start_texts")
    ]
    async with client_for(user_id) as client:
        for task_id in ids:
            await client.post(f"/api/tasks/{task_id}/stop-tracking")
        spies[0].reset_mock()
        spies[1].reset_mock()
        tasks = (await client.get(f"/api/tasks/chat/{chat}")).json()["tasks"]

    assert [view["cancel_reason"] for view in tasks] == ["untracked", "untracked"]
    assert [view["moved_to"] for view in tasks] == [None, None]
    assert [view["start_text"] for view in tasks] == [
        "Follow up on the quotes",
        "Book the venue",
    ]
    assert [spy.call_count for spy in spies] == [1, 1]


async def test_approvals_answered_before_the_keeper_reads_them_read_as_work(
    user_id, client_for, tasks_on
):
    """The answers flip the review rows; the record still waits on them
    until the keeper's write after the Expert's next reply. Meanwhile the
    chat card, the task and Home all say the answer is with the Expert, and
    Home asks for nothing."""
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await new_task(
        task_draft(user_id, chat, expert_id=expert), ExpertTaskStatus.NEEDS_YOU
    )
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"waitingOn": approvals_line(5)}
    )
    reviews = [f"answered-{task_id}-{n}" for n in range(5)]
    for review_id in reviews:
        await _park(user_id, chat, task_id, review_id)
    await process_all_reviews_for_execution(
        user_id,
        {
            review_id: (
                ReviewStatus.APPROVED if n < 3 else ReviewStatus.REJECTED,
                None,
                None,
            )
            for n, review_id in enumerate(reviews)
        },
    )

    async with client_for(user_id) as client:
        chat_tasks = (await client.get(f"/api/tasks/chat/{chat}")).json()
        detail = (await client.get(f"/api/tasks/{task_id}")).json()
        feed = (await client.get("/api/tasks/home")).json()

    [view] = chat_tasks["tasks"]
    assert (view["status"], view["live_status"]) == ("NEEDS_YOU", "WORKING")
    assert view["standing"] == "3 approved. Scout is on it."
    assert view["answered"] == {
        "approved": 3,
        "declined": 2,
        "line": "3 approved. Scout is on it.",
    }
    assert not any(approval["waiting"] for approval in view["approvals"])
    assert detail["live_status"] == "WORKING"
    assert [card for card in feed["cards"] if card["task"]["id"] == task_id] == []
    assert feed["summary"]["carrying_on"] == 1
    scout = next(row for row in feed["team"] if row["expert"])
    assert (scout["state"], scout["line"]) == ("working", "3 approved. Scout is on it.")
    row = await expert_tasks.get_expert_task(task_id, user_id)
    assert row is not None and row.status == ExpertTaskStatus.NEEDS_YOU


async def test_approvals_the_answers_turn_ran_read_as_work_until_the_keeper_reads(
    user_id, client_for, tasks_on
):
    """The turn an answer starts spends each card as it runs its call, long
    before the keeper's write after the reply: the wake it started, then each
    call's result row, still say the answer is with the Expert."""
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await new_task(
        task_draft(user_id, chat, expert_id=expert), ExpertTaskStatus.NEEDS_YOU
    )
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"waitingOn": approvals_line(2)}
    )
    reviews = [f"spent-{task_id}-{n}" for n in range(2)]
    for review_id in reviews:
        await _park(user_id, chat, task_id, review_id)
    # The answer's turn spends both cards before their results reach the chat.
    await PendingHumanReview.prisma().delete_many(where={"nodeExecId": {"in": reviews}})
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "user",
            "content": "Answers came in",
            "sequence": 0,
            "metadata": SafeJson({"held_calls_answered": True}),
        }
    )

    async with client_for(user_id) as client:
        running = (await client.get("/api/tasks/home")).json()
        for n, (review_id, outcome) in enumerate(
            zip(reviews, ("approved", "rejected"))
        ):
            await ChatMessage.prisma().create(
                data={
                    "sessionId": chat,
                    "role": "user",
                    "content": "<held_call_result>ok</held_call_result>",
                    "sequence": n + 1,
                    "metadata": SafeJson(
                        {
                            "held_call": {
                                "review_id": review_id,
                                "tool_call_id": f"call-{review_id}",
                                "outcome": outcome,
                            }
                        }
                    ),
                }
            )
        feed = (await client.get("/api/tasks/home")).json()
        [view] = (await client.get(f"/api/tasks/chat/{chat}")).json()["tasks"]

    assert running["summary"]["carrying_on"] == 1
    scout = next(row for row in running["team"] if row["expert"])
    assert (scout["state"], scout["line"]) == ("working", "Scout has your answer.")
    assert feed["summary"]["carrying_on"] == 1
    assert [card for card in feed["cards"] if card["task"]["id"] == task_id] == []
    assert view["answered"] == {
        "approved": 1,
        "declined": 1,
        "line": "1 approved. Scout is on it.",
    }
    assert view["live_status"] == "WORKING"


async def _chat_row(chat: str, sequence: int, content: str, **metadata) -> None:
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "user",
            "content": content,
            "sequence": sequence,
            "metadata": SafeJson(metadata),
        }
    )


def _held_call(review_id: str, outcome: str) -> dict:
    return {
        "review_id": review_id,
        "tool_call_id": f"call-{review_id}",
        "outcome": outcome,
    }


async def test_an_answer_given_while_the_keeper_runs_reads_as_carried(
    user_id, client_for, tasks_on
):
    """The keeper reads the chat up to the turn's end and stamps the task
    (``lastTurnAt``) only after its levels ran. An answer given in between
    writes the wake and the call's result after the keeper's read point but
    before that stamp: they still say the answer is with the Expert."""
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await new_task(
        task_draft(user_id, chat, expert_id=expert), ExpertTaskStatus.NEEDS_YOU
    )
    review_id = f"raced-{task_id}"
    await _park(user_id, chat, task_id, review_id)
    await _chat_row(chat, 0, "Email the venue")
    await _chat_row(chat, 1, "Go ahead with the email")
    # The keeper has read up to row 1. The person answers while it decides:
    # the answer's turn spends the card and runs the call.
    await PendingHumanReview.prisma().delete_many(where={"nodeExecId": review_id})
    await _chat_row(chat, 2, "Answers came in", held_calls_answered=True)
    await _chat_row(
        chat,
        3,
        "<held_call_result>ok</held_call_result>",
        held_call=_held_call(review_id, "approved"),
    )
    # Then the keeper's write lands, stamped after both rows.
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={
            "waitingOn": approvals_line(1),
            "lastSequence": 1,
            "lastTurnAt": datetime.now(UTC),
        },
    )

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
        [view] = (await client.get(f"/api/tasks/chat/{chat}")).json()["tasks"]

    assert feed["summary"]["carrying_on"] == 1
    assert [card for card in feed["cards"] if card["task"]["id"] == task_id] == []
    scout = next(row for row in feed["team"] if row["expert"])
    assert (scout["state"], scout["line"]) == ("working", "1 approved. Scout is on it.")
    assert view["answered"] == {
        "approved": 1,
        "declined": 0,
        "line": "1 approved. Scout is on it.",
    }
    assert view["live_status"] == "WORKING"


async def test_a_failed_card_read_carries_no_answer_and_keeps_the_ask(
    user_id, client_for, tasks_on, mocker
):
    """With the cards unread, any of them could still wait: a spent card's
    result in the chat carries nothing, the chat's rows are not read for it,
    and the task still asks. The failed read costs only the answers in
    flight."""
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await new_task(
        task_draft(user_id, chat, expert_id=expert), ExpertTaskStatus.NEEDS_YOU
    )
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"waitingOn": approvals_line(2)}
    )
    spent, still_waiting = f"spent-{task_id}", f"waiting-{task_id}"
    for review_id in (spent, still_waiting):
        await _park(user_id, chat, task_id, review_id)
    await PendingHumanReview.prisma().delete_many(where={"nodeExecId": spent})
    await _chat_row(chat, 0, "Answers came in", held_calls_answered=True)
    await _chat_row(
        chat,
        1,
        "<held_call_result>ok</held_call_result>",
        held_call=_held_call(spent, "approved"),
    )
    mocker.patch.object(
        view_reads.review_db,
        "get_reviews_by_node_exec_ids",
        side_effect=RuntimeError("cards unreachable"),
    )
    gate_rows = mocker.spy(expert_task_reads, "get_gate_answer_rows")

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()
        [view] = (await client.get(f"/api/tasks/chat/{chat}")).json()["tasks"]

    assert feed["summary"]["carrying_on"] == 0
    assert [(card["task"]["id"], card["ask"]) for card in feed["cards"]] == [
        (task_id, "I need your OK in the chat.")
    ]
    scout = next(row for row in feed["team"] if row["expert"])
    assert (scout["state"], scout["line"]) == ("needs_you", None)
    assert view["answered"] is None
    assert view["live_status"] == "NEEDS_YOU"
    assert not gate_rows.called
