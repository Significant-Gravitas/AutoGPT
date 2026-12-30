"""Bulk reads for the tasks API: one query each, whatever the number of tasks,
and only ever the named user's rows."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession, ExpertTask, ExpertTaskEvent

from backend.copilot import db as chat_db
from backend.copilot.tools.models import (
    ClarificationNeededResponse,
    ClarifyingQuestion,
    ExpertOnboardingResponse,
    ExpertOnboardingStep,
)
from backend.data import expert_task_questions, expert_task_reads, expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_team_org,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskLinkDraft,
)
from backend.data.expert_task_reads import AskingText
from backend.data.expert_task_scope import TaskScope
from backend.data.tenancy import tenancy_for_new_row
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


async def _finish(task_id: str, finished_at: datetime) -> None:
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={"status": ExpertTaskStatus.DONE, "finishedAt": finished_at},
    )


async def test_links_of_many_tasks_come_back_by_task(user_id, other_user_id):
    chat = await new_chat(user_id)
    first = await expert_tasks.create_expert_task(task_draft(user_id, chat))
    second = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="call-2")
    )
    for task, ref in ((first, "r1"), (first, "r2"), (second, "r3")):
        await expert_tasks.link_task(
            task.id, user_id, ExpertTaskLinkDraft(kind="approval", ref_id=ref)
        )

    links = await expert_task_reads.list_links_for_tasks([first.id, second.id], user_id)

    assert [link.ref_id for link in links[first.id]] == ["r1", "r2"]
    assert [link.ref_id for link in links[second.id]] == ["r3"]
    assert await expert_task_reads.list_links_for_tasks([first.id], other_user_id) == {}
    assert await expert_task_reads.list_links_for_tasks([], user_id) == {}


async def test_task_chats_say_whether_each_runs_and_skip_other_users(
    user_id, other_user_id
):
    expert_id = await new_expert(user_id)
    running = await new_chat(user_id, expert_id)
    archived = await new_chat(user_id)
    theirs = await new_chat(other_user_id)
    await ChatSession.prisma().update(
        where={"id": running}, data={"chatStatus": "running"}
    )
    await ChatSession.prisma().update(
        where={"id": archived}, data={"archivedAt": datetime.now(UTC)}
    )
    asked = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    await ChatSession.prisma().update(
        where={"id": running},
        data={
            "metadata": SafeJson(
                {"pending_question": {"text": "Which city?", "asked_at": asked}}
            )
        },
    )

    chats = await expert_task_reads.get_task_chats(user_id, [running, archived, theirs])

    assert set(chats) == {running, archived}
    assert chats[running].chat_status == "running"
    assert chats[running].expert_id == expert_id
    assert not chats[running].archived
    assert chats[running].question == "Which city?"
    assert chats[running].question_asked_at == asked
    # A question stored before options were kept reads with none.
    assert chats[running].question_options == []
    assert chats[running].question_allow_multiple is False
    assert chats[archived].archived
    assert chats[archived].chat_status == "idle"
    assert chats[archived].question is None


@pytest.mark.parametrize("allow_multiple", [False, True])
async def test_a_chats_question_comes_with_the_options_it_offered(
    user_id, allow_multiple
):
    chat = await new_chat(user_id)
    asked = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
    await chat_db.set_session_pending_question(
        chat,
        user_id,
        "Which headline?",
        asked,
        options=["Deadlines", "Thank you"],
        allow_multiple=allow_multiple,
    )

    chats = await expert_task_reads.get_task_chats(user_id, [chat])

    assert chats[chat].question == "Which headline?"
    assert chats[chat].question_asked_at == asked
    assert chats[chat].question_options == ["Deadlines", "Thank you"]
    assert chats[chat].question_allow_multiple is allow_multiple


async def test_finished_tasks_newest_first_and_counted_since(user_id, other_user_id):
    chat = await new_chat(user_id)
    now = datetime.now(UTC)
    ages = {"call-old": 10, "call-mid": 3, "call-new": 1}
    ids = {}
    for ref, days in ages.items():
        task = await expert_tasks.create_expert_task(
            task_draft(user_id, chat, origin_ref=ref)
        )
        await _finish(task.id, now - timedelta(days=days))
        ids[ref] = task.id
    await expert_tasks.create_expert_task(task_draft(user_id, chat, origin_ref="open"))

    mine, theirs = await _personal(user_id), await _personal(other_user_id)
    finished = await expert_task_reads.list_finished_tasks(user_id, scope=mine, limit=2)
    week = await expert_task_reads.count_finished_tasks(
        user_id, now - timedelta(days=7), scope=mine
    )

    assert [task.id for task in finished] == [ids["call-new"], ids["call-mid"]]
    assert week == 2
    assert (
        await expert_task_reads.list_finished_tasks(other_user_id, scope=theirs) == []
    )
    assert (
        await expert_task_reads.count_finished_tasks(
            other_user_id, now - timedelta(days=30), scope=theirs
        )
        == 0
    )


async def test_why_many_tasks_closed_comes_back_by_task(user_id, other_user_id):
    chat = await new_chat(user_id)
    stopped, moved, untouched = [
        await expert_tasks.create_expert_task(
            task_draft(user_id, chat, origin_ref=f"call-{n}")
        )
        for n in range(3)
    ]
    for task, events in (
        (stopped, [ExpertTaskEventDraft(kind="cancelled", data={"reason": "x"})]),
        (
            moved,
            [
                ExpertTaskEventDraft(kind="reassigned", data={"to_task_id": "t2"}),
                ExpertTaskEventDraft(kind="cancelled", data={"reason": "y"}),
            ],
        ),
    ):
        written = await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(status=ExpertTaskStatus.CANCELLED),
            events=events,
        )
        assert written is not None
    ids = [stopped.id, moved.id, untouched.id]

    events = await expert_task_reads.list_close_events(user_id, ids)

    assert [event.kind for event in events[stopped.id]] == ["cancelled"]
    assert [event.kind for event in events[moved.id]] == ["reassigned", "cancelled"]
    assert untouched.id not in events
    assert await expert_task_reads.list_close_events(other_user_id, ids) == {}
    assert await expert_task_reads.list_close_events(user_id, []) == {}


async def test_delivered_runs_of_many_tasks_come_back_by_task(user_id, other_user_id):
    """When each repeat's runs delivered, oldest first, since a moment: only
    ``delivered`` events, and only the user's."""
    chat = await new_chat(user_id)
    weekly = await expert_tasks.create_expert_task(task_draft(user_id, chat))
    daily = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="call-2")
    )
    quiet = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="call-3")
    )
    for task, kinds in (
        (weekly, ["delivered", "hint", "delivered"]),
        (daily, ["delivered"]),
        (quiet, ["hint"]),
    ):
        fresh = await expert_tasks.get_expert_task(task.id, user_id)
        assert fresh is not None
        await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=fresh.version,
            changes=ExpertTaskChanges(),
            events=[
                ExpertTaskEventDraft(kind=kind, turn_id=f"run-{n}")
                for n, kind in enumerate(kinds)
            ],
        )
    old = await expert_tasks.list_task_events(daily.id, user_id)
    await ExpertTaskEvent.prisma().update_many(
        where={"taskId": daily.id, "kind": "delivered"},
        data={"createdAt": datetime.now(UTC) - timedelta(weeks=30)},
    )
    assert [event.kind for event in old] == ["created", "delivered"]
    ids = [weekly.id, daily.id, quiet.id]
    since = datetime.now(UTC) - timedelta(weeks=26)

    delivered = await expert_task_reads.list_deliveries(user_id, ids, since)

    assert list(delivered) == [weekly.id]
    assert len(delivered[weekly.id]) == 2
    assert delivered[weekly.id] == sorted(delivered[weekly.id])
    assert await expert_task_reads.list_deliveries(other_user_id, ids, since) == {}
    assert await expert_task_reads.list_deliveries(user_id, [], since) == {}


async def test_start_messages_of_many_tasks_come_back_by_id(user_id, other_user_id):
    mine = await new_chat(user_id)
    theirs = await new_chat(other_user_id)
    rows = [
        await PrismaChatMessage.prisma().create(
            data={"sessionId": chat, "role": "user", "content": text, "sequence": 0}
        )
        for chat, text in ((mine, "Find 20 agencies"), (theirs, "Not yours"))
    ]

    texts = await expert_task_reads.get_start_texts(user_id, [row.id for row in rows])

    assert texts == {rows[0].id: "Find 20 agencies"}
    assert await expert_task_reads.get_start_texts(user_id, []) == {}


async def _row(chat: str, n: int, role: str, content: str, **metadata) -> None:
    await PrismaChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": role,
            "content": content,
            "sequence": n,
            "metadata": SafeJson(metadata),
        }
    )


async def test_what_a_question_is_about_is_what_was_written_since_the_person_wrote(
    user_id, other_user_id
):
    """The turn that asked: the Expert's text after the person last wrote,
    in order. Rows the platform wrote as the person (an answered approval)
    are not the person writing; another user's chat reads as nothing."""
    chat, quiet, theirs = (
        await new_chat(user_id),
        await new_chat(user_id),
        await new_chat(other_user_id),
    )
    await _row(chat, 0, "user", "Draft the newsletter")
    await _row(chat, 1, "assistant", "An old draft")
    await _row(chat, 2, "user", "Make it shorter")
    await _row(chat, 3, "assistant", "Order by December 16.")
    await _row(chat, 4, "tool", '{"ok": true}')
    await _row(chat, 5, "user", "Answers came in", held_calls_answered=["c1"])
    await _row(chat, 6, "assistant", "  ")
    await _row(chat, 7, "assistant", "We are closed December 24.")
    await _row(quiet, 0, "user", "Which list?")
    await _row(theirs, 0, "assistant", "Their draft")

    texts = await expert_task_reads.get_asking_texts(user_id, [chat, quiet, theirs])

    assert texts == {
        chat: AskingText(
            text="Order by December 16.\n\nWe are closed December 24.", whole=True
        )
    }


async def test_what_a_question_is_about_reads_all_its_rows_up_to_the_bound(user_id):
    chat = await new_chat(user_id)
    rows = expert_task_reads.ASKING_TEXT_ROWS
    for n in range(rows):
        await _row(chat, n, "assistant", f"Part {n}")

    [text] = (await expert_task_reads.get_asking_texts(user_id, [chat])).values()

    assert text.whole is True
    assert text.text.split("\n\n") == [f"Part {n}" for n in range(rows)]


async def test_a_draft_written_before_more_rows_than_are_read_is_not_whole(user_id):
    """A turn that writes the draft and then a short line between each of
    many tool calls (each one a row of its own): the newest rows miss the
    draft, so the text says it is not all that was written."""
    chat = await new_chat(user_id)
    await _row(chat, 0, "user", "Write the follow-up email")
    await _row(chat, 1, "assistant", "Here is the draft. Use code THANKS20.")
    rows = expert_task_reads.ASKING_TEXT_ROWS
    for n in range(rows + 1):
        await _row(chat, 2 + 2 * n, "tool", '{"ok": true}')
        await _row(chat, 3 + 2 * n, "assistant", f"Checked contact {n}.")

    [text] = (await expert_task_reads.get_asking_texts(user_id, [chat])).values()

    assert text.whole is False
    parts = text.text.split("\n\n")
    assert len(parts) == rows and parts[0] == "Checked contact 1."


async def test_a_row_longer_than_is_read_is_cut_and_not_whole(user_id):
    chat = await new_chat(user_id)
    await _row(chat, 0, "assistant", "x" * 10_000)

    [text] = (await expert_task_reads.get_asking_texts(user_id, [chat])).values()

    assert text.whole is False
    assert len(text.text) == expert_task_reads.ASKING_TEXT_ROW_CHARS


async def test_the_gates_rows_for_answers_come_back_by_chat_after_each_ones_row(
    user_id, other_user_id
):
    """The wake and each held call's result after the row given for each
    chat, in the chat's order; rows up to it, other rows and another user's
    chat are left out."""
    chat, other, theirs = (
        await new_chat(user_id),
        await new_chat(user_id),
        await new_chat(other_user_id),
    )
    await _row(chat, 0, "user", "Make the folder")
    await _row(chat, 1, "user", "Answers came in", held_calls_answered=True)
    await _row(chat, 2, "assistant", "Making it.")
    await _row(chat, 3, "user", "Answers came in", held_calls_answered=True)
    await _row(
        chat,
        4,
        "user",
        "<held_call_result>ok</held_call_result>",
        held_call={"review_id": "r1", "tool_call_id": "c1", "outcome": "approved"},
    )
    await _row(chat, 5, "assistant", "Done.")
    await _row(other, 0, "user", "Answers came in", held_calls_answered=True)
    await _row(theirs, 0, "user", "Answers came in", held_calls_answered=True)

    rows = await expert_task_reads.get_gate_answer_rows(
        user_id, {chat: 2, other: -1, theirs: -1}
    )

    assert sorted(rows) == sorted([chat, other])
    wake, result = rows[chat]
    assert (wake.sequence, wake.review_id, wake.tool_call_id, wake.outcome) == (
        3,
        None,
        "",
        None,
    )
    assert (result.sequence, result.review_id, result.tool_call_id) == (4, "r1", "c1")
    assert result.outcome == "approved"
    assert wake.created_at <= result.created_at
    assert [row.sequence for row in rows[other]] == [0]
    assert await expert_task_reads.get_gate_answer_rows(user_id, {chat: 4}) == {}
    assert await expert_task_reads.get_gate_answer_rows(user_id, {}) == {}


def _opening_card(*questions: str) -> str:
    """An Expert's opening question card as its tool row stores it."""
    return ExpertOnboardingResponse(
        message=questions[0],
        expert_id="expert-1",
        greeting="Hi, I'm here to clear the routine off your plate.",
        steps=[
            ExpertOnboardingStep(
                question=question, keyword=f"k{n}", options=["One", "Two"]
            )
            for n, question in enumerate(questions)
        ],
    ).model_dump_json()


def _asked(*questions: str) -> str:
    """``ask_question``'s tool row for *questions*."""
    return ClarificationNeededResponse(
        message="; ".join(questions),
        questions=[
            ClarifyingQuestion(question=question, keyword=f"k{n}")
            for n, question in enumerate(questions)
        ],
    ).model_dump_json()


async def test_the_questions_each_chat_last_asked_come_back_in_order(
    user_id, other_user_id
):
    """Each chat's newest asking row, an opening question card or an
    ``ask_question``, read as the questions it asked, in order. A chat
    that asked nothing, a row that does not parse and another user's chat
    are absent."""
    opening, asked_later, plain, broken, theirs = (
        await new_chat(user_id),
        await new_chat(user_id),
        await new_chat(user_id),
        await new_chat(user_id),
        await new_chat(other_user_id),
    )
    await _row(
        opening,
        1,
        "tool",
        _opening_card(
            "Which product outcome should I start with?",
            "Which calendar should I read?",
        ),
    )
    await _row(opening, 2, "assistant", "Tap an answer whenever you are ready.")
    await _row(asked_later, 1, "tool", _opening_card("Which outcome first?"))
    await _row(asked_later, 2, "user", "Weekly digest")
    await _row(asked_later, 3, "tool", _asked("Which folder first?", "Which name?"))
    await _row(plain, 0, "user", "What's a good subject line?")
    await _row(plain, 1, "assistant", "Six to nine words.")
    await _row(broken, 1, "tool", '{"type": "expert_onboarding", "steps": [')
    await _row(theirs, 1, "tool", _opening_card("Their question?"))

    questions = await expert_task_questions.get_asked_questions(
        user_id, [opening, asked_later, plain, broken, theirs]
    )

    assert questions == {
        opening: [
            "Which product outcome should I start with?",
            "Which calendar should I read?",
        ],
        asked_later: ["Which folder first?", "Which name?"],
    }
    assert await expert_task_questions.get_asked_questions(user_id, []) == {}


async def _personal(user_id: str) -> TaskScope:
    """The user's personal Home: their personal organization and its team."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    assert team_id is not None
    return TaskScope(organization_id=organization_id, team_ids=[team_id])


async def _in_two_orgs(user_id: str) -> tuple[TaskScope, TaskScope, str, str]:
    """A chat with a task in the user's personal organization and one in a
    team organization of theirs, and a Home's scope for each."""
    org_id, team_id = await new_team_org(user_id)
    mine = await new_chat(user_id)
    acme = await new_chat(user_id, organization_id=org_id, team_id=team_id)
    for chat in (mine, acme):
        task = await expert_tasks.create_expert_task(task_draft(user_id, chat))
        await ExpertTask.prisma().update(
            where={"id": task.id}, data={"status": ExpertTaskStatus.NEEDS_YOU}
        )
    team = TaskScope(organization_id=org_id, team_ids=[team_id])
    return await _personal(user_id), team, mine, acme


async def test_a_homes_task_reads_keep_its_organizations_tasks(user_id):
    personal, team, mine, acme = await _in_two_orgs(user_id)
    no_teams = team.model_copy(update={"team_ids": []})

    waiting = {
        name: {
            task.session_id
            for task in await expert_task_reads.list_waiting_tasks(user_id, scope=scope)
        }
        for name, scope in (("personal", personal), ("team", team), ("none", no_teams))
    }
    open_in_team = await expert_tasks.list_expert_tasks(user_id, scope=team)

    assert waiting == {"personal": {mine}, "team": {acme}, "none": set()}
    assert {task.session_id for task in open_in_team} == {acme}


async def test_a_homes_chat_reads_keep_its_organizations_chats(user_id):
    """Each read of what a card shows about its chat, raw SQL included,
    leaves out a chat outside the Home's organization and teams; with no
    scope it reads every chat of the user's, as the chat page does."""
    personal, team, mine, acme = await _in_two_orgs(user_id)
    for chat in (mine, acme):
        await _row(chat, 0, "user", "Answers came in", held_calls_answered=True)
        await _row(chat, 1, "assistant", "Which list?")
        await _row(chat, 2, "tool", _asked("Which list?"))
    both = [mine, acme]

    chats = await expert_task_reads.get_task_chats(user_id, both, team)
    texts = await expert_task_reads.get_asking_texts(user_id, both, personal)
    gate = await expert_task_reads.get_gate_answer_rows(
        user_id, {mine: -1, acme: -1}, team
    )
    asked = await expert_task_questions.get_asked_questions(user_id, both, personal)
    unscoped = await expert_task_questions.get_asked_questions(user_id, both)

    assert (set(chats), set(texts), set(gate)) == ({acme}, {mine}, {acme})
    assert (set(asked), set(unscoped)) == ({mine}, {mine, acme})


async def _done_and_scheduled(user_id: str, chat: str) -> tuple[str, str]:
    """A task finished done now and one on a schedule, with a link and a
    delivered run, in *chat*."""
    done = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="done")
    )
    await ExpertTask.prisma().update(
        where={"id": done.id},
        data={"status": ExpertTaskStatus.DONE, "finishedAt": datetime.now(UTC)},
    )
    repeat = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="repeat")
    )
    await expert_tasks.link_task(
        repeat.id, user_id, ExpertTaskLinkDraft(kind="routine", ref_id=f"r-{chat}")
    )
    fresh = await expert_tasks.get_expert_task(repeat.id, user_id)
    assert fresh is not None
    await expert_tasks.update_expert_task(
        repeat.id,
        user_id,
        expected_version=fresh.version,
        changes=ExpertTaskChanges(status=ExpertTaskStatus.SCHEDULED),
        events=[ExpertTaskEventDraft(kind="delivered", turn_id="run-1")],
    )
    return done.id, repeat.id


async def test_the_receipts_and_repeats_reads_keep_their_organizations_tasks(
    user_id,
):
    """A Home's receipt counts and lists, its repeats' links and delivered
    runs leave out the tasks of the person's other organization."""
    since = datetime.now(UTC) - timedelta(days=1)
    personal = await _personal(user_id)
    org_id, team_id = await new_team_org(user_id)
    acme_chat = await new_chat(user_id, organization_id=org_id, team_id=team_id)
    acme_ids = await _done_and_scheduled(user_id, acme_chat)
    had_before = await expert_task_reads.has_tasks(user_id, scope=personal)
    mine = await _done_and_scheduled(user_id, await new_chat(user_id))
    every = [*mine, *acme_ids]
    done, repeat = mine

    finished = await expert_task_reads.list_finished_since(
        user_id, since, scope=personal, limit=10
    )
    scheduled = await expert_task_reads.list_scheduled_tasks(
        user_id, scope=personal, limit=10
    )
    links = await expert_task_reads.list_links_for_tasks(every, user_id, personal)
    runs = await expert_task_reads.list_deliveries(user_id, every, since, personal)

    assert had_before is False
    assert await expert_task_reads.has_tasks(user_id, scope=personal) is True
    assert await expert_task_reads.count_scheduled_tasks(user_id, scope=personal) == 1
    assert (
        await expert_task_reads.count_tasks_started(user_id, since, scope=personal) == 2
    )
    assert [task.id for task in finished] == [done]
    assert [task.id for task in scheduled] == [repeat]
    assert set(links) == {repeat} and set(runs) == {repeat}
