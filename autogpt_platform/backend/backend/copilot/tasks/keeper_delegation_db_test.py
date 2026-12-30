"""Work Otto gives a teammate with ``delegate_to_expert``, through the real
keepers against Postgres.

The task lives in the teammate's thread, handed out from Otto's chat, so
Otto's chat points to it and Home shows the teammate working. The thread
reports in its final message, so once the teammate's turn completes with
nothing open the task is Done, with the file it saved as its result: the
pointer in Otto's chat shows it, and so does Home. A delegation the teammate
finished within the wait is a task too. A repeat Otto offers for that work,
through ``offer_next_step`` or as its reply's last question, is the next step
on the teammate's task, so the pointer, the teammate's card and Home show the
same row.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import ExpertTask as PrismaExpertTask

from backend.api.features.tasks import routes
from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    TURN_ENDED,
    assistant_row,
    at,
    call_row,
    file_written,
    save_rows,
    setup_card,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.copilot.tasks.keeper_fixtures import words_reply
from backend.copilot.tools import offer_next_step
from backend.copilot.tools.expert_delegation import DELEGATED_TASK_KEY
from backend.copilot.tools.models import NextStepOfferedResponse
from backend.copilot.tools.offer_next_step import OfferNextStepTool
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    personal_ctx,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskNextStep,
)
from backend.data.tenancy import tenancy_for_new_row
from backend.notifications import review_alerts
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)


async def _teammate_thread(user_id: str, expert_id: str, from_id: str) -> str:
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "expertId": expert_id,
            "metadata": SafeJson(
                {"delegated_by_session_id": from_id, "delegated_by_expert_id": None}
            ),
        }
    )
    return row.id


def _otto_delegates(
    thread: str, status: str, reply: str = "Scout has the weekly report."
) -> list[ChatMessage]:
    """Otto's turn: the ask, the delegation and its answer, the reply."""
    return [
        user_row(0, "Ask Scout for the weekly report"),
        call_row(
            1,
            "call-d",
            "delegate_to_expert",
            {"expert_id": "scout", "prompt": "Write the weekly report"},
        ),
        tool_row(
            2,
            "call-d",
            {"type": "mcp_tool_output", "status": status, "sub_session_id": thread},
        ),
        assistant_row(3, reply),
    ]


def _teammate_reports(otto_chat: str) -> list[ChatMessage]:
    """The teammate's turn: the work Otto sent, a saved file, the report."""
    return [
        user_row(
            0,
            "[Delegated task from Otto, a teammate on this user's team — not "
            "the user.]\n\nWrite the weekly report",
            from_session_id=otto_chat,
            from_expert_id=None,
            **{DELEGATED_TASK_KEY: "task-1"},
        ),
        call_row(
            1,
            "call-f",
            "write_workspace_file",
            {"filename": "report.md", "content": "# Weekly report"},
        ),
        tool_row(
            2,
            "call-f",
            {
                "type": "workspace_file_written",
                "file_id": "file-1",
                "name": "report.md",
                "message": "Saved report.md",
            },
        ),
        assistant_row(3, "The weekly report is in report.md."),
    ]


async def test_work_given_to_a_teammate_is_their_task_until_it_comes_back_done(
    user_id,
):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)

    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))

    assert await expert_tasks.list_chat_tasks(otto_chat, user_id) == []
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.origin, task.status, task.from_session_id, task.expert_id) == (
        ExpertTaskOrigin.HANDOFF,
        S.WORKING,
        otto_chat,
        expert_id,
    )
    feed = await load_home_feed(user_id, datetime.now(UTC))
    [row] = [r for r in feed.team if r.expert and r.expert.id == expert_id]
    assert (row.state, row.working) == ("working", 1)

    await turn_ends(user_id, thread, 2, _teammate_reports(otto_chat))

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.DONE and task.finished_at is not None
    assert task.result is not None
    assert [file.name for file in task.result.files] == ["report.md"]
    events = await expert_tasks.list_task_events(task.id, user_id)
    [decided] = [e for e in events if e.kind == "keeper_decision"][-1:]
    assert decided.data == {"status": "DONE", "reason": "delegation_answered"}

    chat = await routes.list_chat_tasks(
        otto_chat, user_id=user_id, ctx=await personal_ctx(user_id)
    )
    assert chat.tasks == []
    [pointer] = chat.pointers
    assert (pointer.id, pointer.status) == (task.id, S.DONE)
    assert pointer.result is not None
    assert [file.name for file in pointer.result.files] == ["report.md"]

    feed = await load_home_feed(user_id, datetime.now(UTC))
    [result] = [c for c in feed.cards if c.kind == "result"]
    assert result.task.id == task.id
    [row] = [r for r in feed.team if r.expert and r.expert.id == expert_id]
    assert row.state != "working"


async def test_a_delegation_finished_within_the_wait_is_a_task_too(user_id):
    """The teammate's turn ended before Otto's: its keeper started the work's
    task and finished it, and Otto's keeper finds that task, starting no
    other."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)

    await turn_ends(user_id, thread, 1, _teammate_reports(otto_chat))
    await turn_ends(user_id, otto_chat, 2, _otto_delegates(thread, "completed"))

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.status, task.from_session_id) == (S.DONE, otto_chat)
    assert task.title == "Write the weekly report"
    assert await expert_tasks.list_chat_tasks(otto_chat, user_id) == []
    assert [
        t.id for t in await expert_tasks.list_pointer_tasks(otto_chat, user_id)
    ] == [task.id]


async def test_a_teammate_waiting_on_the_person_keeps_the_task_open(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    rows = [
        _teammate_reports(otto_chat)[0],
        call_row(1, "call-run", "run_agent", {}),
        tool_row(2, "call-run", {"type": "need_login", "message": "connect"}),
        assistant_row(3, "I need you to connect your sheet first."),
    ]

    await turn_ends(user_id, thread, 2, rows)

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.status, task.waiting_on) == (S.NEEDS_YOU, "You to connect an account")


# Otto's offer of a repeat written as text, as the preview showed it.
TEXT_REPEAT = "Want your expert to run this every Friday at 8:00?"
# On the teammate's card Otto's sentence would speak for Otto ("your
# expert"), so the row asks in the server's words for the same cron.
OTTO_REPEAT = "Want this done every Friday at 8:00 AM?"
FRIDAY_BUTTON = "Yes, every Friday at 8:00 AM"
# A one-time step on the teammate's task.
ONE_TIME = ExpertTaskNextStep(
    ask="Want me to turn the report into slides?",
    button="Yes, make the slides",
    title="Slides from the weekly report",
    prompt="Yes, make the slides",
)


async def _delegated_and_done(user_id: str) -> tuple[str, ExpertTask]:
    """Otto's chat and the task it handed out, which its teammate finished."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    await turn_ends(user_id, thread, 2, _teammate_reports(otto_chat))
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.DONE and task.next_step is None
    return otto_chat, task


async def _otto_answers_again(user_id: str, otto_chat: str, reply: str) -> None:
    """Otto's next turn: the person asks after the work; Otto's reply ends
    with *reply*."""
    rows = [user_row(10, "Is the weekly report ready?"), assistant_row(11, reply)]
    await save_rows(otto_chat, rows)
    await keep_tasks_after_turn(
        TurnEnd(
            user_id=user_id,
            session_id=otto_chat,
            turn_id="turn-10",
            started_at=at(10),
            ended_at=TURN_ENDED,
            outcome="completed",
        )
    )


def _repeat_of(task: ExpertTask | None) -> tuple:
    assert task is not None and task.next_step is not None
    step = task.next_step
    return (step.ask, step.button, step.cron, step.state)


async def test_otto_s_text_repeat_lands_on_the_task_it_handed_out(user_id):
    """Otto's chat has no task of its own: the repeat its reply ends by
    offering is the next-step row on the teammate's task, which Otto's
    pointer card, the teammate's card and Home all show."""
    otto_chat, task = await _delegated_and_done(user_id)

    await _otto_answers_again(
        user_id, otto_chat, f"Here is the weekly report.\n\n{TEXT_REPEAT}"
    )

    kept = await expert_tasks.get_expert_task(task.id, user_id)
    assert _repeat_of(kept) == (OTTO_REPEAT, FRIDAY_BUTTON, "0 8 * * 5", "offered")
    chat = await routes.list_chat_tasks(
        otto_chat, user_id=user_id, ctx=await personal_ctx(user_id)
    )
    assert chat.tasks == []
    [pointer] = chat.pointers
    assert pointer.next_step is not None and pointer.next_step.cron == "0 8 * * 5"


async def test_otto_s_text_repeat_never_lands_on_work_left_open_for_days(user_id):
    """A teammate's task that has sat open for days (waiting on a sign-in)
    is not what Otto's reply today is about: no step goes on it."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    days_ago = datetime.now(UTC) - timedelta(days=5)
    await PrismaExpertTask.prisma().update(
        where={"id": task.id}, data={"createdAt": days_ago, "updatedAt": days_ago}
    )

    await _otto_answers_again(
        user_id, otto_chat, f"Here is something else.\n\n{TEXT_REPEAT}"
    )

    kept = await expert_tasks.get_expert_task(task.id, user_id)
    assert kept is not None and kept.status == S.WORKING and kept.next_step is None


async def test_otto_s_text_repeat_in_the_turn_that_hands_the_work_out_lands_on_it(
    user_id,
):
    """The preview's shape: the work is still open when Otto's reply offers
    the repeat. The step waits on the task, and stays once it finishes."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    reply = f"Scout has the weekly report.\n\n{TEXT_REPEAT}"

    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running", reply))

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.WORKING
    assert _repeat_of(task) == (OTTO_REPEAT, FRIDAY_BUTTON, "0 8 * * 5", "offered")

    await turn_ends(user_id, thread, 2, _teammate_reports(otto_chat))

    [done] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert done.status == S.DONE
    assert done.next_step == task.next_step


def _teammate_answers(otto_chat: str, reply: str) -> list[ChatMessage]:
    """The teammate's turn with no file: the work Otto sent and its report
    in words, ending with *reply*."""
    return [_teammate_reports(otto_chat)[0], assistant_row(1, reply)]


async def _home_result(user_id: str, task_id: str) -> tuple[bool, bool]:
    """Whether Home shows *task_id* as a result, and whether that card reads
    as seen."""
    feed = await load_home_feed(user_id, datetime.now(UTC))
    shown = [c for c in feed.cards if c.kind == "result" and c.task.id == task_id]
    return bool(shown), bool(shown) and shown[0].task.seen


async def test_a_repeat_offered_as_the_work_comes_back_with_no_file_shows_on_home(
    user_id,
):
    """The teammate reports in words and offers a repeat: the close has no
    file, count or step done, but the repeat is something to show, so the
    result is on Home, new, with its row."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    reply = f"This week's numbers are up 4%.\n\n{TEXT_REPEAT}"

    await turn_ends(user_id, thread, 2, _teammate_answers(otto_chat, reply))

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.DONE and task.seen_at is None
    assert _repeat_of(task) == (TEXT_REPEAT, FRIDAY_BUTTON, "0 8 * * 5", "offered")
    assert await _home_result(user_id, task.id) == (True, False)


async def test_otto_s_repeat_after_a_quiet_finish_brings_the_result_to_home(user_id):
    """The teammate's report had nothing to show, so it closed seen; Otto's
    next reply offers a repeat for it, and the result comes to Home, new."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    await turn_ends(
        user_id, thread, 2, _teammate_answers(otto_chat, "Numbers are up 4%.")
    )
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.DONE and task.seen_at == task.finished_at
    assert await _home_result(user_id, task.id) == (False, False)

    await _otto_answers_again(
        user_id, otto_chat, f"Here is the weekly report.\n\n{TEXT_REPEAT}"
    )

    kept = await expert_tasks.get_expert_task(task.id, user_id)
    assert _repeat_of(kept) == (OTTO_REPEAT, FRIDAY_BUTTON, "0 8 * * 5", "offered")
    assert kept is not None and kept.seen_at is None
    assert await _home_result(user_id, task.id) == (True, False)


@pytest.mark.parametrize(
    "data, state, replaced",
    [
        ({"repeats": False, "by": "keeper"}, "offered", True),
        ({"repeats": False}, "offered", False),
        ({"repeats": False, "by": "keeper"}, "declined", False),
    ],
    ids=["level 3's one-time step", "a step the tool wrote", "a step answered"],
)
async def test_otto_s_text_repeat_replaces_only_a_one_time_step_the_keeper_wrote(
    user_id, data, state, replaced
):
    """The teammate's keeper often runs first and gives the finished task
    level 3's one-time step; Otto's repeat takes its place. A step a tool
    call wrote, or one the person answered, stays."""
    otto_chat, task = await _delegated_and_done(user_id)
    step = ONE_TIME.model_copy(update={"state": state})
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(next_step=step),
        events=[
            ExpertTaskEventDraft(
                kind="next_step_offered", level=3 if "by" in data else None, data=data
            )
        ],
    )

    await _otto_answers_again(
        user_id, otto_chat, f"Here is the weekly report.\n\n{TEXT_REPEAT}"
    )

    kept = await expert_tasks.get_expert_task(task.id, user_id)
    repeat = (OTTO_REPEAT, FRIDAY_BUTTON, "0 8 * * 5", "offered")
    assert _repeat_of(kept) == (
        repeat if replaced else (step.ask, step.button, None, state)
    )


async def test_a_repeat_otto_offers_while_the_work_is_open_stays_when_it_finishes(
    user_id, small_model, mocker
):
    """Otto's ``offer_next_step`` in the turn the work went out: the tool
    takes the open task Otto handed out, and the teammate's keeper, closing
    it later, asks level 3 for no step of its own."""
    mocker.patch.object(offer_next_step, "tasks_enabled", return_value=True)
    small_model.return_value = words_reply(
        result="Wrote the weekly report",
        next_ask="Want me to turn the report into slides?",
        next_button="Yes, make the slides",
        next_title="Slides from the weekly report",
    )
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    session = ChatSession.new(user_id=user_id, dry_run=False)
    session.session_id = otto_chat

    offered = await OfferNextStepTool()._execute(
        user_id=user_id,
        session=session,
        ask="Want this every Friday at 8:00?",
        button="Yes, every Friday",
        title="Weekly report",
        prompt="Write this week's report again.",
        cron="0 8 * * 5",
    )

    assert isinstance(offered, NextStepOfferedResponse)
    await turn_ends(user_id, thread, 2, _teammate_reports(otto_chat))
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.DONE
    assert _repeat_of(task) == (
        "Want this every Friday at 8:00?",
        FRIDAY_BUTTON,
        "0 8 * * 5",
        "offered",
    )


_ANTHROPIC = ("anthropic", "Anthropic")


def _teammate_asks_for_a_sign_in(otto_chat: str) -> list[ChatMessage]:
    """The teammate's turn up to the "Connect your apps" card: the work Otto
    sent, a to-do list, then a tool that needs an account the person has not
    connected."""
    return [
        _teammate_reports(otto_chat)[0],
        *todo_call(
            1,
            "call-t1",
            ("Read the new posts", "completed"),
            ("Draft the summary", "in_progress"),
            ("Check the summary", "pending"),
            ("Save it as summary.md", "pending"),
        ),
        *setup_card(3, "call-run", _ANTHROPIC),
    ]


async def test_a_teammate_that_finishes_without_the_sign_in_is_done(user_id):
    """The teammate asks for a sign-in, then does the work another way in
    the same turn: every step ticked and the file saved. The ask is closed
    and the task is Done with its file, under Ready for you; it never waits
    beside a full set of ticked steps."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    rows = [
        *_teammate_asks_for_a_sign_in(otto_chat),
        *todo_call(
            5,
            "call-t2",
            ("Read the new posts", "completed"),
            ("Draft the summary", "completed"),
            ("Check the summary", "completed"),
            ("Save it as summary.md", "completed"),
        ),
        *file_written(7, "call-f", "summary.md"),
        assistant_row(9, "The summary is in summary.md."),
    ]

    await turn_ends(user_id, thread, 2, rows)

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.status, task.waiting_on) == (S.DONE, None)
    assert task.result is not None
    assert [file.name for file in task.result.files] == ["summary.md"]
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [card.kind for card in feed.cards if card.task.id == task.id] == ["result"]


async def test_a_teammate_waiting_on_a_sign_in_names_the_app(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    rows = [
        *_teammate_asks_for_a_sign_in(otto_chat),
        assistant_row(5, "I need your Anthropic account to draft it."),
    ]

    await turn_ends(user_id, thread, 2, rows)

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.status, task.waiting_on) == (S.NEEDS_YOU, "You to connect Anthropic")
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [
        (card.kind, card.ask) for card in feed.cards if card.task.id == task.id
    ] == [("setup", "Connect Anthropic so I can draft the summary?")]
