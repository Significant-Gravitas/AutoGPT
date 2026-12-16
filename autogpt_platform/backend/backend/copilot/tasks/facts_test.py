"""The facts level 1 reads: what the new rows say, and whether a linked
routine or follow-up is still set to run (stores mocked)."""

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.model import ChatSessionInfo
from backend.copilot.tasks import facts
from backend.copilot.tasks.chat_rows_fixtures import (
    ONBOARDING_ANSWER,
    assistant_row,
    call_row,
    file_written,
    held_result,
    onboarding_card,
    setup_card,
    tool_row,
    user_row,
)
from backend.copilot.tasks.facts import row_facts, still_scheduled
from backend.copilot.tasks.start import ChatRead
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskFile,
    ExpertTaskLink,
    ExpertTaskLinkKind,
    ExpertTaskStep,
)

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def _link(kind: ExpertTaskLinkKind, ref_id: str, **data: Any) -> ExpertTaskLink:
    return ExpertTaskLink(
        id=f"link-{ref_id}",
        task_id="task-1",
        kind=kind,
        ref_id=ref_id,
        tool_call_id="",
        state=None,
        data=data,
        created_at=NOW,
        updated_at=NOW,
    )


@pytest.fixture
def routines(mocker):
    """The user's routines by owner (None = the account's own)."""
    owned: dict[str | None, list[MagicMock]] = {}
    experts = MagicMock()
    experts.list_routines = AsyncMock(
        side_effect=lambda _user, owner: owned.get(owner, [])
    )
    mocker.patch.object(facts, "experts_db", return_value=experts)
    return owned, experts


@pytest.fixture
def schedules(mocker):
    jobs: list[MagicMock] = []
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(side_effect=lambda **_: jobs)
    mocker.patch.object(facts, "get_scheduler_client", return_value=scheduler)
    return jobs, scheduler


def _routine(routine_id: str, enabled: bool) -> MagicMock:
    return MagicMock(id=routine_id, enabled=enabled)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_a_routine_counts_while_its_owner_has_it_switched_on(routines, enabled):
    owned, experts = routines
    owned["expert-1"] = [_routine("routine-1", enabled)]

    scheduled = await still_scheduled(
        "user-1", None, [_link("routine", "routine-1", expert_id="expert-1")]
    )

    assert scheduled is enabled
    experts.list_routines.assert_awaited_once_with("user-1", "expert-1")


@pytest.mark.asyncio
async def test_a_routine_the_user_does_not_own_never_counts(routines):
    """The routine id came from a chat row: it is only read through the
    user's own routines, never by id alone."""
    owned, experts = routines
    owned["expert-1"] = [_routine("mine", True)]

    scheduled = await still_scheduled(
        "user-1", "expert-1", [_link("routine", "someone-elses")]
    )

    assert scheduled is False
    experts.get_routine.assert_not_called()


@pytest.mark.asyncio
async def test_a_link_that_names_no_owner_reads_the_tasks_expert(routines):
    owned, experts = routines
    owned["expert-2"] = [_routine("routine-1", True)]

    assert await still_scheduled("u", "expert-2", [_link("routine", "routine-1")])
    experts.list_routines.assert_awaited_once_with("u", "expert-2")


@pytest.mark.asyncio
async def test_a_follow_up_counts_while_its_schedule_is_there(routines, schedules):
    jobs, _ = schedules
    jobs.append(MagicMock(id="job-7"))

    assert await still_scheduled("u", None, [_link("followup", "job-7")]) is True
    assert await still_scheduled("u", None, [_link("followup", "job-8")]) is False


@pytest.mark.asyncio
async def test_no_link_is_not_scheduled_without_reading_anything(routines, schedules):
    _, experts = routines
    _, scheduler = schedules

    assert await still_scheduled("u", None, []) is False
    experts.list_routines.assert_not_called()
    scheduler.get_execution_schedules.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["routine", "followup"])
async def test_a_check_that_fails_is_unsure(
    routines, schedules, failing: ExpertTaskLinkKind
):
    _, experts = routines
    _, scheduler = schedules
    experts.list_routines.side_effect = RuntimeError("down")
    scheduler.get_execution_schedules.side_effect = RuntimeError("down")

    assert await still_scheduled("u", None, [_link(failing, "x")]) is None


def test_the_rows_say_when_the_customer_last_wrote_and_where_each_answer_is():
    rows = [
        user_row(1, "Send it"),
        held_result(2, review_id="r", tool_call_id="c", outcome="unknown"),
        user_row(3, "I checked, it went"),
        assistant_row(4, "Thanks."),
    ]

    found = row_facts(rows, after_sequence=0)

    assert found.customer_wrote_at == 3
    assert [(a.outcome, a.sequence) for a in found.held] == [("unknown", 2)]
    assert row_facts(rows[3:], after_sequence=0).customer_wrote_at is None


def test_only_the_file_tool_attaches_a_file():
    written = {"type": "workspace_file_written", "file_id": "f-1", "name": "a.csv"}
    rows = [
        call_row(1, "w", "write_workspace_file", {}),
        tool_row(2, "w", written),
        call_row(3, "b", "bash_exec", {}),
        tool_row(4, "b", written | {"file_id": "someone-elses"}),
    ]

    assert row_facts(rows, after_sequence=0).files == [
        ExpertTaskFile(id="f-1", name="a.csv")
    ]


def test_the_opening_question_card_is_open_until_the_customer_types():
    """The card waits on the person until they write in the chat (an answer
    on the card, a skip or anything else, as the chat reads it); rows the
    platform writes do not answer it, and a card the tool refused never
    opened."""
    card = onboarding_card(1, "o")
    platform = held_result(4, review_id="r", tool_call_id="c", outcome="approved")

    assert row_facts(card, after_sequence=0).card_open is True
    others = [*card, assistant_row(3, "Hi"), platform]
    assert row_facts(others, after_sequence=0).card_open is True
    answered = [*card, user_row(3, ONBOARDING_ANSWER)]
    assert row_facts(answered, after_sequence=0).card_open is False
    refused = onboarding_card(1, "o", refused=True)
    assert row_facts(refused, after_sequence=0).card_open is False
    assert row_facts([user_row(1, "Hello")], after_sequence=0).card_open is False


def test_a_reply_that_cannot_be_read_costs_the_lead_and_nothing_else(mocker):
    """The keeper never fails a task's keeping on the reply's conclusion:
    the other facts still come through."""
    mocker.patch.object(facts, "reply_conclusion", side_effect=RuntimeError)

    read = row_facts(
        [user_row(1, "Go on."), assistant_row(2, "**My pick is Buffer.**")],
        after_sequence=0,
    )

    assert (read.fresh, read.customer_wrote_at, read.conclusion) == (True, 1, None)


def _open_task() -> ExpertTask:
    return ExpertTask(
        id="task-1",
        user_id="user-1",
        expert_id=None,
        session_id="sess-1",
        from_session_id=None,
        start_message_id=None,
        start_sequence=None,
        origin_ref="turn:turn-0",
        title="Social scheduling tools",
        status=ExpertTaskStatus.WORKING,
        origin=ExpertTaskOrigin.TODO_LIST,
        steps=[ExpertTaskStep(name="Compare prices", state="done")],
        standing=None,
        waiting_on=None,
        result=None,
        next_step=None,
        last_sequence=0,
        skipped_at=None,
        seen_at=None,
        finished_at=None,
        last_turn_at=None,
        version=1,
        created_at=NOW,
        updated_at=NOW,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("holds_chat_facts", [True, False])
async def test_only_the_task_that_holds_the_chat_s_facts_reads_the_reply(
    mocker, holds_chat_facts: bool
):
    """Each open task in the chat is kept in turn; the reply's conclusion is
    only ever given to the one this run's signals tie to, so no other task's
    keeping reads the reply."""
    read_reply = mocker.patch.object(
        facts, "reply_conclusion", return_value="My pick is Buffer."
    )
    db = MagicMock()
    db.list_task_links = AsyncMock(return_value=[])
    db.read_task_asks = AsyncMock(return_value=None)
    mocker.patch.object(facts, "expert_tasks_db", return_value=db)
    read = ChatRead(
        session=ChatSessionInfo(
            session_id="sess-1",
            user_id="user-1",
            usage=[],
            started_at=NOW,
            updated_at=NOW,
        ),
        rows=[user_row(1, "Go on."), assistant_row(2, "**My pick is Buffer.**")],
        fresh_from=1,
        last_sequence=2,
    )

    gathered = await facts.gather_facts(
        read,
        _open_task(),
        outcome="completed",
        paused=False,
        waiting_cards={},
        holds_chat_facts=holds_chat_facts,
    )

    assert gathered.rows.conclusion == (
        "My pick is Buffer." if holds_chat_facts else None
    )
    assert read_reply.call_count == (1 if holds_chat_facts else 0)


GITHUB = ("github", "GitHub")
NOTION = ("notion", "Notion")


@pytest.mark.parametrize(
    "rows, app",
    [
        pytest.param(
            setup_card(1, "c", GITHUB, tool="connect_integration"),
            "GitHub",
            id="connect_integration",
        ),
        pytest.param(setup_card(1, "r", ("reddit", "Reddit")), "Reddit", id="a block"),
        pytest.param(
            setup_card(1, "r", GITHUB, NOTION), "GitHub and Notion", id="two apps"
        ),
        pytest.param(
            setup_card(1, "r", GITHUB, GITHUB), "GitHub", id="the same app twice"
        ),
        pytest.param(
            [*setup_card(1, "a", GITHUB), *setup_card(3, "b", NOTION)],
            "Notion",
            id="the newest sign-in",
        ),
    ],
)
def test_a_sign_in_names_the_app_it_asks_for(rows, app):
    """The "Connect your apps" card names each app; the newest one asked is
    what the task waits on."""
    found = row_facts(rows, after_sequence=0)

    assert (found.sign_in_needed, found.model_dump().get("sign_in_app")) == (True, app)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            setup_card(1, "r", GITHUB, NOTION, ("slack", "Slack")), id="three apps"
        ),
        pytest.param(
            setup_card(1, "m", ("mcp", "Mcp"), tool="run_mcp_tool", agent_name="x.dev"),
            id="an MCP server",
        ),
        pytest.param(setup_card(1, "h", ("http", "Http")), id="a web request"),
        pytest.param(setup_card(1, "j", ("jobs_board", "Jobs Board")), id="off copy"),
        pytest.param(
            [
                call_row(1, "n", "run_agent", {}),
                tool_row(2, "n", {"type": "need_login", "message": "Sign in"}),
            ],
            id="need_login",
        ),
    ],
)
def test_a_sign_in_that_names_no_app_a_card_may_show_names_none(rows):
    found = row_facts(rows, after_sequence=0)

    assert (found.sign_in_needed, found.model_dump().get("sign_in_app")) == (
        True,
        None,
    )


@pytest.mark.parametrize(
    "rows, filed_after",
    [
        pytest.param(
            [*setup_card(1, "r", GITHUB), *file_written(3, "f", "summary.md")],
            True,
            id="saved after the sign-in",
        ),
        pytest.param(
            [*file_written(1, "f", "summary.md"), *setup_card(3, "r", GITHUB)],
            False,
            id="saved before the sign-in",
        ),
    ],
)
def test_the_rows_say_whether_a_file_was_saved_after_the_sign_in(rows, filed_after):
    """Work with no to-do list that saved a file after the sign-in finished
    without it."""
    found = row_facts(rows, after_sequence=0)

    assert (found.sign_in_needed, found.model_dump().get("filed_after_sign_in")) == (
        True,
        filed_after,
    )


def test_a_sign_in_the_person_wrote_back_to_names_nothing():
    rows = [*setup_card(1, "r", GITHUB), user_row(3, "Connected it")]

    found = row_facts(rows, after_sequence=0)

    assert (found.sign_in_needed, found.model_dump().get("sign_in_app")) == (
        False,
        None,
    )
