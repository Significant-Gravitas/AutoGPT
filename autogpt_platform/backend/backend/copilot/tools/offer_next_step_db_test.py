"""``offer_next_step`` stores the one next step on the chat's task (against
the real Postgres)."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import prisma.models
import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.context import set_turn_unattended
from backend.copilot.model import ChatSession
from backend.copilot.tools import offer_next_step
from backend.copilot.tools.models import ErrorResponse, NextStepOfferedResponse
from backend.copilot.tools.offer_next_step import OfferNextStepTool
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskResult

pytestmark = pytest.mark.asyncio(loop_scope="session")

STEP = {
    "ask": "Want me to send these every Monday?",
    "button": "Yes, every Monday",
    "title": "Send the weekly invoices",
    "prompt": "Send this week's invoices to the clients on the list.",
    "cron": "0 9 * * 1",
}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(offer_next_step, "tasks_enabled", return_value=True)


def _session(user_id: str, chat_id: str) -> ChatSession:
    session = ChatSession.new(user_id=user_id, dry_run=False)
    session.session_id = chat_id
    return session


async def _offer(user_id: str, chat_id: str, **args):
    return await OfferNextStepTool()._execute(
        user_id=user_id, session=_session(user_id, chat_id), **(STEP | args)
    )


async def test_the_step_is_stored_on_the_chats_open_task(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id)

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is not None
    assert stored.next_step.model_dump() == STEP | {
        "button": "Yes, every Monday at 9:00 AM",
        "state": "offered",
    }
    events = await expert_tasks.list_task_events(task.id, user_id)
    assert "next_step_offered" in [event.kind for event in events]


@pytest.mark.parametrize(
    "cron, button",
    [("0 9 * * 1", "Yes, every Monday at 9:00 AM"), (None, "Yes, just this once")],
)
async def test_a_repeat_s_button_says_when_it_repeats_whatever_the_model_wrote(
    user_id, cron, button
):
    """A click on the button sets up what it says: a repeat's words come from
    its cron, not from the model, which may have read a page nobody saw."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id, button="Yes, just this once", cron=cron)

    assert isinstance(result, NextStepOfferedResponse) and result.button == button
    assert f'"{button}"' in result.message
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is not None
    assert stored.next_step.button == button


async def _finished(user_id: str, chat_id: str, ago: timedelta) -> str:
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.DONE, finished_at=datetime.now(UTC) - ago
        ),
        events=[],
    )
    return task.id


async def test_a_task_that_just_finished_takes_the_step(user_id):
    chat_id = await new_chat(user_id)
    task_id = await _finished(user_id, chat_id, timedelta(minutes=5))

    result = await _offer(user_id, chat_id, cron=None)

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is not None
    assert stored.next_step.cron is None


async def test_a_task_that_finished_long_ago_takes_no_step(user_id):
    """Days later, a step would land on an old card and replace the one it
    offered then; the Expert is told there is no task instead."""
    chat_id = await new_chat(user_id)
    task_id = await _finished(user_id, chat_id, timedelta(days=2))

    result = await _offer(user_id, chat_id)

    assert isinstance(result, ErrorResponse)
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is None


async def _handed_out(
    user_id: str, from_chat: str, ago: timedelta | None, **fields: object
) -> str:
    """A task this chat handed to another chat; finished *ago*, else open."""
    other = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(
        task_draft(
            user_id,
            other,
            origin=ExpertTaskOrigin.HANDOFF,
            from_session_id=from_chat,
            **fields,
        )
    )
    if ago is not None:
        await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(
                status=ExpertTaskStatus.DONE, finished_at=datetime.now(UTC) - ago
            ),
            events=[],
        )
    return task.id


async def test_in_otto_s_chat_the_step_goes_on_the_handed_out_task_that_just_finished(
    user_id,
):
    """Otto's chat has no task of its own when the work went to an Expert:
    the step attaches to the task it handed out, so its pointer card offers
    it, instead of the tool failing and Otto offering it in text."""
    otto_chat = await new_chat(user_id)
    task_id = await _handed_out(user_id, otto_chat, timedelta(minutes=2))

    result = await _offer(user_id, otto_chat, cron=None)

    assert isinstance(result, NextStepOfferedResponse)
    assert result.task_id == task_id
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is not None
    assert (stored.next_step.button, stored.next_step.state) == (
        STEP["button"],
        "offered",
    )


async def test_of_two_handed_out_tasks_the_one_that_finished_last_takes_the_step(
    user_id,
):
    otto_chat = await new_chat(user_id)
    earlier = await _handed_out(user_id, otto_chat, timedelta(minutes=30))
    latest = await _handed_out(user_id, otto_chat, timedelta(minutes=1))

    result = await _offer(user_id, otto_chat, cron=None)

    assert isinstance(result, NextStepOfferedResponse) and result.task_id == latest
    stored = await expert_tasks.get_expert_task(earlier, user_id)
    assert stored is not None and stored.next_step is None


# A weekly repeat, as Otto offered it for a teammate's summary.
FRIDAY = {"cron": "0 8 * * 5"}


@pytest.mark.parametrize(
    "status", [ExpertTaskStatus.WORKING, ExpertTaskStatus.NEEDS_YOU]
)
async def test_in_otto_s_chat_the_handed_out_task_still_open_takes_the_step(
    user_id, status
):
    """The work that came back in Otto's reply is still open while its own
    chat's keeper runs (and on the preview it sat at Needs you for a
    sign-in): the step goes on it, and shows once the task is Done, instead
    of the tool refusing and Otto offering the repeat in text."""
    otto_chat = await new_chat(user_id)
    task_id = await _handed_out(user_id, otto_chat, None, status=status)

    result = await _offer(user_id, otto_chat, **FRIDAY)

    assert isinstance(result, NextStepOfferedResponse)
    assert result.task_id == task_id
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is not None
    assert (
        stored.next_step.cron,
        stored.next_step.button,
        stored.next_step.state,
    ) == ("0 8 * * 5", "Yes, every Friday at 8:00 AM", "offered")


async def test_the_task_handed_out_last_takes_the_step(user_id):
    """In the turn the newest work came back, an older task Otto handed out
    may be Done while the newest is still open; the reply is about the
    newest."""
    otto_chat = await new_chat(user_id)
    earlier = await _handed_out(user_id, otto_chat, timedelta(minutes=30))
    latest = await _handed_out(user_id, otto_chat, None)

    result = await _offer(user_id, otto_chat, **FRIDAY)

    assert isinstance(result, NextStepOfferedResponse) and result.task_id == latest
    stored = await expert_tasks.get_expert_task(earlier, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_newer_finished_task_wins_over_an_older_one_still_open(user_id):
    otto_chat = await new_chat(user_id)
    older = await _handed_out(user_id, otto_chat, None)
    newer = await _handed_out(user_id, otto_chat, timedelta(minutes=1))

    result = await _offer(user_id, otto_chat, **FRIDAY)

    assert isinstance(result, NextStepOfferedResponse) and result.task_id == newer
    stored = await expert_tasks.get_expert_task(older, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_cancelled_handed_out_task_never_takes_the_step(user_id):
    otto_chat = await new_chat(user_id)
    task_id = await _handed_out(
        user_id, otto_chat, None, status=ExpertTaskStatus.CANCELLED
    )

    assert isinstance(await _offer(user_id, otto_chat), ErrorResponse)
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_handed_out_task_that_finished_long_ago_takes_no_step(user_id):
    """The refusal says to end the reply without an offer, as the tool's
    other refusals do, so the model does not write the offer as text."""
    otto_chat = await new_chat(user_id)
    task_id = await _handed_out(user_id, otto_chat, timedelta(days=2))

    result = await _offer(user_id, otto_chat)

    assert isinstance(result, ErrorResponse)
    assert "End your reply without an offer." in result.message
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is None


@pytest.mark.parametrize(
    "status",
    [ExpertTaskStatus.WORKING, ExpertTaskStatus.NEEDS_YOU, ExpertTaskStatus.STUCK],
)
async def test_a_handed_out_task_left_open_for_days_takes_no_step(user_id, status):
    """A handoff can sit open for weeks (waiting on a sign-in, stuck);
    Otto's offer today is about something else, so it never lands on that
    old card, and the model is told to end without an offer."""
    otto_chat = await new_chat(user_id)
    task_id = await _handed_out(user_id, otto_chat, None, status=status)
    days_ago = datetime.now(UTC) - timedelta(days=5)
    await prisma.models.ExpertTask.prisma().update(
        where={"id": task_id}, data={"createdAt": days_ago, "updatedAt": days_ago}
    )
    stale = await expert_tasks.get_expert_task(task_id, user_id)
    assert stale is not None and stale.updated_at < datetime.now(UTC) - timedelta(
        days=4
    )

    result = await _offer(user_id, otto_chat, **FRIDAY)

    assert isinstance(result, ErrorResponse)
    assert "End your reply without an offer." in result.message
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_handed_out_task_open_for_days_still_moving_takes_the_step(user_id):
    """Long work still moving (its own chat's keeper wrote to it this hour)
    is what Otto's reply is about when it comes back."""
    otto_chat = await new_chat(user_id)
    task_id = await _handed_out(user_id, otto_chat, None)
    days_ago = datetime.now(UTC) - timedelta(days=5)
    await prisma.models.ExpertTask.prisma().update(
        where={"id": task_id}, data={"createdAt": days_ago}
    )

    result = await _offer(user_id, otto_chat, **FRIDAY)

    assert isinstance(result, NextStepOfferedResponse) and result.task_id == task_id


async def test_the_chat_s_own_task_comes_before_one_it_handed_out(user_id):
    chat_id = await new_chat(user_id)
    await _handed_out(user_id, chat_id, timedelta(minutes=1))
    own = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id)

    assert isinstance(result, NextStepOfferedResponse) and result.task_id == own.id


async def test_another_user_s_handed_out_task_never_takes_the_step(user_id):
    otto_chat = await new_chat(user_id)
    async with task_user() as someone_else:
        theirs = await new_chat(someone_else)
        task = await expert_tasks.create_expert_task(
            task_draft(
                someone_else,
                theirs,
                origin=ExpertTaskOrigin.HANDOFF,
                from_session_id=otto_chat,
            )
        )

        assert isinstance(await _offer(user_id, otto_chat), ErrorResponse)
        stored = await expert_tasks.get_expert_task(task.id, someone_else)
        assert stored is not None and stored.next_step is None


async def test_a_chat_with_no_task_offers_nothing(user_id):
    chat_id = await new_chat(user_id)

    result = await _offer(user_id, chat_id)

    assert isinstance(result, ErrorResponse)
    assert "End your reply without an offer." in result.message


async def test_a_repeat_that_is_not_a_schedule_is_refused(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id, cron="every monday")

    assert isinstance(result, ErrorResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_step_the_customer_already_answered_is_not_replaced(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    assert isinstance(await _offer(user_id, chat_id), NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is not None
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=stored.version,
        changes=ExpertTaskChanges(
            next_step=stored.next_step.model_copy(update={"state": "declined"})
        ),
        events=[],
    )

    result = await _offer(user_id, chat_id, title="Something else")

    assert isinstance(result, ErrorResponse)
    after = await expert_tasks.get_expert_task(task.id, user_id)
    assert after is not None and after.next_step is not None
    assert after.next_step.title == STEP["title"]


async def test_with_tasks_off_nothing_is_stored(user_id, tasks_on):
    tasks_on.return_value = False
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    assert isinstance(await _offer(user_id, chat_id), ErrorResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_turn_nobody_watches_offers_no_next_step(user_id):
    """A scheduled turn reads things nobody watches it read; a step it words
    would become standing work at one click, so it offers none."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    session = _session(user_id, chat_id)
    set_turn_unattended(session, scheduled=True)
    try:
        result = await OfferNextStepTool()._execute(
            user_id=user_id, session=session, **STEP
        )
    finally:
        set_turn_unattended(session, scheduled=False)

    assert isinstance(result, ErrorResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is None


FOUND = "Three of the five venues have the date free."
POINTS = [
    "The Harbour Room holds 80 people",
    "Two venues want a deposit by Friday",
    "The Old Mill has no parking",
]


async def test_what_was_found_and_its_points_are_stored_with_the_step(user_id):
    """The result leads with the Expert's own sentence on what was found and
    up to three points, given with the step; what the result already
    counted stays."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(result=ExpertTaskResult(sent=2, verb="sent")),
        events=[],
    )

    result = await _offer(user_id, chat_id, found=FOUND, points=POINTS)

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.result is not None
    assert (stored.result.found, stored.result.points) == (FOUND, POINTS)
    assert (stored.result.sent, stored.result.verb) == (2, "sent")
    assert stored.next_step is not None and stored.next_step.title == STEP["title"]


async def test_points_that_break_the_card_rules_are_left_out(user_id):
    """Each point is one plain line of at most 100 characters, with no link
    or markup; at most three are kept, in the order given."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    points = [
        "The venue list " + "runs on and on " * 7,
        "The prices are at https://example.com/venues",
        "A `code` claim",
        "Two lines\nin one point",
        *POINTS,
        "A fourth point that fits",
    ]

    result = await _offer(user_id, chat_id, found=FOUND, points=points)

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.result is not None
    assert stored.result.points == POINTS


@pytest.mark.parametrize(
    "found",
    [
        "The venues " + "came back with dates and prices " * 5,
        "See the full list at https://example.com/venues.",
        "One line\nand another",
    ],
)
async def test_a_found_line_that_breaks_the_card_rules_is_left_out(user_id, found):
    """The step is still stored: the result then leads with the keeper's own
    line, as it would with none given."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id, found=found, points=POINTS)

    assert isinstance(result, NextStepOfferedResponse)
    assert "found" in result.message
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.result is not None
    assert (stored.result.found, stored.result.points) == ("", POINTS)
    assert stored.next_step is not None


async def test_a_step_offered_again_without_them_keeps_what_was_found(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await _offer(user_id, chat_id, found=FOUND, points=POINTS)

    again = await _offer(user_id, chat_id, title="Book the Harbour Room")

    assert isinstance(again, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.result is not None
    assert (stored.result.found, stored.result.points) == (FOUND, POINTS)
    assert stored.next_step is not None
    assert stored.next_step.title == "Book the Harbour Room"


async def test_a_task_that_just_finished_keeps_its_result_line_and_gains_them(
    user_id,
):
    chat_id = await new_chat(user_id)
    task_id = await _finished(user_id, chat_id, timedelta(minutes=5))
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(result=ExpertTaskResult(summary="Checked 5 venues")),
        events=[],
    )

    await _offer(user_id, chat_id, cron=None, found=FOUND, points=POINTS[:1])

    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.result is not None
    assert stored.result.summary == "Checked 5 venues"
    assert (stored.result.found, stored.result.points) == (FOUND, POINTS[:1])


async def test_a_later_step_with_points_but_no_found_keeps_the_found_it_has(user_id):
    """The keeper led a finished task with the pick from its finishing reply;
    a step offered on it within the hour that gives points alone keeps that
    lead and takes the points."""
    chat_id = await new_chat(user_id)
    task_id = await _finished(user_id, chat_id, timedelta(minutes=5))
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(result=ExpertTaskResult(found=FOUND)),
        events=[],
    )

    result = await _offer(user_id, chat_id, cron=None, points=POINTS[:2])

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.result is not None
    assert (stored.result.found, stored.result.points) == (FOUND, POINTS[:2])
