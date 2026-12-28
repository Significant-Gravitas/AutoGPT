"""``data.expert_task_emails`` against the real Postgres: which tasks hold
something no email told, and when an account is due. A task here that needs
the person waits on an approval card (``expert_task_email_fixtures``)."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import (
    ChatSession,
    ExpertTask,
    ExpertTaskLink,
    Organization,
    OrgMember,
    PendingHumanReview,
    Team,
    TeamMember,
)

from backend.api.features.orgs.team_db import create_team
from backend.data import expert_task_emails, expert_tasks
from backend.data.expert_task_email_fixtures import (
    ask_again,
    enter,
    move_back,
    park_card,
    task_in,
    window,
)
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_team_org,
    task_user,
)
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskResult
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
_NOW = datetime.now(UTC)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _task(
    user_id: str, status: ExpertTaskStatus, *, now: datetime = _NOW, **fields
) -> str:
    return await task_in(user_id, status, now=now, **fields)


async def _due(user_id: str, now: datetime = _NOW):
    return await expert_task_emails.list_due_task_emails(user_id, window(now))


async def _record(user_id: str, due) -> list:
    return await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window(_NOW)
    )


async def test_a_task_that_needs_you_and_a_finished_one_are_due(user_id):
    expert = await new_expert(user_id)
    needs = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your OK on the first email",
        expert_id=expert,
        entered_minutes_ago=40,
    )
    done = await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="20 agencies found"),
        entered_minutes_ago=20,
        origin_ref="call-2",
    )

    due = await _due(user_id)

    assert [(d.task_id, d.status) for d in due] == [
        (needs, S.NEEDS_YOU),
        (done, S.DONE),
    ]
    assert (due[0].expert_name, due[0].waiting_on) == (
        "Scout",
        "Your OK on the first email",
    )
    assert due[1].expert_name is None
    assert due[1].result == ExpertTaskResult(summary="20 agencies found")
    assert all(d.state_key and d.user_id == user_id for d in due)


@pytest.mark.parametrize(
    "status", [S.WORKING, S.SCHEDULED, S.STUCK, S.CANCELLED, S.DONE]
)
async def test_other_states_and_a_finish_without_a_result_are_not_due(user_id, status):
    await _task(user_id, status)

    assert await _due(user_id) == []


async def test_a_result_emptied_to_json_null_is_read_as_none(user_id):
    needs = await _task(
        user_id, S.NEEDS_YOU, result=ExpertTaskResult(summary="Half done")
    )
    done = await _task(
        user_id, S.DONE, result=ExpertTaskResult(summary="Done"), origin_ref="call-2"
    )
    for task_id in (needs, done):
        task = await expert_tasks.get_expert_task(task_id, user_id)
        assert task is not None
        await expert_tasks.update_expert_task(
            task_id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(clear=frozenset({"result"})),
            events=[],
        )

    [due] = await _due(user_id)

    assert (due.task_id, due.result) == (needs, None)


async def test_a_seen_result_is_not_due_unless_it_was_seen_before_it_came(
    user_id,
):
    task_id = await _task(user_id, S.DONE, result=ExpertTaskResult(summary="Done"))
    await ExpertTask.prisma().update(where={"id": task_id}, data={"seenAt": _NOW})
    assert await _due(user_id) == []

    earlier = _NOW - timedelta(hours=1)
    await ExpertTask.prisma().update(where={"id": task_id}, data={"seenAt": earlier})
    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_a_result_seen_as_it_closed_is_never_due(user_id):
    """The keeper marks a task that closed with nothing to show seen in the
    write that closes it, at its finish time, while the entry into DONE is
    stamped by the database a moment later: seen all the same."""
    task_id = await _task(user_id, S.DONE, result=ExpertTaskResult(summary="Done"))
    # The fixture's entry into DONE is 30 minutes back; the keeper's clock
    # read just before its write.
    finished = _NOW - timedelta(minutes=30, milliseconds=5)
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"finishedAt": finished, "seenAt": finished}
    )

    assert await _due(user_id) == []


async def test_a_task_skipped_since_it_entered_its_state_is_not_due(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=30)
    skipped = _NOW - timedelta(minutes=20)
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"skippedAt": skipped, "updatedAt": skipped}
    )
    assert await _due(user_id) == []

    before_it_entered = _NOW - timedelta(minutes=40)
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"skippedAt": before_it_entered}
    )
    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_a_later_write_does_not_restart_the_quiet_period(user_id):
    """Only entering a state starts its quiet period: a seen mark, a skip of
    an earlier state or the keeper's reading point moving on does not."""
    task_id = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=30)
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={"seenAt": _NOW, "lastSequence": 40, "updatedAt": _NOW},
    )

    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_a_task_in_an_archived_chat_is_not_due(user_id):
    chat = await new_chat(user_id)
    await _task(user_id, S.NEEDS_YOU, session_id=chat)
    await ChatSession.prisma().update(where={"id": chat}, data={"archivedAt": _NOW})

    assert await _due(user_id) == []


@pytest.mark.parametrize("minutes_ago", [5, 60 * 49])
async def test_a_state_entered_inside_the_quiet_period_or_before_the_lookback_waits(
    user_id, minutes_ago
):
    await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=minutes_ago)

    assert await _due(user_id) == []


@pytest.mark.parametrize(
    "older, newer, both_due",
    [
        (15, 11, True),  # both quiet: one email with both
        (14, 6, False),  # the newer one is still settling: the account waits
        (45, 1, True),  # the older one has waited past the longest wait
    ],
)
async def test_an_account_waits_for_its_newest_task_up_to_the_longest_wait(
    user_id, older, newer, both_due
):
    first = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=older)
    second = await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="Ready"),
        entered_minutes_ago=newer,
        origin_ref="call-2",
    )

    due = [d.task_id for d in await _due(user_id)]

    assert due == ([first, second] if both_due else [])


async def test_a_state_that_changes_with_no_new_ask_is_not_told_again(user_id):
    """New words with nothing new waiting (no card, no entry): the email told
    all of it already, and it does not make the account due before a task
    that started waiting a minute ago has been quiet."""
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your OK on 2 actions")
    await _record(user_id, await _due(user_id))
    settling = await _task(
        user_id,
        S.NEEDS_YOU,
        entered_minutes_ago=1,
        origin_ref="call-2",
        now=datetime.now(UTC),
    )
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on="Your OK on 3 actions"),
        events=[],
    )

    assert await _due(user_id, datetime.now(UTC)) == []
    later = datetime.now(UTC) + timedelta(minutes=11)
    assert [d.task_id for d in await _due(user_id, later)] == [settling]


async def test_a_new_ask_waits_out_its_own_quiet_period_and_holds_the_account(
    user_id,
):
    """A told task now waiting on something else is a state entered now: it
    does not make the account due through the longest wait, and it waits for
    a task that entered its state a minute ago, then both go in one email."""
    told = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your OK on 1 action",
        entered_minutes_ago=60,
    )
    await _record(user_id, await _due(user_id))
    settling = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your answer",
        entered_minutes_ago=1,
        origin_ref="call-2",
        now=datetime.now(UTC),
    )

    await ask_again(told, user_id, "Your OK on 2 actions")
    asked = datetime.now(UTC)

    assert await _due(user_id, asked) == []
    assert await _due(user_id, asked + timedelta(minutes=5)) == []
    due = await _due(user_id, asked + timedelta(minutes=11))
    assert {d.task_id for d in due} == {told, settling}


@pytest.mark.parametrize("since", ["skipped", "before the lookback"])
async def test_a_new_ask_is_due_though_the_one_before_was_skipped_or_old(
    user_id, since
):
    """Home's skip and the lookback cover the ask they saw; a new approval or
    question on the same task is news, and only this email tells it."""
    entered = 60 if since == "skipped" else 60 * 49
    task_id = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your OK on 1 action",
        entered_minutes_ago=entered,
    )
    if since == "skipped":
        skipped = datetime.now(UTC) - timedelta(minutes=30)
        await ExpertTask.prisma().update(
            where={"id": task_id}, data={"skippedAt": skipped}
        )

    await ask_again(task_id, user_id, "Your OK on 2 actions")
    asked = datetime.now(UTC)

    assert await _due(user_id, asked) == []
    [due] = await _due(user_id, asked + timedelta(minutes=11))
    assert (due.task_id, due.waiting_on) == (task_id, "Your OK on 2 actions")


async def test_a_task_back_to_needing_you_is_due_only_for_something_new(user_id):
    """It stopped needing the person and needs them again: still for the card
    the email told, nothing is new; a card parked since is."""
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your OK on 1 action")
    [first] = await _due(user_id)
    await _record(user_id, [first])

    await enter(task_id, user_id, S.WORKING)
    await enter(task_id, user_id, S.NEEDS_YOU, waiting_on="Your OK on 1 action")
    await move_back(task_id, _NOW - timedelta(minutes=30))
    assert await _due(user_id) == []

    await park_card(task_id, user_id)
    await move_back(task_id, _NOW - timedelta(minutes=20))
    [again] = await _due(user_id)
    assert again.task_id == task_id and set(first.items) < set(again.items)
    assert [r.task_id for r in await _record(user_id, [again])] == [task_id]
    assert await _due(user_id) == []


async def test_one_waiting_card_is_read_with_its_headline_several_without(user_id):
    one = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=40)
    named = await _task(
        user_id, S.NEEDS_YOU, entered_minutes_ago=40, origin_ref="call-2"
    )
    two = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=40, origin_ref="c-3")
    await park_card(two, user_id)
    [review] = await PendingHumanReview.prisma().find_many(
        where={"nodeExecId": {"in": [link.refId for link in await _links(one)]}}
    )
    payload = {**review.payload, "headline": {"ask": "Send", "object": "Hi all"}}
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review.nodeExecId}, data={"payload": SafeJson(payload)}
    )
    [link] = await _links(named)
    await ExpertTaskLink.prisma().update(
        where={"id": link.id},
        data={"data": SafeJson({"headline": "Create library folder “Notes”"})},
    )

    due = {d.task_id: d for d in await _due(user_id)}

    assert (due[one].cards, due[one].card_headline) == (1, "Send “Hi all”")
    assert due[named].card_headline == "Create library folder “Notes”"
    assert (due[two].cards, due[two].card_headline) == (2, None)


async def test_a_result_is_read_with_the_next_step_still_offered(user_id):
    offered = await _task(
        user_id, S.DONE, result=ExpertTaskResult(summary="Done"), entered_minutes_ago=40
    )
    answered = await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="Done"),
        entered_minutes_ago=40,
        origin_ref="call-2",
    )
    step = {"ask": "Again?", "button": "Yes", "title": "Write it weekly", "prompt": "p"}
    for task_id, state in ((offered, "offered"), (answered, "accepted")):
        await ExpertTask.prisma().update(
            where={"id": task_id},
            data={"nextStep": SafeJson({**step, "state": state})},
        )

    due = {d.task_id: d for d in await _due(user_id)}

    assert (due[offered].next_step, due[answered].next_step) == (
        "Write it weekly",
        None,
    )


async def _links(task_id: str) -> list[ExpertTaskLink]:
    return await ExpertTaskLink.prisma().find_many(where={"taskId": task_id})


async def _team_org_chat(user_id: str, member_status: str) -> tuple[str, str, str]:
    """A chat of *user_id*'s in a team organization of theirs, where their
    membership is now *member_status*: the organization, its team, the chat."""
    org_id, team_id = await new_team_org(user_id)
    chat_id = await new_chat(user_id, organization_id=org_id, team_id=team_id)
    await OrgMember.prisma().update_many(
        where={"orgId": org_id, "userId": user_id}, data={"status": member_status}
    )
    return org_id, team_id, chat_id


async def test_a_task_carries_its_chats_organization_and_team(user_id):
    """So the email opens the chat in its own organization."""
    org_id, team_id, chat_id = await _team_org_chat(user_id, "ACTIVE")
    await _task(user_id, S.NEEDS_YOU, session_id=chat_id)

    [due] = await _due(user_id)

    assert (due.organization_id, due.team_id) == (org_id, team_id)


@pytest.mark.parametrize("status", ["REMOVED", "SUSPENDED", "INVITED"])
async def test_a_task_in_an_organization_the_person_left_is_not_due(user_id, status):
    """The person is no longer told about work in an organization they are
    not an active member of; their other tasks still are."""
    *_, left_chat = await _team_org_chat(user_id, status)
    await _task(user_id, S.NEEDS_YOU, session_id=left_chat)
    mine = await _task(user_id, S.NEEDS_YOU, origin_ref="call-2")

    assert [d.task_id for d in await _due(user_id)] == [mine]


async def test_a_task_in_a_deleted_organization_is_not_due(user_id):
    """Deleting an organization leaves its members active (``delete_org``
    only marks it deleted): its tasks are told no more all the same."""
    org_id, _, chat_id = await _team_org_chat(user_id, "ACTIVE")
    await Organization.prisma().update(
        where={"id": org_id}, data={"deletedAt": datetime.now(UTC)}
    )
    await _task(user_id, S.NEEDS_YOU, session_id=chat_id)
    mine = await _task(user_id, S.NEEDS_YOU, origin_ref="call-2")

    assert [d.task_id for d in await _due(user_id)] == [mine]


async def _left_team(user_id: str, org_id: str, how: str) -> str:
    """A chat of *user_id*'s in a team of *org_id* they are no longer live in,
    as dev's chat access reads it: their membership REMOVED, or the team
    deleted (archived)."""
    team_id = (await create_team(org_id, "Legal", user_id)).id
    chat_id = await new_chat(user_id, organization_id=org_id, team_id=team_id)
    if how == "removed from the team":
        await TeamMember.prisma().update_many(
            where={"teamId": team_id, "userId": user_id}, data={"status": "REMOVED"}
        )
    else:
        await Team.prisma().update(
            where={"id": team_id}, data={"archivedAt": datetime.now(UTC)}
        )
    return chat_id


@pytest.mark.parametrize("how", ["removed from the team", "the team deleted"])
async def test_a_task_in_a_team_the_person_is_no_longer_in_is_not_due(user_id, how):
    """Still in the organization but not in the chat's team, they can no
    longer open the chat (`tenancy.has_live_resource_access`): it is told no
    more. Their tasks in the organization's own space and its other teams
    still are."""
    org_id, general, general_chat = await _team_org_chat(user_id, "ACTIVE")
    org_space = await new_chat(user_id, organization_id=org_id)
    left_chat = await _left_team(user_id, org_id, how)
    await _task(user_id, S.NEEDS_YOU, session_id=left_chat)
    in_general = await _task(
        user_id, S.NEEDS_YOU, session_id=general_chat, origin_ref="call-2"
    )
    in_org_space = await _task(
        user_id, S.NEEDS_YOU, session_id=org_space, origin_ref="call-3"
    )

    assert {d.task_id for d in await _due(user_id)} == {in_general, in_org_space}


async def test_a_task_in_an_archived_organization_is_not_due(user_id):
    """Nothing new can start in an archived organization (dev's
    ``entitlement`` refuses it as it does a deleted one): its tasks are told
    no more."""
    org_id, _, chat_id = await _team_org_chat(user_id, "ACTIVE")
    await Organization.prisma().update(
        where={"id": org_id}, data={"archivedAt": datetime.now(UTC)}
    )
    await _task(user_id, S.NEEDS_YOU, session_id=chat_id)
    mine = await _task(user_id, S.NEEDS_YOU, origin_ref="call-2")

    assert [d.task_id for d in await _due(user_id)] == [mine]
