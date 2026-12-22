"""A background subtask's follow-up starts a turn its owner isn't watching, so
the sweep that delivers it asks the organization rollout's start gate
(`backend.api.org_rollout.background_start_refusal`) about the scope of the
chat it runs in, as a schedule's firing does. Refused, it stays waiting, and
a later sweep delivers it once organizations are on for its owner there
again."""

import logging
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from prometheus_client import REGISTRY

from backend.api.org_rollout import RefusalReason
from backend.copilot import background_delivery

USER_ID = "owner-1"


def _waiting_task(task_id: str = "task-1") -> SimpleNamespace:
    """A subtask that finished, whose follow-up hasn't been delivered. Its
    launching turn's scope, as the task recorded it, is not the chat's: the
    chat's is the one asked about."""
    return SimpleNamespace(
        id=task_id,
        user_id=USER_ID,
        parent_session_id="parent-1",
        child_session_id="child-1",
        context=SimpleNamespace(
            child_envelope=None, organization_id="recorded-org", team_id="recorded"
        ),
        wake_suppressed=False,
        outcome="completed",
        followup_state="waiting",
    )


@pytest.fixture
def sweep(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The sweep over ``tasks``, whose chat is in a team org unless a test
    moves it, with the gate answering from its ``return_value`` and each
    delivery recorded. What else it reads answers as for an open account
    whose subtask is done."""
    tasks: list[SimpleNamespace] = []
    listing = MagicMock()
    listing.list_background_tasks = AsyncMock(side_effect=lambda: list(tasks))
    listing.defer_background_followup = AsyncMock()
    chat = SimpleNamespace(organization_id="team-org", team_id="team")
    chats = MagicMock()
    chats.get_chat_session_status = AsyncMock(return_value="idle")
    chats.get_chat_session_metadata = AsyncMock(return_value=chat)
    gate = AsyncMock(return_value=None)
    delivered = AsyncMock()
    monkeypatch.setattr(background_delivery, "background_task_db", lambda: listing)
    monkeypatch.setattr(background_delivery, "chat_db", lambda: chats)
    monkeypatch.setattr(
        background_delivery, "is_user_refused", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(background_delivery, "keep_tree_alive", AsyncMock())
    monkeypatch.setattr(background_delivery, "background_start_refusal", gate)
    monkeypatch.setattr(background_delivery, "_deliver", delivered)
    monkeypatch.setattr(background_delivery, "_refused_followups", {})
    return SimpleNamespace(
        tasks=tasks,
        chat=chat,
        chats=chats,
        gate=gate,
        delivered=delivered,
        put_off=listing.defer_background_followup,
    )


def _refused(reason: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_background_starts_refused_total",
            {"start": "otto_followup", "reason": reason},
        )
        or 0.0
    )


async def test_a_refused_follow_up_waits_and_is_delivered_once_allowed(sweep):
    """Asked about the chat's scope. Refused, it isn't delivered, and is
    counted once, not on each sweep it waits through. Allowed again, the
    next sweep delivers it."""
    task = _waiting_task()
    sweep.tasks.append(task)
    sweep.gate.return_value = "off"
    counted_before = _refused("off")

    await background_delivery.reconcile_background_subtasks()
    await background_delivery.reconcile_background_subtasks()
    delivered_while_off = sweep.delivered.await_count
    sweep.gate.return_value = None
    await background_delivery.reconcile_background_subtasks()

    assert {
        "asked about": sweep.gate.await_args_list[0],
        "delivered while off": delivered_while_off,
        "counted": _refused("off") - counted_before,
        "delivered once on": sweep.delivered.await_args_list,
    } == {
        "asked about": call(USER_ID, "team-org", "team"),
        "delivered while off": 0,
        "counted": 1,
        "delivered once on": [call(task, sweep.chat)],
    }


async def test_a_follow_up_let_through_then_refused_again_is_counted_again(
    sweep, monkeypatch
):
    """One let through is forgotten, so a refusal after it counts as a new
    one; and past the bound, the oldest refused is forgotten first."""
    task, other = _waiting_task("task-1"), _waiting_task("task-2")
    sweep.tasks.append(task)
    counted_before = _refused("flag_unanswered")

    sweep.gate.return_value = "flag_unanswered"
    await background_delivery.reconcile_background_subtasks()
    sweep.gate.return_value = None
    await background_delivery.reconcile_background_subtasks()
    sweep.gate.return_value = "flag_unanswered"
    await background_delivery.reconcile_background_subtasks()
    counted = _refused("flag_unanswered") - counted_before

    monkeypatch.setattr(background_delivery, "_REFUSED_FOLLOWUPS_KEPT", 1)
    sweep.tasks.append(other)
    await background_delivery.reconcile_background_subtasks()

    assert {
        "counted": counted,
        "kept": list(background_delivery._refused_followups),
    } == {"counted": 2, "kept": ["task-2"]}


@pytest.mark.parametrize("chat_found", [True, False], ids=["unscoped chat", "no chat"])
async def test_a_follow_up_with_no_scope_to_ask_about_goes_on_unasked(
    sweep, chat_found: bool
):
    """A chat that names no scope is its owner's own: asked about none, the
    gate would refuse it for every account with organizations off. A chat
    that is gone is left to the delivery, which stops at it."""
    task = _waiting_task()
    sweep.tasks.append(task)
    sweep.gate.return_value = "off"
    sweep.chat.organization_id = sweep.chat.team_id = None
    if not chat_found:
        sweep.chats.get_chat_session_metadata.return_value = None

    await background_delivery.reconcile_background_subtasks()

    sweep.gate.assert_not_awaited()
    sweep.delivered.assert_awaited_once_with(
        task, sweep.chats.get_chat_session_metadata.return_value
    )


async def test_a_follow_up_already_queued_carries_on_unasked(sweep, monkeypatch):
    """The gate stops starts: a follow-up already queued is recovered as
    before, whatever the rollout says."""
    task = _waiting_task()
    task.followup_state = "queued"
    sweep.tasks.append(task)
    sweep.gate.return_value = "off"
    recovered = AsyncMock()
    monkeypatch.setattr(background_delivery, "_recover_followup", recovered)

    await background_delivery.reconcile_background_subtasks()

    sweep.gate.assert_not_awaited()
    recovered.assert_awaited_once_with(task)


@pytest.mark.parametrize(
    "reason, seconds",
    [("off", 3600.0), ("flag_unconfigured", 3600.0), ("flag_unanswered", 60.0)],
)
async def test_a_refused_follow_up_is_left_out_of_the_sweep_until_asked_again(
    sweep, reason: str, seconds: float
):
    """Refused, it is left out of the sweep's batch until it is worth asking
    again: an hour for an answer that holds, a minute for a flag PostHog
    couldn't answer just then. The batch goes to follow-ups that may go."""
    sweep.tasks.append(_waiting_task())
    sweep.gate.return_value = reason

    await background_delivery.reconcile_background_subtasks()

    assert sweep.put_off.await_args_list == [call("task-1", USER_ID, seconds)]


async def test_a_follow_up_whose_gate_read_fails_waits_counted_as_unreadable(
    sweep, caplog: pytest.LogCaptureFixture
):
    """The gate's read fails, as it does while the database manager or the
    flag service is down. The follow-up isn't delivered and waits, as a
    scheduled turn's does: counted as unreadable and logged at warning once,
    not on each sweep, and asked again a minute on."""
    sweep.tasks.append(_waiting_task())
    sweep.gate.side_effect = ConnectionError("The database manager is gone")
    counted_before = _refused("unreadable")

    with caplog.at_level(logging.WARNING, logger=background_delivery.__name__):
        await background_delivery.reconcile_background_subtasks()
        await background_delivery.reconcile_background_subtasks()

    assert {
        "delivered": sweep.delivered.await_count,
        "counted": _refused("unreadable") - counted_before,
        "logged": [
            record.levelname
            for record in caplog.records
            if record.name == background_delivery.__name__
        ],
        "asked again": sweep.put_off.await_args_list,
    } == {
        "delivered": 0,
        "counted": 1,
        "logged": ["WARNING"],
        "asked again": [call("task-1", USER_ID, 60.0)] * 2,
    }


async def test_a_follow_up_whose_deferral_fails_still_waits_quietly(
    sweep, caplog: pytest.LogCaptureFixture
):
    """The write that leaves a refused follow-up out of the sweep fails, as
    in an outage. The follow-up still waits, asked again at the next sweep,
    and the failure doesn't escape the sweep's step for it, which would log
    an error for every waiting follow-up on every sweep."""
    sweep.tasks.append(_waiting_task())
    sweep.gate.return_value = "off"
    sweep.put_off.side_effect = ConnectionError("The database manager is gone")

    with caplog.at_level(logging.WARNING, logger=background_delivery.__name__):
        await background_delivery.reconcile_background_subtasks()
        await background_delivery.reconcile_background_subtasks()

    assert {
        "delivered": sweep.delivered.await_count,
        "asked to put it off": sweep.put_off.await_count,
        "errors": [
            record.getMessage()
            for record in caplog.records
            if record.levelno >= logging.ERROR
        ],
    } == {"delivered": 0, "asked to put it off": 2, "errors": []}


async def test_a_follow_up_refused_for_another_reason_is_counted_again(sweep):
    """Counted once per reason it is refused for: a follow-up refused while
    organizations are off, then while the gate can't be read, counts once
    for each, not once in all and not on every sweep."""
    sweep.tasks.append(_waiting_task())
    off_before, unreadable_before = _refused("off"), _refused("unreadable")

    sweep.gate.return_value = "off"
    await background_delivery.reconcile_background_subtasks()
    await background_delivery.reconcile_background_subtasks()
    sweep.gate.side_effect = ConnectionError("The database manager is gone")
    await background_delivery.reconcile_background_subtasks()
    await background_delivery.reconcile_background_subtasks()

    assert {
        "off": _refused("off") - off_before,
        "unreadable": _refused("unreadable") - unreadable_before,
    } == {"off": 1, "unreadable": 1}


def test_every_reason_a_follow_up_is_refused_for_has_a_wait():
    assert set(background_delivery._ASK_AGAIN_AFTER) == set(get_args(RefusalReason))


async def test_a_refusal_with_no_wait_of_its_own_fails_loudly(
    sweep, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """A reason the waits don't name is a mistake in this file: the sweep's
    step for the follow-up fails and logs it, where a failed deferral is
    quiet."""
    sweep.tasks.append(_waiting_task())
    sweep.gate.return_value = "off"
    monkeypatch.setattr(background_delivery, "_ASK_AGAIN_AFTER", {})

    with caplog.at_level(logging.WARNING, logger=background_delivery.__name__):
        await background_delivery.reconcile_background_subtasks()

    assert {
        "asked to put it off": sweep.put_off.await_count,
        "errors": [
            record.getMessage()
            for record in caplog.records
            if record.levelno >= logging.ERROR
        ],
    } == {
        "asked to put it off": 0,
        "errors": ["Background subtask recovery failed for task-1"],
    }
