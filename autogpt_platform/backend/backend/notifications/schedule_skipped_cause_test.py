"""What the owner of a schedule whose runs are skipped reads (#17245).

Each problem names its own fix. A removed key isn't an expired sign-in, so
nothing here says to reconnect: Edit Schedule picks the schedule's keys
(#17543), except on a schedule that runs for an expert, whose fix is a new
schedule, as it is for inputs.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import AlertCause, AlertConditionStatus

from backend.data.alerts import AlertConditionDTO
from backend.notifications.alert_causes import (
    _BY_CAUSE,
    SEVERITY,
    ScheduleSkippedCause,
    parse_cause,
)
from backend.notifications.alerts import ALERT_DEBOUNCE, build_alert_email
from backend.notifications.conftest import make_db_client

CTA = "/library/agents/lib-1?activeTab=scheduled&activeItem=sched-1"


def _cause(problem: str, **slots) -> ScheduleSkippedCause:
    return ScheduleSkippedCause.model_validate(
        {
            "cta_path": CTA,
            "agent": "Daily digest",
            "problem": problem,
            "schedule": "Morning run",
            **slots,
        }
    )


@pytest.mark.parametrize(
    "problem, slots, subject, preheader, cta",
    [
        (
            "key_removed",
            {"provider": "Unreal Speech", "key_title": "Work"},
            "Daily digest is skipping its scheduled runs: the key it used was "
            "removed",
            "The Unreal Speech key “Work” that its schedule “Morning run” ran on "
            "was removed.",
            "See the schedule",
        ),
        (
            "key_unusable",
            {},
            "Daily digest is skipping its scheduled runs: it can’t use one of its "
            "keys",
            "One of the keys its schedule “Morning run” runs on can’t be used.",
            "See the schedule",
        ),
        (
            "inputs_invalid",
            {},
            "Daily digest is skipping its scheduled runs: its inputs no longer "
            "pass the workflow’s checks",
            "The inputs its schedule “Morning run” runs with no longer pass the "
            "workflow’s checks.",
            "See the schedule",
        ),
        (
            "step_disabled",
            {"step": "Text to Speech"},
            "Daily digest is skipping its scheduled runs: one of its steps is "
            "switched off",
            "Its step “Text to Speech” is switched off, so its schedule “Morning "
            "run” can’t start a run.",
            "See the step",
        ),
    ],
)
def test_each_problem_names_its_own_fix(problem, slots, subject, preheader, cta):
    cause = _cause(problem, **slots)

    assert cause.subject_line == subject
    assert cause.preheader == preheader
    assert cause.body.startswith(f"{preheader} The schedule is kept")
    assert cause.cta_label == cta
    assert "reconnect" not in cause.body.lower()


@pytest.mark.parametrize(
    "names, asked",
    [
        ({"from_team": "Platform"}, "a team admin of Platform"),
        ({"from_person": "Lee"}, "Lee"),
        ({}, "whoever shares it"),
    ],
)
@pytest.mark.parametrize(
    "problem, subject, sentence",
    [
        (
            "not_shared",
            "it is no longer shared with Sales",
            "It is no longer shared with Sales",
        ),
        ("only_to_view", "Sales can only view it now", "Sales can only view it now"),
    ],
)
def test_an_ended_share_names_the_team_and_whom_to_ask(
    problem, subject, sentence, names, asked
):
    cause = _cause(problem, ended_share={"problem": problem, "team": "Sales", **names})

    assert cause.subject_line == (
        f"Daily digest is skipping its scheduled runs: {subject}"
    )
    assert cause.body == (
        f"{sentence}, so its schedule “Morning run” can’t start a run. The schedule "
        f"is kept and skips each run until Sales can run it again: ask {asked}, or "
        "delete the schedule."
    )
    assert cause.cta_label == "See the schedule"


def test_a_removed_key_reads_well_without_its_name_or_its_schedules():
    cause = _cause("key_removed", schedule=None)

    assert cause.preheader == "A key that its schedule ran on was removed."
    assert cause.body.endswith(
        "skips each run until it has another key: edit the schedule and choose " "one."
    )


@pytest.mark.parametrize(
    "problem, for_expert, fix",
    [
        ("key_removed", False, "edit the schedule and choose one."),
        ("key_unusable", False, "edit the schedule and choose one."),
        (
            "key_removed",
            True,
            "schedule the workflow again with one, then delete this schedule.",
        ),
        (
            "key_unusable",
            True,
            "schedule the workflow again with one, then delete this schedule.",
        ),
        (
            "inputs_invalid",
            True,
            "schedule the workflow again with inputs that do, then delete this "
            "schedule.",
        ),
    ],
)
def test_a_key_is_chosen_in_edit_schedule_unless_the_schedule_runs_for_an_expert(
    problem, for_expert, fix
):
    """Edit Schedule picks a schedule's keys, which keeps its id and history,
    but offers no keys on a schedule that runs for an expert. Inputs can't be
    changed there at all."""
    assert _cause(problem, for_expert=for_expert).body.endswith(fix)


def test_a_switched_off_step_waits_for_every_step_and_asks_for_a_new_schedule():
    """It runs again once every switched-off step is back on, not just the
    one the check names first, so the copy speaks of the steps. Replacing
    them makes a new version, which Edit Schedule can't move a schedule to,
    so the fix is a new schedule and deleting this one."""
    cause = _cause("step_disabled", step="Text to Speech")

    assert cause.body.endswith(
        "The schedule is kept and runs again once its switched-off steps are "
        "back on. To run it sooner, replace them and make a new schedule, then "
        "delete this one."
    )


def _row(cause: ScheduleSkippedCause, generation: str) -> AlertConditionDTO:
    return AlertConditionDTO(
        id=f"c-{generation}",
        user_id="user-1",
        cause=AlertCause.SCHEDULE_SKIPPED,
        cause_key=f"schedule_skipped:sched-1:{generation}",
        data=cause.model_dump(mode="json"),
        status=AlertConditionStatus.PENDING,
        created_at=datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE - timedelta(1),
        sent_at=None,
        briefed_at=None,
    )


async def _email(rows: list[AlertConditionDTO], current: set[str]):
    """The alert email for *rows*, the schedule's notice naming *current*."""
    client = make_db_client(get_pending_alert_conditions=AsyncMock(return_value=rows))
    scheduler = SimpleNamespace(
        skipped_runs_alerts_current=AsyncMock(
            side_effect=lambda user_id, alerts: [
                a.generation in current for a in alerts
            ]
        )
    )
    with patch("backend.notifications.alerts._db", return_value=client), patch(
        "backend.notifications.alerts.get_scheduler_client", return_value=scheduler
    ):
        return await build_alert_email("user-1", alerts_enabled=True), client


@pytest.mark.asyncio
async def test_the_alert_engine_sends_it_like_any_other_cause():
    cause = _cause("key_removed", provider="Unreal Speech")
    row = _row(cause, "g1")

    built, _ = await _email([row], current={"g1"})

    assert built is not None
    assert built.data.primary.subject == cause.subject_line
    assert built.data.primary.cta_url.endswith(CTA)
    assert parse_cause(row.cause, row.data) == cause


@pytest.mark.asyncio
async def test_an_alert_its_schedule_no_longer_names_is_resolved_and_never_sent():
    """A newer problem replaced it, or it was raised as its schedule changed
    or went: the email carries only the alert still current."""
    replaced = _row(_cause("key_removed", provider="Unreal Speech"), "g1")
    current = _row(_cause("inputs_invalid"), "g2")

    built, client = await _email([replaced, current], current={"g2"})

    assert built is not None and built.condition_ids == [current.id]
    assert built.data.also == []
    client.resolve_alert_condition.assert_awaited_once_with(
        "user-1", replaced.cause_key
    )


def test_every_cause_has_a_model_and_a_severity():
    """The engine sorts by severity and rebuilds rows by cause: a cause
    missing from either fails the send it is in."""
    assert set(_BY_CAUSE) == set(SEVERITY) == set(AlertCause)


def test_a_skipped_schedule_ranks_just_below_an_expired_sign_in():
    """The rank picks which condition leads a coalesced alert: a schedule
    that skips every run comes straight after a sign-in that stops them all,
    ahead of failures of runs that did start."""
    ranked = sorted(SEVERITY, key=SEVERITY.__getitem__)

    assert (
        ranked.index(AlertCause.SCHEDULE_SKIPPED)
        == ranked.index(AlertCause.AUTH_EXPIRED) + 1
    )


def test_it_reads_as_a_line_of_another_alert_and_as_a_briefing_card():
    """When it is not the alert's lead it is an "also waiting" line, and when
    it was deferred it is a card in the next Briefing."""
    cause = _cause("key_removed", provider="Unreal Speech", key_title="Work")

    line = cause.also_item("https://platform.test")
    card = cause.attention_item("https://platform.test")

    assert (line.agent, line.link_label, line.url) == (
        "Daily digest",
        "See the schedule",
        f"https://platform.test{CTA}",
    )
    assert (card.agent, card.title, card.tag, card.cta_url) == (
        "Daily digest",
        "Daily digest is skipping its scheduled runs",
        "runs skipped",
        f"https://platform.test{CTA}",
    )
