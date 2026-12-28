"""The Alert engine.

Alerts fire only when the platform is blocked on the human, and the rules that
keep them worth reading live here:

* **Debounce and coalesce.** New conditions are held for ten minutes, then
  everything pending goes out as one email.
* **Never twice in 24 hours.** The same cause does not re-alert within a day;
  if it persists it escalates into the next Briefing's attention block.
* **Two per day, hard cap.** Overflow folds into the Briefing. An alert channel
  that can flood is an alert channel people mute.
* **Cancel solved problems.** A condition that clears during the debounce
  window cancels the send. A schedule's skipped-runs alert is checked against
  its schedule instead, right before it is sent or briefed (``still_current``).
"""

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone

from prisma.enums import AlertCause, NotificationType
from pydantic import BaseModel

from backend.data.alerts import AlertConditionDTO, MaturedAlertPage, revisions_of
from backend.data.notifications import (
    AlertData,
    AlertPrimary,
    NotificationEventModel,
    NotificationScope,
)
from backend.notifications.alert_causes import (
    SEVERITY,
    BaseCause,
    ScheduleSkippedAlertRef,
    parse_cause,
    parse_schedule_skipped_key,
)
from backend.notifications.task_review_alerts import without_task_held_reviews
from backend.util.clients import get_database_manager_async_client, get_scheduler_client
from backend.util.logging import TruncatedLogger
from backend.util.settings import Settings

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[Alerts]")
settings = Settings()

ALERT_DEBOUNCE = timedelta(minutes=10)
MAX_ALERT_EMAILS_PER_DAY = 2
# How many users one flush tick pulls per page.
MATURED_PAGE_SIZE = 1000

# How long the engine waits on the scheduler to say which of a send's
# skipped-runs alerts are current, all of them asked in one call. Past it they
# wait for the next pass, rather than the pass waiting out the RPC client's
# own five minutes.
CURRENT_CHECK_TIMEOUT_SECONDS = 10


def _db():
    """The notification service owns no Prisma connection; every read and
    write goes through the DatabaseManager."""
    return get_database_manager_async_client()


async def raise_alert(
    user_id: str,
    cause_key: str,
    cause: BaseCause,
    organization_id: str | None = None,
    team_id: str | None = None,
    source_graph_execution_id: str | None = None,
) -> None:
    """Record that the platform is blocked on this user for `cause_key`.

    Emitters call this instead of sending anything: whether it becomes an
    email, a line in a coalesced email, or an attention card in the next
    Briefing is the engine's decision, not the caller's.
    """
    await _db().raise_alert_condition(
        user_id=user_id,
        cause=cause.cause,
        cause_key=cause_key,
        data=cause.model_dump(mode="json"),
        organization_id=organization_id,
        team_id=team_id,
        source_graph_execution_id=source_graph_execution_id,
    )


async def resolve_alert(user_id: str, cause_key: str) -> None:
    """The problem went away. During the debounce window this cancels the send
    outright — the user reconnected Gmail from their phone and never needs to
    hear that it was disconnected."""
    if await _db().resolve_alert_condition(user_id, cause_key):
        logger.info(f"Alert condition {cause_key} resolved for user {user_id}")


async def matured_alert_user_ids(
    after_user_id: str | None = None,
) -> MaturedAlertPage:
    """One page of users whose pending conditions have sat out the debounce
    window. Paged because this runs every minute over a platform-wide table."""
    return await _db().get_users_with_matured_alerts(
        datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE,
        after_user_id,
        MATURED_PAGE_SIZE,
    )


class BuiltAlert(BaseModel):
    """The email plus the conditions it covers, so the caller can mark them
    sent only after the provider accepts the message."""

    data: AlertData
    condition_ids: list[str]
    authorization_scopes: list[NotificationScope]
    # Each condition's updatedAt when the email was built (`revisions_of`);
    # None means finalize skips the revision compare.
    revisions: dict[str, datetime] | None = None


async def build_alert_email(
    user_id: str,
    alerts_enabled: bool,
    authorization_scopes: list[NotificationScope] | None = None,
) -> BuiltAlert | None:
    """Assemble one coalesced Alert for a user, or defer everything into the
    Briefing when the cap is hit or alerts are switched off.

    Returns None when nothing should be emailed; in that case the conditions
    have already been marked deferred, so the Briefing will carry them, or
    resolved, when no longer current.
    """
    pending = await _db().get_pending_alert_conditions(user_id, authorization_scopes)
    if not pending:
        return None
    # An approval a task holds, or may soon hold, is the task email's to tell.
    pending = await without_task_held_reviews(
        user_id,
        pending,
        lambda: _db().get_pending_alert_conditions(user_id, authorization_scopes),
        matured_before=datetime.now(tz=timezone.utc) - ALERT_DEBOUNCE,
    )
    if not pending:
        return None

    if not alerts_enabled:
        await _db().mark_alert_conditions_deferred([row.id for row in pending])
        return None

    sent_today = await _db().count_alerts_sent_since(user_id, _start_of_day())
    if sent_today >= MAX_ALERT_EMAILS_PER_DAY:
        logger.info(
            f"User {user_id} hit the {MAX_ALERT_EMAILS_PER_DAY}-alert daily cap; "
            f"folding {len(pending)} conditions into the next briefing"
        )
        await _db().mark_alert_conditions_deferred([row.id for row in pending])
        return None

    # Checked last, right before the email is built, so a schedule edited,
    # started or deleted during the lookups above isn't in it. What those
    # lookups defer is checked when the Briefing carries it.
    pending = await still_current(pending)
    if not pending:
        return None
    condition_ids = [row.id for row in pending]

    causes = sorted(
        (parse_cause(row.cause, row.data) for row in pending),
        key=lambda c: SEVERITY[c.cause],
    )
    primary, rest = causes[0], causes[1:]
    base_url = settings.config.frontend_base_url or settings.config.platform_base_url

    data = AlertData(
        timestamp_label=_timestamp_label(),
        primary=AlertPrimary(
            headline=primary.headline,
            subject=primary.subject_line,
            preheader=primary.preheader,
            body=primary.body,
            cta_label=primary.cta_label,
            cta_url=f"{base_url}{primary.cta_path}",
            microcopy=primary.microcopy,
            facts=primary.facts,
        ),
        also=[c.also_item(base_url) for c in rest],
        also_label="Also waiting" if rest else None,
    )
    scopes = {(condition.organization_id, condition.team_id) for condition in pending}
    return BuiltAlert(
        data=data,
        condition_ids=condition_ids,
        revisions=revisions_of(pending),
        authorization_scopes=[
            NotificationScope(organization_id=organization_id, team_id=team_id)
            for organization_id, team_id in sorted(
                scopes, key=lambda scope: tuple(part or "" for part in scope)
            )
        ],
    )


async def still_current(
    conditions: list[AlertConditionDTO],
) -> list[AlertConditionDTO]:
    """The conditions still worth telling their owner, in order; the rest are
    resolved.

    A schedule's skipped-runs alert is current only while the schedule's
    notice names its generation and no run of the schedule has started since
    the alert was raised. One a newer problem replaced, one whose schedule was
    edited or deleted, and one a run has outlived would tell the owner
    something no longer true, and nothing else withdraws them. The scheduler
    answers for all of them in one call; with no answer within
    ``CURRENT_CHECK_TIMEOUT_SECONDS`` they wait for the next pass, neither
    sent nor resolved. Other causes are kept without asking."""
    asked = {
        condition.id: ref
        for condition in conditions
        if (ref := _skipped_alert_ref(condition)) is not None
    }
    current = await _current_skipped_alerts(conditions, asked) if asked else {}
    kept: list[AlertConditionDTO] = []
    for condition in conditions:
        if condition.id not in asked:
            kept.append(condition)
        elif current is None:
            continue  # Waits for the next pass.
        elif current[condition.id]:
            kept.append(condition)
        else:
            await _resolve_stale(condition)
    return kept


def _skipped_alert_ref(condition: AlertConditionDTO) -> ScheduleSkippedAlertRef | None:
    if condition.cause != AlertCause.SCHEDULE_SKIPPED:
        return None
    named = parse_schedule_skipped_key(condition.cause_key)
    if named is None:
        return None
    schedule_id, generation = named
    return ScheduleSkippedAlertRef(
        schedule_id=schedule_id,
        generation=generation,
        raised_at=condition.created_at,
    )


async def _current_skipped_alerts(
    conditions: list[AlertConditionDTO], asked: dict[str, ScheduleSkippedAlertRef]
) -> dict[str, bool] | None:
    """Which of the conditions *asked* about are current, by id, from one
    call per owner within one deadline; None if the scheduler doesn't say."""
    owners: dict[str, list[str]] = {}
    for condition in conditions:
        if condition.id in asked:
            owners.setdefault(condition.user_id, []).append(condition.id)
    current: dict[str, bool] = {}
    try:
        async with asyncio.timeout(CURRENT_CHECK_TIMEOUT_SECONDS):
            for user_id, ids in owners.items():
                answers = await get_scheduler_client().skipped_runs_alerts_current(
                    user_id=user_id, alerts=[asked[id_] for id_ in ids]
                )
                current.update(zip(ids, answers, strict=True))
    except Exception:
        logger.warning(
            f"Could not ask whether {len(asked)} skipped-runs alerts are "
            "current; they wait for the next pass",
            exc_info=True,
        )
        return None
    return current


async def _resolve_stale(condition: AlertConditionDTO) -> None:
    """Left out of this send either way; a resolve that fails leaves the row
    for a later pass to find stale and resolve."""
    try:
        await _db().resolve_alert_condition(condition.user_id, condition.cause_key)
    except Exception:
        logger.warning(
            f"Could not resolve the out-of-date alert {condition.cause_key}; "
            "a later pass resolves it",
            exc_info=True,
        )


def alert_event(
    user_id: str,
    data: AlertData,
    authorization_scopes: list[NotificationScope],
    event_id: str,
) -> NotificationEventModel[AlertData]:
    return NotificationEventModel[AlertData](
        id=event_id,
        user_id=user_id,
        type=NotificationType.ALERT,
        data=data,
        authorization_scopes=authorization_scopes,
    )


def _start_of_day() -> datetime:
    now = datetime.now(tz=timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def alert_cap_day() -> date:
    """The day an alert email counts toward `MAX_ALERT_EMAILS_PER_DAY` on, as
    its claim at delivery keys it (`backend.notifications.dedupe`): the UTC
    day `count_alerts_sent_since` counts the stamps from."""
    return _start_of_day().date()


def _timestamp_label() -> str:
    """Absolute, never a duration: the email is read hours later, and a stale
    relative time is a wrong time."""
    now = datetime.now(tz=timezone.utc)
    return f"{now.day} {now.strftime('%b %Y')}, {now.strftime('%H:%M')} UTC"
