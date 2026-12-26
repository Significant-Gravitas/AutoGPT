"""The two scheduled passes, and the per-user work they fan out.

`flush_matured_alerts` runs every minute and empties the debounce window;
`send_due_briefings` runs hourly and catches each user's local ~07:30.

**A pass decides who is due and publishes; it never assembles.** Each due user
becomes one message on the work queue, and a consumer does the reading and
rendering. That keeps a tick O(1) in the number of users, so a pass physically
cannot run past its own interval no matter how many users are due — which is
what the previous shape got wrong, silently falling further behind as the user
base grew. It also buys per-user retry, failure isolation and a dead-letter
queue from the same machinery the emails already use.

The work is claimed before it is acted on, because queue delivery is
at-least-once and the service can run more than one replica.
"""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from zoneinfo import available_timezones

from postmarker.exceptions import ClientError

from backend.data.notifications import (
    NotificationEventModel,
    NotificationScope,
    PassWorkEvent,
    PassWorkKind,
)
from backend.data.user import BriefingCandidate
from backend.notifications import alerts, briefing, lifecycle
from backend.notifications.briefing_period import (
    BRIEFING_HOUR,
    is_briefing_due,
    period_window,
    resolve_zone,
)
from backend.notifications.dedupe import (
    PASS_CLAIM_TTL_SECONDS,
    claim_alert_send,
    claim_once,
    release_alert_send,
    release_claim,
)
from backend.notifications.email import is_permanent_refusal
from backend.notifications.queue import RunAgain, queue_pass_work
from backend.notifications.tenancy import (
    authorized_notification_scopes,
    normalize_scopes,
    scope_keys,
)
from backend.util.clients import get_database_manager_async_client
from backend.util.logging import TruncatedLogger

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[NotificationRunner]")


def _db():
    """This service owns no Prisma connection; the DatabaseManager does."""
    return get_database_manager_async_client()


# Page size for the candidate walk. Bounds how many users are held in memory
# at once; it does not bound how many are considered.
CANDIDATE_PAGE_SIZE = 5000
DeliverNotification = Callable[[NotificationEventModel], Awaitable[bool]]


async def flush_matured_alerts() -> None:
    """Publish one flush job per user whose conditions have matured."""
    now = datetime.now(tz=timezone.utc)
    published = 0

    async for user_id in _matured_alert_user_ids():
        published += 1
        await queue_pass_work(
            PassWorkKind.ALERT_FLUSH.value,
            user_id,
            PassWorkEvent(
                kind=PassWorkKind.ALERT_FLUSH, user_id=user_id, scheduled_for=now
            ).model_dump_json(),
        )

    if published:
        logger.info(f"Fanned out {published} alert flushes")


async def send_due_briefings() -> None:
    """Publish one briefing job per user whose local briefing hour this is.

    The cadence check stays here because it is cheap and needs no extra read:
    the candidate row already carries the frequency and the last send. Only
    users that pass it become messages.
    """
    now = datetime.now(tz=timezone.utc)
    zones = _briefing_hour_timezones(now)
    considered = published = 0

    async for user in _briefing_candidates(zones):
        considered += 1
        if not is_briefing_due(
            user.briefing_frequency, user.timezone, now, user.last_briefing_at
        ):
            continue
        published += 1
        await queue_pass_work(
            PassWorkKind.BRIEFING.value,
            user.id,
            PassWorkEvent(
                kind=PassWorkKind.BRIEFING, user_id=user.id, scheduled_for=now
            ).model_dump_json(),
        )

    logger.info(f"Considered {considered} users, fanned out {published} briefings")


# ── the work itself, run by the queue consumer ──────────────────────────


async def run_pass_work(
    event: PassWorkEvent, deliver_notification: DeliverNotification
) -> None:
    """Do one user's share of a scheduled pass.

    Claimed first: delivery is at-least-once and there may be several
    replicas, so without this a redelivery is a second email. The claim key
    carries the period, so the next period is never suppressed by this one.
    """
    key = _claim_key(event)
    if not await claim_once(key, ttl_seconds=PASS_CLAIM_TTL_SECONDS):
        logger.debug(f"{event.kind.value} for {event.user_id} already claimed")
        return

    try:
        if event.kind is PassWorkKind.ALERT_FLUSH:
            await _flush_user_alerts(event.user_id, key, deliver_notification)
        elif event.kind is PassWorkKind.WELCOME:
            await lifecycle.send_welcome_for_session(event.context["session_id"])
        else:
            await _build_and_send_briefing(
                event.user_id, event.scheduled_for, key, deliver_notification
            )
    except Exception:
        # The consumer retries this message. Holding the claim would make the
        # retry find its own claim, return early, and drop the work for the
        # whole period — the claim outlives the retries by design.
        await release_claim(key)
        raise


def _claim_key(event: PassWorkEvent) -> str:
    """Identify the work's slot, not the moment it was published.

    Every publisher of one slot has to arrive at the same key or the claim
    stops being a claim: two schedulers reading the clock a microsecond apart
    would each get their own key and both send. WELCOME has no slot — Stripe
    redelivers at a fresh timestamp, so it keys on the checkout session, which
    is also the only identifier it carries (`user_id` is empty).
    """
    if event.kind is PassWorkKind.WELCOME:
        return f"{event.kind.value}:{event.context['session_id']}"
    slot = event.scheduled_for.replace(second=0, microsecond=0)
    if event.kind is PassWorkKind.BRIEFING:
        # Briefings are scheduled by the hour; alert flushes run every minute.
        slot = slot.replace(minute=0)
    return f"{event.kind.value}:{event.user_id}:{slot.isoformat()}"


async def _flush_user_alerts(
    user_id: str, delivery_id: str, deliver_notification: DeliverNotification
) -> None:
    # Raises for an unknown user rather than returning None, and that is left
    # to propagate — a transient database failure is what the retry is for.
    preference = await _db().get_user_notification_preference(user_id)
    candidates = await _db().get_pending_alert_condition_scopes(user_id)
    authorized = await authorized_notification_scopes(user_id, candidates)
    await _resolve_denied(user_id, candidates, authorized)
    built = await alerts.build_alert_email(
        user_id, preference.alerts_enabled, authorized
    )
    if built is None:
        return
    # Sent holding nothing: a membership change, or a change to a condition,
    # never waits for an email. A condition changed before the send drops it;
    # one changed during it is left as the change made it, since finalizing
    # marks only conditions still pending, under their locks.
    if await _db().get_stale_alert_condition_ids(
        user_id, built.condition_ids, built.authorization_scopes, False
    ):
        logger.info("Dropping alert whose source condition changed")
        return
    if not await _still_authorized(user_id, built.authorization_scopes):
        logger.info("Dropping alert for a scope the user may no longer be told about")
        return
    # The daily cap, claimed as the email goes: the conditions it stamps can't
    # count it, since one whose conditions were all raised again while it was
    # sent stamps none (`build_alert_email` still counts the stamps too).
    on_day = alerts.alert_cap_day()
    if not await claim_alert_send(
        user_id, alerts.MAX_ALERT_EMAILS_PER_DAY, on_day, delivery_id
    ):
        logger.info(
            f"User {user_id} hit the {alerts.MAX_ALERT_EMAILS_PER_DAY}-alert daily "
            f"cap; folding {len(built.condition_ids)} conditions into the next "
            "briefing"
        )
        await _db().mark_alert_conditions_deferred(built.condition_ids)
        return
    delivered = False
    refused: ClientError | None = None
    try:
        delivered = await deliver_notification(
            alerts.alert_event(
                user_id, built.data, built.authorization_scopes, delivery_id
            )
        )
    except ClientError as e:
        if not is_permanent_refusal(e):
            raise
        refused = e
    finally:
        # A send that raised, or that delivered nothing, gives its claim back.
        if not delivered:
            await release_alert_send(user_id, on_day, delivery_id)
    if not delivered and refused is None:
        return
    # A refused alert is settled too: left pending, the next minute's pass
    # would send it again, and be refused again, without end.
    await _db().finalize_alert_delivery(
        user_id,
        built.condition_ids,
        built.authorization_scopes,
        datetime.now(tz=timezone.utc),
        revisions=built.revisions,
    )
    if refused is not None:
        # The consumer dead-letters it, as it does any refused notification.
        raise refused


class BriefingScopeLost(RunAgain):
    """A briefing dropped just before its send: the user lost a scope it
    speaks for while it was built. Raised, not returned, so `run_pass_work`
    gives its claim back and the consumer runs the pass again, which builds
    it for the scopes left, logged at info (`RunAgain`). No other pass would
    come for it this period: `send_due_briefings` publishes once an hour, and
    only in the user's briefing hour (`is_briefing_due`)."""


async def _build_and_send_briefing(
    user_id: str,
    now: datetime,
    delivery_id: str,
    deliver_notification: DeliverNotification,
) -> None:
    # No preference read here: `send_due_briefings` already gated on frequency
    # via `is_briefing_due`, and a user who has since vanished falls out on the
    # candidate lookup below rather than raising.
    user = await _db().get_briefing_candidate(user_id)
    if user is None:
        return
    window = period_window(user.briefing_frequency, user.timezone, now)
    resource_scopes = await _db().get_briefing_resource_scopes(
        user_id, window.start, window.end
    )
    alert_scopes = await _db().get_briefing_alert_condition_scopes(user_id)
    candidates = normalize_scopes([*resource_scopes, *alert_scopes])
    authorized = await authorized_notification_scopes(user_id, candidates)
    await _resolve_denied(user_id, alert_scopes, authorized)
    built = await briefing.build_briefing(
        user_id,
        user.briefing_frequency,
        user.timezone,
        now,
        authorized,
    )
    if built is None:
        logger.debug(f"Nothing to brief for user {user_id}")
        return
    # Sent holding nothing, as an alert is (`_flush_user_alerts`).
    if built.attention_condition_ids and await _db().get_stale_alert_condition_ids(
        user_id, built.attention_condition_ids, built.authorization_scopes, True
    ):
        logger.info("Dropping briefing whose attention condition changed")
        return
    if not await _still_authorized(user_id, built.authorization_scopes):
        raise BriefingScopeLost(
            "Dropped a briefing for a scope the user may no longer be told "
            "about; its pass runs again for the scopes left"
        )
    delivered = await deliver_notification(
        briefing.briefing_event(
            user_id, built.data, built.authorization_scopes, delivery_id
        )
    )
    if delivered:
        await _db().finalize_briefing_delivery(
            user_id,
            built.attention_condition_ids,
            built.authorization_scopes,
            datetime.now(tz=timezone.utc),
            now,
            revisions=built.revisions,
        )


async def _still_authorized(user_id: str, scopes: list[NotificationScope]) -> bool:
    """Whether the user may still be told about every scope an email speaks
    for: the plain read again (`authorized_notification_scopes`), just before
    the send, holding nothing. A removal that commits while the email is built
    drops it, and the next pass resolves that scope's conditions and sends for
    the rest: the next alert flush, or the briefing's own pass run again
    (`BriefingScopeLost`). One that commits while it is sent doesn't stop
    it."""
    still = await authorized_notification_scopes(user_id, scopes)
    return scope_keys(still) >= scope_keys(scopes)


async def _resolve_denied(
    user_id: str,
    candidates: list[NotificationScope],
    authorized: list[NotificationScope],
) -> None:
    """Resolve the live conditions in the scopes of *candidates* the user may
    no longer be told about: a close-out, which lands whatever their access."""
    denied_keys = scope_keys(candidates) - scope_keys(authorized)
    if denied_keys:
        await _db().resolve_alert_conditions_for_scopes(
            user_id,
            [
                NotificationScope(organization_id=org_id, team_id=team_id)
                for org_id, team_id in denied_keys
            ],
        )


async def _matured_alert_user_ids() -> AsyncIterator[str]:
    """Every user with a matured PENDING condition, paged.

    The underlying table holds one row per live condition for the whole
    platform and this runs every minute, so the read is bounded and walked
    rather than taken in one go.
    """
    cursor: str | None = None
    while True:
        page = await alerts.matured_alert_user_ids(after_user_id=cursor)
        for user_id in page.user_ids:
            yield user_id
        # Deduplication makes `user_ids` shorter than the rows read, so only
        # the page itself can say whether the walk is done.
        if page.exhausted or not page.user_ids:
            return
        cursor = page.user_ids[-1]


async def _briefing_candidates(zones: list[str]) -> AsyncIterator[BriefingCandidate]:
    """Users for whom it is currently the briefing hour, locally.

    Filtering on timezone in SQL keeps each hourly pass to roughly a
    twenty-fourth of the user base; `is_briefing_due` then applies the weekly
    and monthly cadence rules.

    Walks the whole set one page at a time, keyed on the last id seen, so the
    pass is bounded in memory without being bounded in coverage.
    """
    cursor: str | None = None
    while True:
        page = await _db().get_briefing_candidates(zones, cursor, CANDIDATE_PAGE_SIZE)
        if not page:
            return
        for user in page:
            yield user
        if len(page) < CANDIDATE_PAGE_SIZE:
            return
        cursor = page[-1].id


def _briefing_hour_timezones(now: datetime) -> list[str]:
    """Every timezone whose local clock currently reads the briefing hour.

    Users who never set one are treated as UTC, matching `resolve_zone`, so
    they are included when it is the briefing hour in UTC.
    """
    zones = [
        name
        for name in available_timezones()
        if now.astimezone(resolve_zone(name)).hour == BRIEFING_HOUR
    ]
    if now.astimezone(timezone.utc).hour == BRIEFING_HOUR:
        zones.append("not-set")
    return zones
