"""The visitor's Cookiebot marketing answer, kept on the account.

The browser reports its answer to Cookiebot's marketing category when it signs
up or in (``POST /auth/user``) and whenever the answer changes while signed in
(``POST /auth/user/cookie-consent``). The account keeps one answer, and the
PostHog person carries it as ``marketing_consent``, sent when it changes and
again at every sign-in (``docs/engineering/tracking-plan.md``), which the Meta
Ads destination filters on.

One account can be used from several browsers with different answers. A report
replaces the stored answer only under a rule biased to false, so a stale
accept can never undo a newer decline:

- a ``true`` replaces a stored ``false`` only if it is an answer the visitor
  gave (it has Cookiebot's time) after that ``false``;
- a ``false`` always replaces a stored ``true``: a browser clock running
  behind can date a newer decline before an older accept, and a withdrawal
  must never be lost;
- a time in the future, from a browser clock ahead of ours, counts as none:
  it can't be ordered against another browser's answer, and taking it as now
  would make the same old accept newer each time it is reported;
- a ``false`` without a time counts as given now.

Cookiebot's answer for a visitor outside every region that needs consent
(``-1``) has no time either, so it never undoes a decline.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.data.db_endpoints import db_endpoint
from backend.util import posthog_client
from backend.util.product_analytics import set_marketing_consent

logger = logging.getLogger(__name__)

# Open call (Nick): conflicting answers from several browsers are settled in
# favour of false, as above. False makes the latest report win, whatever it
# says.
BIASED_TO_FALSE = True

# Two reports for one account at the same moment: the loser of the
# conditional write reads the winner's answer and settles again.
_WRITE_ATTEMPTS = 3


class CookieConsentConflictError(Exception):
    """Another report changed the account's answer before each of this
    report's writes: nothing was recorded, so the browser should send it
    again."""


class CookieConsentReport(BaseModel):
    """The browser's Cookiebot answer for marketing cookies."""

    marketing: bool = Field(description="Whether the answer allows marketing cookies")
    answered_at: Optional[datetime] = Field(
        default=None,
        description="When the visitor gave the answer (Cookiebot's `utc`); "
        "none when Cookiebot answered for them",
    )


class Answer(BaseModel):
    value: bool
    # When the visitor gave it. None for an answer Cookiebot gave for them.
    answered_at: datetime | None


class RecordedConsent(BaseModel):
    """The account's answer once a report is settled."""

    value: bool | None
    # Whether the report changed the answer's value, not only its time.
    changed: bool


async def apply_cookie_consent_report(
    user_id: str, report: CookieConsentReport
) -> None:
    """Record a signed-in browser's answer and, when that changes the account's
    answer, put the new one on the PostHog person."""
    recorded = await record_cookie_consent(user_id, report)
    if recorded.changed and recorded.value is not None:
        _send_marketing_consent(user_id, recorded.value)


async def send_cookie_consent_at_sign_in(
    user_id: str, report: CookieConsentReport | None
) -> None:
    """Record a signing-in browser's answer, if it has one, then send the
    account's stored answer whether or not that changed it, and even when
    recording failed: one `$set` a sign-in puts right one PostHog dropped
    earlier."""
    stored = None
    if report is not None:
        try:
            stored = (await record_cookie_consent(user_id, report)).value
        except Exception:
            logger.warning(
                "Failed to record the cookie answer of %s at sign-in; sending "
                "the stored one",
                user_id,
                exc_info=True,
            )
    if stored is None:
        stored = await get_cookie_marketing_consent(user_id)
    if stored is not None:
        _send_marketing_consent(user_id, stored)


async def record_cookie_consent(
    user_id: str, report: CookieConsentReport, *, now: datetime | None = None
) -> RecordedConsent:
    """Settle *report* against the account's answer and store the result in
    one conditional write. An unknown account records nothing. Raises
    `CookieConsentConflictError` when other reports keep changing the answer
    first. *now* is the server's time, which a test may pin."""
    if now is None:
        now = datetime.now(timezone.utc)
    incoming = reported_answer(report, now=now)
    for _ in range(_WRITE_ATTEMPTS):
        rows = await query_raw_with_schema(_READ, user_id, model=_StoredRow)
        if not rows:
            return RecordedConsent(value=None, changed=False)
        stored = rows[0]
        kept = settle(stored.answer(), incoming)
        if kept is None:
            return RecordedConsent(value=stored.value, changed=False)
        written = await execute_raw_with_schema(
            _WRITE_IF_UNCHANGED,
            user_id,
            kept.value,
            _bind(kept.answered_at),
            stored.value,
            _bind(stored.answered_at),
        )
        if written:
            return RecordedConsent(value=kept.value, changed=kept.value != stored.value)
    raise CookieConsentConflictError(
        f"The cookie marketing answer of {user_id} kept changing while it was "
        "being recorded"
    )


@db_endpoint
async def get_cookie_marketing_consent(user_id: str) -> bool | None:
    """The account's marketing answer as stored now, read past every cache:
    what an event the Meta Ads destination forwards re-asserts."""
    rows = await query_raw_with_schema(_READ, user_id, model=_StoredRow)
    return rows[0].value if rows else None


def reported_answer(report: CookieConsentReport, now: datetime) -> Answer:
    """The answer a report stands for, to the millisecond the column keeps: a
    time in the future counts as none, and a decline without one as now."""
    now = _to_millisecond(now)
    answered_at = report.answered_at
    if answered_at is not None:
        if answered_at.tzinfo is None:
            answered_at = answered_at.replace(tzinfo=timezone.utc)
        answered_at = _to_millisecond(answered_at)
        if answered_at > now:
            answered_at = None
    if answered_at is None and not report.marketing:
        answered_at = now
    return Answer(value=report.marketing, answered_at=answered_at)


def settle(stored: Answer | None, incoming: Answer) -> Answer | None:
    """The answer the account keeps once *incoming* is reported, or None when
    the stored one stays as it is."""
    if stored is None:
        return incoming
    if not BIASED_TO_FALSE:
        return None if incoming == stored else incoming
    if incoming.value == stored.value:
        return incoming if _later(incoming.answered_at, stored.answered_at) else None
    if incoming.value:
        # A true replaces a false only when given after it. A stored false
        # always has a time; one without is never known to be older.
        given_after = (
            incoming.answered_at is not None
            and stored.answered_at is not None
            and incoming.answered_at > stored.answered_at
        )
        return incoming if given_after else None
    # A false replaces a true whatever its time: a browser clock running
    # behind can date a newer decline before an older accept, and a
    # withdrawal must never be lost.
    return incoming


def _later(candidate: datetime | None, current: datetime | None) -> bool:
    return candidate is not None and (current is None or candidate > current)


# The column is `timestamp(3)`: a finer time would round on the way in, and the
# same report sent again would then read as given later than the stored one.
def _to_millisecond(moment: datetime) -> datetime:
    return moment.replace(microsecond=moment.microsecond // 1000 * 1000)


def _send_marketing_consent(user_id: str, value: bool) -> None:
    if set_marketing_consent(user_id=user_id, value=value):
        return
    # Without PostHog (no key, as on most self-hosted installs) nothing could
    # have taken it.
    if posthog_client.get_posthog_client() is not None:
        logger.warning(
            "PostHog didn't take the marketing_consent of %s; the next sign-in "
            "sends it again",
            user_id,
        )


class _StoredRow(BaseModel):
    value: bool | None
    answered_at: datetime | None

    def answer(self) -> Answer | None:
        if self.value is None:
            return None
        return Answer(value=self.value, answered_at=self.answered_at)


def _bind(moment: datetime | None) -> str | None:
    return moment.isoformat() if moment is not None else None


# The columns are `timestamp without time zone` holding UTC, and the driver
# binds times as `timestamptz`: both ways convert at UTC, so a session in
# another time zone can't shift them (as in backend/data/briefing_data.py).
_READ = """
    SELECT "cookieMarketingConsent" AS value,
           ("cookieMarketingConsentAt" AT TIME ZONE 'UTC') AS answered_at
    FROM {schema_prefix}"User"
    WHERE "id" = $1
"""

_WRITE_IF_UNCHANGED = """
    UPDATE {schema_prefix}"User"
    SET "cookieMarketingConsent" = $2::boolean,
        "cookieMarketingConsentAt" = ($3::timestamptz AT TIME ZONE 'UTC')
    WHERE "id" = $1
      AND "cookieMarketingConsent" IS NOT DISTINCT FROM $4::boolean
      AND "cookieMarketingConsentAt"
          IS NOT DISTINCT FROM ($5::timestamptz AT TIME ZONE 'UTC')
"""
