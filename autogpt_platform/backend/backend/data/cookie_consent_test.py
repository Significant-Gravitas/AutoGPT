"""The account's Cookiebot marketing answer against the real database: every
stored answer met by every kind of report a browser sends.

The rule, as the design states it (backend/data/cookie_consent.py):

- a true replaces a stored false only if the visitor gave it after the false;
- a false replaces a stored true unless the visitor gave it before the true;
- a time in the future (a browser clock ahead of ours) counts as none;
- a false without a time counts as given now;
- Cookiebot's answer for a visitor outside every consent region (-1) is a
  true without a time.

The expected answers are written out below, row by row, rather than worked
out by the code under test.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from prisma.models import User

from backend.data import cookie_consent
from backend.data.cookie_consent import (
    CookieConsentReport,
    RecordedConsent,
    get_cookie_marketing_consent,
    record_cookie_consent,
)
from backend.data.db import query_raw_with_schema
from backend.util.test import SpinTestServer

# A fixed moment in the past, so an hour after it is still a past answer.
T = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)

STORED: dict[str, tuple[bool, datetime | None] | None] = {
    "nothing stored": None,
    "stored true without a time (-1)": (True, None),
    "stored true given at T": (True, T),
    "stored false given at T": (False, T),
}

# The future one is built per test: "now" moves.
REPORTS: dict[str, tuple[bool, datetime | None] | str] = {
    "true given before T": (True, T - HOUR),
    "true given at T": (True, T),
    "true given after T": (True, T + HOUR),
    "true without a time (-1)": (True, None),
    "true dated in the future": "future true",
    "false given before T": (False, T - HOUR),
    "false given at T": (False, T),
    "false given after T": (False, T + HOUR),
    "false without a time (re-ask)": (False, None),
}

# What the account holds afterwards, for each stored answer and report.
EXPECTED: dict[str, dict[str, bool]] = {
    "nothing stored": {
        "true given before T": True,
        "true given at T": True,
        "true given after T": True,
        "true without a time (-1)": True,
        "true dated in the future": True,
        "false given before T": False,
        "false given at T": False,
        "false given after T": False,
        "false without a time (re-ask)": False,
    },
    # A true without a time can't be known to be newer than any false.
    "stored true without a time (-1)": {
        "true given before T": True,
        "true given at T": True,
        "true given after T": True,
        "true without a time (-1)": True,
        "true dated in the future": True,
        "false given before T": False,
        "false given at T": False,
        "false given after T": False,
        "false without a time (re-ask)": False,
    },
    # Only a decline the visitor gave before the accept leaves it standing;
    # one given at the same moment wins.
    "stored true given at T": {
        "true given before T": True,
        "true given at T": True,
        "true given after T": True,
        "true without a time (-1)": True,
        "true dated in the future": True,
        "false given before T": True,
        "false given at T": False,
        "false given after T": False,
        "false without a time (re-ask)": False,
    },
    # Only an accept the visitor gave after the decline replaces it. Neither
    # -1 nor one dated in the future does: neither time can be ordered.
    "stored false given at T": {
        "true given before T": False,
        "true given at T": False,
        "true given after T": True,
        "true without a time (-1)": False,
        "true dated in the future": False,
        "false given before T": False,
        "false given at T": False,
        "false given after T": False,
        "false without a time (re-ask)": False,
    },
}

CASES = [(stored, report) for stored in STORED for report in REPORTS]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "stored_name,report_name", CASES, ids=[f"{s} + {r}" for s, r in CASES]
)
async def test_a_report_settles_against_the_stored_answer_biased_to_false(
    server: SpinTestServer, stored_name: str, report_name: str
):
    user_id = await _account_holding(STORED[stored_name])
    try:
        recorded = await record_cookie_consent(user_id, _report(report_name))

        expected = EXPECTED[stored_name][report_name]
        assert await get_cookie_marketing_consent(user_id) is expected
        assert recorded.value is expected
        stored = STORED[stored_name]
        assert recorded.changed is (stored is None or stored[0] is not expected)
        row = await User.prisma().find_unique_or_raise(where={"id": user_id})
        assert row.cookieMarketingConsentAt is None or (
            row.cookieMarketingConsentAt <= datetime.now(timezone.utc)
        ), "a stored answer time is never in the future"
    finally:
        await User.prisma().delete(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_decline_without_a_time_counts_as_given_now(server: SpinTestServer):
    # Cookiebot asking again sends a false without a time. Given now, it
    # loses to an accept the visitor gives afterwards, and only to that.
    # The server's clock is pinned: the accept given a second after the
    # decline must not land in the decline's millisecond.
    user_id = await _account_holding((True, T))
    asked_again = T + 2 * HOUR
    try:
        await record_cookie_consent(
            user_id,
            CookieConsentReport(marketing=False, answered_at=None),
            now=asked_again,
        )
        assert await get_cookie_marketing_consent(user_id) is False

        await record_cookie_consent(
            user_id,
            CookieConsentReport(
                marketing=True, answered_at=asked_again - timedelta(minutes=1)
            ),
            now=asked_again + timedelta(minutes=5),
        )
        assert await get_cookie_marketing_consent(user_id) is False

        await record_cookie_consent(
            user_id,
            CookieConsentReport(
                marketing=True, answered_at=asked_again + timedelta(seconds=1)
            ),
            now=asked_again + timedelta(minutes=5),
        )
        assert await get_cookie_marketing_consent(user_id) is True
    finally:
        await User.prisma().delete(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_two_reports_at_once_settle_one_after_the_other(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    # Two browsers decline at once. Both read the stored accept before either
    # writes: the conditional write lets one through, and the other settles
    # again against it, so the change is counted (and sent) once.
    user_id = await _account_holding((True, T))
    both_read = asyncio.Barrier(2)
    first_reads = 2
    read = cookie_consent.query_raw_with_schema

    async def read_then_wait_for_the_other(*args, **kwargs):
        nonlocal first_reads
        rows = await read(*args, **kwargs)
        if first_reads > 0:
            first_reads -= 1
            await asyncio.wait_for(both_read.wait(), timeout=10)
        return rows

    monkeypatch.setattr(
        cookie_consent, "query_raw_with_schema", read_then_wait_for_the_other
    )
    try:
        recorded = await asyncio.gather(
            record_cookie_consent(
                user_id, CookieConsentReport(marketing=False, answered_at=T + HOUR)
            ),
            record_cookie_consent(
                user_id,
                CookieConsentReport(marketing=False, answered_at=T + 2 * HOUR),
            ),
        )

        assert first_reads == 0, "both reports read the stored answer first"
        row = await User.prisma().find_unique_or_raise(where={"id": user_id})
        assert (row.cookieMarketingConsent, row.cookieMarketingConsentAt) == (
            False,
            T + 2 * HOUR,
        )
        assert [r.value for r in recorded] == [False, False]
        assert sorted(r.changed for r in recorded) == [False, True]
    finally:
        await User.prisma().delete(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_the_same_report_again_writes_nothing(server: SpinTestServer):
    # The column keeps milliseconds. A report finer than that is stored to the
    # millisecond, so the same report sent again isn't taken as a later one.
    user_id = await _account_holding(None)
    report = CookieConsentReport(
        marketing=True, answered_at=T + timedelta(microseconds=123_456)
    )
    try:
        await record_cookie_consent(user_id, report)
        version = await _row_version(user_id)

        again = await record_cookie_consent(user_id, report)

        assert again == RecordedConsent(value=True, changed=False)
        assert await _row_version(user_id) == version, "the row was written again"
        row = await User.prisma().find_unique_or_raise(where={"id": user_id})
        assert row.cookieMarketingConsentAt == T + timedelta(milliseconds=123)
    finally:
        await User.prisma().delete(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_an_unknown_account_records_nothing(server: SpinTestServer):
    recorded = await record_cookie_consent(
        str(uuid4()), CookieConsentReport(marketing=True, answered_at=T)
    )

    assert recorded.value is None
    assert recorded.changed is False


def _report(name: str) -> CookieConsentReport:
    report = REPORTS[name]
    if report == "future true":
        future = datetime.now(timezone.utc) + timedelta(days=1)
        return CookieConsentReport(marketing=True, answered_at=future)
    assert not isinstance(report, str)
    marketing, answered_at = report
    return CookieConsentReport(marketing=marketing, answered_at=answered_at)


async def _account_holding(stored: tuple[bool, datetime | None] | None) -> str:
    user_id = str(uuid4())
    await User.prisma().create(
        data={
            "id": user_id,
            "email": f"cookie-consent-{user_id}@example.com",
            "cookieMarketingConsent": stored[0] if stored else None,
            "cookieMarketingConsentAt": stored[1] if stored else None,
        }
    )
    return user_id


async def _row_version(user_id: str) -> str:
    """The row's version: every write to it gives it a new one."""
    rows = await query_raw_with_schema(
        'SELECT xmin::text AS version FROM {schema_prefix}"User" WHERE "id" = $1',
        user_id,
    )
    return rows[0]["version"]
