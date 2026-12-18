"""The account's Cookiebot marketing answer against the real database: every
stored answer met by every kind of report a browser sends.

The rule, as the design states it (backend/data/cookie_consent.py):

- a true replaces a stored false only if the visitor gave it after the false;
- a false replaces a stored true unless the visitor gave it before the true;
- a false without a time counts as given now, and a time in the future as now;
- Cookiebot's answer for a visitor outside every consent region (-1) is a
  true without a time.

The expected answers are written out below, row by row, rather than worked
out by the code under test.
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from prisma.models import User

from backend.data.cookie_consent import (
    CookieConsentReport,
    get_cookie_marketing_consent,
    record_cookie_consent,
)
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
    # Only an accept the visitor gave after the decline replaces it; -1 never
    # does, and one dated in the future counts as given now.
    "stored false given at T": {
        "true given before T": False,
        "true given at T": False,
        "true given after T": True,
        "true without a time (-1)": False,
        "true dated in the future": True,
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
    user_id = await _account_holding((True, T))
    try:
        await record_cookie_consent(
            user_id, CookieConsentReport(marketing=False, answered_at=None)
        )
        assert await get_cookie_marketing_consent(user_id) is False

        earlier = datetime.now(timezone.utc) - timedelta(minutes=1)
        await record_cookie_consent(
            user_id, CookieConsentReport(marketing=True, answered_at=earlier)
        )
        assert await get_cookie_marketing_consent(user_id) is False

        later = datetime.now(timezone.utc) + timedelta(seconds=1)
        await record_cookie_consent(
            user_id, CookieConsentReport(marketing=True, answered_at=later)
        )
        assert await get_cookie_marketing_consent(user_id) is True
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
