"""Each new account's sign-up is reported once, through the real app and the
real database, to the journeys stack's fake PostHog (conftest.py): one
`signup_completed` with its sign-up method and the signing-up browser's
Cookiebot answer, one set of account properties, one lifecycle sync, and the
created header the browser counts its sign-up by, on that response only.

`User.signupReported` holds whether the report is owed. A new account owes it
(false, the column's default), and `POST /api/auth/user` alone reports it,
whichever request set the account up first: a write that needs its tenancy,
the self-heal, the timezone lookup, the sweep for orphaned identities, or
another tab. A row from before the column (NULL) keeps the old rule: the
call that made the row or its personal organization reports. A seeded
account is never reported.
"""

import asyncio
from datetime import datetime, timezone

import httpx
import pytest
from autogpt_libs.auth.models import DEFAULT_USER_ID
from prisma.models import AuthAccount, AuthUser

from backend.api.features.orgs.db import get_user_default_team
from backend.api.features.user.posthog_e2e_test_support import (
    Account,
    post_as,
    received,
    sign_in_as,
)
from backend.data import posthog_lifecycle_sync
from backend.data.db import execute_raw_with_schema, prisma
from backend.data.org_migration import ensure_personal_org
from backend.data.user import (
    create_default_user,
    get_or_create_user,
    get_or_create_user_with_status,
    mark_signup_reported,
)
from backend.util.test import SpinTestServer

T = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
ACCEPTED = {"marketing": True, "answered_at": T.isoformat()}
DECLINED = {"marketing": False, "answered_at": T.isoformat()}
ANSWERS = pytest.mark.parametrize(
    "report,expected",
    [
        (None, None),
        (ACCEPTED, True),
        (DECLINED, False),
        # Cookiebot's -1: allowed, never asked, so no time.
        ({"marketing": True, "answered_at": None}, True),
    ],
    ids=["no answer", "accepted", "declined", "-1"],
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@ANSWERS
async def test_a_sign_up_another_request_set_up_first_is_reported_once(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    report: dict | None,
    expected: bool | None,
):
    """A first request that needs the account's tenancy (a write, or on the
    organizations branch the workspace lookup the browser sends as soon as
    the session exists) can set the account up before the sign-up's own call
    does."""
    account = await _signed_up()
    # The bootstrap those requests run, before the sign-up's call.
    org_id, _ = await get_user_default_team(account.user_id)
    assert org_id is not None

    signed_up = await _settled(post_as(client, account, "/api/auth/user", report))

    _assert_one_report(fake_posthog, account, signed_up, expected)


async def test_signing_in_again_reports_nothing_more(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    """Later sign-ins send what every sign-in sends: the stored answer and the
    tier, again."""
    account = await _signed_up()
    signed_up = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))
    _assert_one_report(fake_posthog, account, signed_up, True)

    for _ in range(2):
        signed_in = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))
        assert signed_in.headers["X-AutoGPT-User-Created"] == "false"

    _assert_one_report(fake_posthog, account, signed_up, True, sign_ins=2)
    events = received(fake_posthog, account.user_id)
    assert _marketing_consents(events)[-2:] == [True, True]


async def test_a_sign_up_the_self_heal_set_up_first_is_reported_by_its_sign_in(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    """A request through the request context sets an account with no personal
    organization up (the self-heal), and reports nothing: the sign-up's own
    call does, with that browser's answer."""
    account = await _signed_up()
    sign_in_as(account)
    healed = await _settled(client.get("/api/api-keys"))
    assert healed.status_code == 200, healed.text
    assert _signups(fake_posthog, account) == []

    signed_up = await _settled(post_as(client, account, "/api/auth/user", DECLINED))

    _assert_one_report(fake_posthog, account, signed_up, False)


async def test_a_sign_up_the_timezone_lookup_set_up_first_is_reported_once(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    account = await _signed_up()
    sign_in_as(account)
    looked_up = await _settled(client.get("/api/auth/user/timezone"))
    assert looked_up.status_code == 200, looked_up.text
    assert _signups(fake_posthog, account) == []

    signed_up = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))

    _assert_one_report(fake_posthog, account, signed_up, True)


async def test_two_tabs_signing_up_at_once_report_it_once(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Both tabs find the report owed before either claims it: each claim
    waits until both tabs have reached it, so a claim that read the mark and
    then wrote it would report twice. The conditional claim lets one win."""
    account = await _signed_up()
    both_there = asyncio.Barrier(2)
    past_the_barrier = 0
    # On the class: the generated actions object has slots, no instance dict.
    actions = type(prisma.user)
    write = actions.update_many

    async def claim_once_both_are_there(self, *args, **kwargs):
        nonlocal past_the_barrier
        where, data = kwargs.get("where") or {}, kwargs.get("data") or {}
        if where.get("id") == account.user_id and "signupReported" in data:
            async with asyncio.timeout(30):
                await both_there.wait()
            past_the_barrier += 1
        return await write(self, *args, **kwargs)

    monkeypatch.setattr(actions, "update_many", claim_once_both_are_there)

    responses = await _settled(
        asyncio.gather(
            post_as(client, account, "/api/auth/user", ACCEPTED),
            post_as(client, account, "/api/auth/user", ACCEPTED),
            return_exceptions=True,
        )
    )

    assert past_the_barrier == 2, (
        f"{past_the_barrier} of the 2 tabs got past the barrier: both must reach "
        f"the claim within 30 s for the race to be forced. Answers: {responses}"
    )
    assert all(isinstance(r, httpx.Response) for r in responses), responses
    created = [r for r in responses if r.headers["X-AutoGPT-User-Created"] == "true"]
    assert len(created) == 1, [r.headers["X-AutoGPT-User-Created"] for r in responses]
    _assert_one_report(fake_posthog, account, created[0], True, sign_ins=1)


async def test_a_sign_up_with_no_platform_row_yet_is_reported_once(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    """The auth hook's insert didn't land: the sign-up's own call makes the
    row, and reports."""
    account = Account(label="signup-report")
    await _identity(account)

    signed_up = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))

    _assert_one_report(fake_posthog, account, signed_up, True)


async def test_a_sign_up_the_orphan_sweep_set_up_is_reported_by_its_sign_in(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    """An identity whose platform row never landed is set up by the sweep for
    orphaned identities, which reports nothing: the person's next sign-in
    does, with that browser's answer."""
    account = Account(label="signup-report")
    await _identity(account)
    # The call `heal_orphaned_auth_identities` makes for each orphan.
    healed = await _settled(
        get_or_create_user_with_status(
            {
                "sub": account.user_id,
                "email": account.email,
                "user_metadata": {"name": "Signup"},
            }
        )
    )
    assert healed.was_created and not healed.signup_reported
    assert _signups(fake_posthog, account) == []

    signed_up = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))

    _assert_one_report(fake_posthog, account, signed_up, True)


async def test_an_account_from_before_the_mark_set_up_reports_nothing(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    account = await _from_before_the_mark()
    await ensure_personal_org(account.user_id)

    for _ in range(3):
        signed_in = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))
        assert signed_in.headers["X-AutoGPT-User-Created"] == "false"

    _assert_no_report(fake_posthog, account)


async def test_an_account_from_before_the_mark_keeps_the_old_rule(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    """A row from before the mark with no personal organization yet: the call
    that sets it up reports, as before."""
    account = await _from_before_the_mark()

    signed_up = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))
    signed_in = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))

    assert signed_in.headers["X-AutoGPT-User-Created"] == "false"
    _assert_one_report(fake_posthog, account, signed_up, True, sign_ins=1)


async def test_a_seeded_account_reports_nothing(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    """A seeded account (the default user, or one a seed made and marked) is
    not a sign-up: its first sign-in reports nothing. The default user's row
    is the one the test server wrote when the session started, so this checks
    ``create_default_user``'s mark on a fresh database, as CI's is. A reused
    one can hold a default user from before the column."""
    seeded = await _signed_up()
    await get_or_create_user(seeded.payload())
    await mark_signup_reported(seeded.user_id)
    await create_default_user()
    default = Account(label="signup-report")
    default.user_id, default.email = DEFAULT_USER_ID, "default@example.com"

    for account in (seeded, default):
        signed_in = await _settled(post_as(client, account, "/api/auth/user", ACCEPTED))
        assert signed_in.headers["X-AutoGPT-User-Created"] == "false"
        _assert_no_report(fake_posthog, account)


async def _signed_up() -> Account:
    """An email sign-up as Better Auth leaves it: its identity and account,
    and the bare platform row its hook inserts, with the hook's own statement
    (provision-platform-user.ts), and no personal organization yet. The
    column's default makes the row owe its report."""
    account = Account(label="signup-report")
    await _identity(account)
    await execute_raw_with_schema(
        'INSERT INTO {schema_prefix}"User" (id, email, name, "updatedAt") '
        "VALUES ($1, $2, $3, NOW()) ON CONFLICT (id) DO NOTHING",
        account.user_id,
        account.email,
        "Signup",
    )
    return account


async def _from_before_the_mark() -> Account:
    """A sign-up whose row is from before ``signupReported`` (NULL)."""
    account = Account(label="signup-report")
    await _identity(account)
    await execute_raw_with_schema(
        'INSERT INTO {schema_prefix}"User" (id, email, name, "updatedAt", '
        '"signupReported") VALUES ($1, $2, $3, NOW(), NULL) '
        "ON CONFLICT (id) DO NOTHING",
        account.user_id,
        account.email,
        "Signup",
    )
    return account


async def _identity(account: Account) -> None:
    """The Better Auth identity and email account a sign-up makes."""
    await AuthUser.prisma().create(
        data={"id": account.user_id, "name": "Signup", "email": account.email}
    )
    await AuthAccount.prisma().create(
        data={
            "id": f"{account.user_id}-credential",
            "accountId": account.user_id,
            "providerId": "credential",
            "userId": account.user_id,
        }
    )


async def _settled(request):
    """*request*'s answer, once the lifecycle syncs it scheduled have sent
    theirs: they run in the background, after the request has answered."""
    answer = await request
    while tasks := list(posthog_lifecycle_sync._background_tasks):
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=60)
        # Done tasks leave the set in a callback, and waiting for done tasks
        # doesn't yield on Python 3.12 and later: let it run, or this never ends.
        await asyncio.sleep(0)
    return answer


def _assert_one_report(
    fake: str,
    account: Account,
    signed_up: httpx.Response,
    answer: bool | None,
    sign_ins: int = 0,
) -> None:
    """One report, sent by *signed_up*'s call, and what *sign_ins* later
    sign-ins send: the sign-up's own call sends none of that."""
    events = received(fake, account.user_id)
    signups = _named(events, "signup_completed")
    assert len(signups) == 1, signups
    assert signups[0]["properties"]["signup_method"] == "email"
    assert (signups[0]["properties"].get("$set") or {}).get(
        "marketing_consent"
    ) == answer
    assert signed_up.status_code == 200, signed_up.text
    assert signed_up.headers["X-AutoGPT-User-Created"] == "true"
    assert len(_setting(events, "email_type")) == 1, "the account's properties"
    assert len(_setting(events, "subscription_status")) == 1, "the lifecycle sync"
    assert len(_sign_in_tier_sets(events)) == sign_ins


def _assert_no_report(fake: str, account: Account) -> None:
    events = received(fake, account.user_id)
    assert _named(events, "signup_completed") == []
    assert _setting(events, "email_type") == []
    assert _setting(events, "subscription_status") == []


def _signups(fake: str, account: Account) -> list[dict]:
    return _named(received(fake, account.user_id), "signup_completed")


def _named(events: list[dict], name: str) -> list[dict]:
    return [e for e in events if e["event"] == name]


def _setting(events: list[dict], person_property: str) -> list[dict]:
    """The events that set *person_property* on the PostHog person."""
    return [e for e in events if person_property in (e["properties"].get("$set") or {})]


def _sign_in_tier_sets(events: list[dict]) -> list[dict]:
    """The tier a sign-in sets on the person, alone (`set_tier_on_sign_in`):
    a sign-up's call sends its lifecycle sync instead."""
    return [
        e
        for e in events
        if e["event"] == "$set"
        and set(e["properties"].get("$set") or {}) == {"subscription_tier"}
    ]


def _marketing_consents(events: list[dict]) -> list[bool]:
    return [
        e["properties"]["$set"]["marketing_consent"]
        for e in events
        if "marketing_consent" in (e["properties"].get("$set") or {})
    ]
