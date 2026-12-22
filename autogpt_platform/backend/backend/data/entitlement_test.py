"""The one entitlement check: the user's own plan in a personal organization,
the team organization's plan (and an active membership) in a team one."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import fastapi
import pytest
from autogpt_libs.auth.models import RequestContext

from backend.copilot.rate_limit import SubscriptionTier
from backend.data import entitlement, org_plan
from backend.data.org_plan import OrgPlan, OrgPlanSnapshot
from backend.util.exceptions import UserPaywalledError

NOW = datetime.now(timezone.utc)


def _plan(**changes) -> OrgPlan:
    fields = {
        "tier": SubscriptionTier.BUSINESS,
        "seats": 3,
        "status": "active",
        "ends_at": None,
        "note": None,
        "updated_at": NOW,
    }
    return OrgPlan(**(fields | changes))


def _team(plan: OrgPlan | None = None, **changes) -> OrgPlanSnapshot:
    fields = {"org_id": "team-org", "exists": True, "is_personal": False}
    return OrgPlanSnapshot(**(fields | {"is_live": True, "plan": plan} | changes))


@pytest.fixture
def world(mocker):
    """The user's own plan, the org, membership, where an ended plan's
    refusal sends them (a member who can't renew it, unless a test says so),
    the owner's display name (none, unless a test says so), the org's name,
    and the payments setting. An exception stands for a read that fails."""
    state = SimpleNamespace(
        own_paywalled=False,
        own_tier=SubscriptionTier.PRO,
        snapshot=_team(_plan()),
        member=True,
        role="member",
        owner_name=None,
        org_name="Acme Robotics",
        payments=True,
    )

    def read(value):
        if isinstance(value, Exception):
            raise value
        return value

    mocker.patch.object(
        entitlement.rate_limit,
        "is_user_paywalled",
        AsyncMock(side_effect=lambda _u: state.own_paywalled),
    )
    mocker.patch.object(
        entitlement.rate_limit,
        "get_user_tier",
        AsyncMock(side_effect=lambda _u: state.own_tier),
    )
    mocker.patch.object(
        entitlement,
        "get_org_plan_snapshot",
        AsyncMock(side_effect=lambda _o: state.snapshot),
    )
    membership = SimpleNamespace(
        query_active_membership=AsyncMock(side_effect=lambda _o, _u: state.member),
        query_renewal_role=AsyncMock(side_effect=lambda _o, _u: read(state.role)),
        query_owner_display_name=AsyncMock(
            side_effect=lambda _o: read(state.owner_name)
        ),
        query_org_name=AsyncMock(side_effect=lambda _o: read(state.org_name)),
    )
    mocker.patch.object(entitlement, "org_plan_db", return_value=membership)
    mocker.patch.object(
        entitlement,
        "is_platform_payment_enabled",
        side_effect=lambda: state.payments,
    )
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("org_id", [None, "personal-org"])
async def test_no_org_or_a_personal_org_uses_the_users_own_plan(world, org_id):
    world.snapshot = OrgPlanSnapshot(
        org_id="personal-org", exists=True, is_personal=True, is_live=True
    )
    world.own_paywalled, world.own_tier = True, SubscriptionTier.NO_TIER

    result = await entitlement.get_entitlement("u", org_id)

    assert result.scope == "personal"
    assert result.paywall == "no_plan"
    assert await entitlement.get_user_tier("u", org_id) == SubscriptionTier.NO_TIER


@pytest.mark.asyncio
async def test_a_team_plan_gives_its_tier_to_a_member_without_one(world):
    world.own_paywalled, world.own_tier = True, SubscriptionTier.NO_TIER

    result = await entitlement.get_entitlement("u", "team-org")

    assert (result.scope, result.paywall) == ("organization", None)
    assert result.tier == SubscriptionTier.BUSINESS
    assert await entitlement.get_user_tier("u", "team-org") == SubscriptionTier.BUSINESS


@pytest.mark.asyncio
async def test_personal_pro_does_not_count_in_a_team_org_without_a_plan(world):
    world.snapshot = _team(None)

    reason = await entitlement.paywall_reason("u", "team-org")

    assert reason == "org_plan_required"
    assert await entitlement.get_user_tier("u", "team-org") == SubscriptionTier.NO_TIER
    assert "organization needs an active plan" in entitlement.paywall_message(reason)
    assert "Upgrade" not in entitlement.paywall_message(reason)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plan",
    [
        _plan(ends_at=NOW - timedelta(minutes=1)),
        _plan(status="canceled"),
    ],
    ids=["past-its-end-date", "not-active"],
)
async def test_a_plan_that_doesnt_count_paywalls_the_org(world, grace_days, plan):
    world.snapshot = _team(plan)
    assert await entitlement.is_user_paywalled("u", "team-org")


@pytest.mark.asyncio
async def test_a_plan_with_an_end_date_ahead_counts(world):
    world.snapshot = _team(_plan(ends_at=NOW + timedelta(days=30)))
    assert not await entitlement.is_user_paywalled("u", "team-org")


@pytest.mark.asyncio
async def test_someone_who_isnt_a_member_is_refused_even_on_a_plan(world):
    world.member = False
    assert await entitlement.paywall_reason("u", "team-org") == "not_member"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot, reason",
    [
        (_team(_plan(), is_live=False, is_deleted=True), "org_inactive"),
        (OrgPlanSnapshot(org_id="team-org", exists=False), "org_inactive"),
        (_team(_plan(), is_live=False), "org_archived"),
    ],
    ids=["deleted", "missing", "archived"],
)
async def test_an_org_that_is_gone_or_archived_refuses(world, snapshot, reason):
    world.snapshot = snapshot
    assert await entitlement.paywall_reason("u", "team-org") == reason


@pytest.mark.asyncio
async def test_with_payments_off_a_member_is_not_paywalled_without_a_plan(world):
    world.snapshot, world.payments = _team(None), False
    assert await entitlement.paywall_reason("u", "team-org") is None


@pytest.mark.asyncio
async def test_background_work_raises_the_orgs_refusal(world):
    world.snapshot = _team(None)
    with pytest.raises(UserPaywalledError, match="to run workflows"):
        await entitlement.require_entitlement("u", "team-org", action="run workflows")


@pytest.mark.asyncio
async def test_the_http_gate_answers_503_when_the_plan_cant_be_read(world, mocker):
    mocker.patch.object(
        entitlement, "get_org_plan_snapshot", AsyncMock(side_effect=RuntimeError)
    )
    with pytest.raises(fastapi.HTTPException) as error:
        await entitlement.enforce_entitlement("u", "team-org")
    assert error.value.status_code == 503
    assert error.value.headers == {"Retry-After": "30"}


@pytest.mark.asyncio
async def test_the_route_dependency_reads_the_verified_context(world):
    world.snapshot = _team(None)
    ctx = RequestContext(
        user_id="u",
        org_id="team-org",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    with pytest.raises(UserPaywalledError, match="organization needs"):
        await entitlement.enforce_payment_paywall(ctx)


@pytest.fixture
def memberships(world, mocker):
    """The organizations the user belongs to, by id: each one's snapshot, and
    whether their membership there is active."""
    state = SimpleNamespace(snapshots={}, active=set())
    mocker.patch.object(
        entitlement,
        "get_org_plan_snapshot",
        AsyncMock(side_effect=lambda org_id: state.snapshots[org_id]),
    )
    db = SimpleNamespace(
        query_member_org_ids=AsyncMock(side_effect=lambda _u: list(state.snapshots)),
        query_active_membership=AsyncMock(
            side_effect=lambda org_id, _u: org_id in state.active
        ),
    )
    mocker.patch.object(entitlement, "org_plan_db", return_value=db)
    return state


def _belong(memberships, org_id: str, snapshot: OrgPlanSnapshot, active=True):
    memberships.snapshots[org_id] = snapshot.model_copy(update={"org_id": org_id})
    if active:
        memberships.active.add(org_id)


PERSONAL = OrgPlanSnapshot(
    org_id="personal-org", exists=True, is_personal=True, is_live=True
)


@pytest.mark.asyncio
async def test_a_team_orgs_plan_covers_an_active_member_without_a_plan(
    world, memberships
):
    world.own_paywalled, world.own_tier = True, SubscriptionTier.NO_TIER
    _belong(memberships, "personal-org", PERSONAL)
    _belong(memberships, "team-org", _team(_plan()))

    assert await entitlement.covering_org_id("u") == "team-org"
    # Their own plan isn't asked: a personal organization never counts.
    entitlement.rate_limit.is_user_paywalled.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot, active, payments",
    [
        (_team(_plan(ends_at=NOW - timedelta(minutes=1))), True, True),
        (_team(_plan(status="canceled")), True, True),
        (_team(None), True, True),
        (_team(None), True, False),
        (_team(_plan(), is_live=False), True, True),
        # With a plan, so the missing organization is what refuses it.
        (OrgPlanSnapshot(org_id="team-org", exists=False, plan=_plan()), True, True),
        (_team(_plan()), False, True),
        (PERSONAL.model_copy(update={"plan": _plan()}), True, True),
    ],
    ids=[
        "plan-ended",
        "plan-canceled",
        "no-plan",
        "no-plan-payments-off",
        "archived-or-deleted",
        "missing",
        "membership-not-active",
        "personal-org",
    ],
)
async def test_no_cover_without_a_counting_plan_a_live_team_org_and_an_active_membership(
    world, memberships, grace_days, snapshot, active, payments
):
    world.payments = payments
    _belong(memberships, "team-org", snapshot, active=active)

    assert await entitlement.covering_org_id("u") is None


@pytest.mark.asyncio
async def test_one_team_org_whose_plan_covers_them_is_enough(world, memberships):
    _belong(memberships, "personal-org", PERSONAL)
    _belong(memberships, "ended-org", _team(_plan(ends_at=NOW - timedelta(days=1))))
    _belong(memberships, "left-org", _team(_plan()), active=False)
    _belong(memberships, "paid-org", _team(_plan()))

    assert await entitlement.covering_org_id("u") == "paid-org"


@pytest.mark.asyncio
async def test_someone_in_no_organization_is_not_covered(world, memberships):
    assert await entitlement.covering_org_id("u") is None


@pytest.mark.asyncio
async def test_the_covering_org_is_the_first_that_covers_them_in_the_order_joined(
    world, memberships
):
    """The membership read lists the one joined most recently first; of the
    organizations that cover them, that one is where they work now."""
    _belong(memberships, "left-org", _team(_plan()), active=False)
    _belong(memberships, "unpaid-org", _team(None))
    _belong(memberships, "newer-org", _team(_plan()))
    _belong(memberships, "older-org", _team(_plan()))
    _belong(memberships, "personal-org", PERSONAL)

    assert await entitlement.covering_org_id("u") == "newer-org"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "own_plan_lets_them_in, opens",
    [(False, "team-org"), (True, None)],
    ids=["personal-paywall", "own-plan"],
)
async def test_a_device_opens_the_covering_org_only_instead_of_a_personal_paywall(
    world, memberships, own_plan_lets_them_in, opens
):
    """Someone their own plan lets into their personal organization opens
    there, as before; only someone it would ask for a plan opens in the
    company's organization instead."""
    world.own_paywalled = not own_plan_lets_them_in
    _belong(memberships, "personal-org", PERSONAL)
    _belong(memberships, "team-org", _team(_plan()))

    assert await entitlement.covering_org_to_open("u", "personal-org") == opens


# ---------------------------------------------------------------------------
# When the plan ends: full access until the end date plus the grace days
# (ORG_PLAN_GRACE_DAYS), then read-only with its own refusal.
# ---------------------------------------------------------------------------


@pytest.fixture
def grace_days(mocker):
    """Sets the installation's grace days; 0, the default, until a test says."""

    def set_days(days: int) -> None:
        mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", days)

    set_days(0)
    return set_days


def _ends(delta: timedelta) -> OrgPlanSnapshot:
    """A team org whose plan ends *delta* from now: negative has passed."""
    return _team(_plan(ends_at=datetime.now(timezone.utc) + delta))


@pytest.mark.asyncio
async def test_full_access_before_the_end_date(world, grace_days):
    world.snapshot = _ends(timedelta(minutes=5))

    assert await entitlement.paywall_reason("u", "team-org") is None
    assert await entitlement.get_user_tier("u", "team-org") == SubscriptionTier.BUSINESS
    assert not await entitlement.org_plan_has_ended("team-org")


@pytest.mark.asyncio
async def test_with_no_grace_days_the_org_is_read_only_from_the_end_date(
    world, grace_days
):
    world.snapshot = _ends(-timedelta(seconds=1))

    reason = await entitlement.paywall_reason("u", "team-org")

    assert reason == "org_plan_ended"
    assert await entitlement.org_plan_has_ended("team-org")
    assert await entitlement.get_user_tier("u", "team-org") == SubscriptionTier.NO_TIER
    with pytest.raises(UserPaywalledError) as refused:
        await entitlement.require_entitlement("u", "team-org", action="run workflows")
    assert str(refused.value) == (
        "This organization's plan has ended, so you can't run workflows until "
        "it's renewed. Its workflows and chats stay open to read. Ask its "
        "owner to renew it."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ended_ago, reason",
    [
        (timedelta(0), None),
        (timedelta(days=7) - timedelta(minutes=5), None),
        (timedelta(days=7), "org_plan_ended"),
    ],
    ids=["on-the-end-date", "last-minutes-of-day-7", "after-day-7"],
)
async def test_with_7_grace_days_full_access_lasts_through_day_7(
    world, grace_days, ended_ago, reason
):
    grace_days(7)
    world.snapshot = _ends(-ended_ago)

    assert await entitlement.paywall_reason("u", "team-org") == reason
    assert await entitlement.org_plan_has_ended("team-org") is (reason is not None)


@pytest.mark.asyncio
async def test_with_payments_off_an_ended_plan_changes_nothing(world, grace_days):
    world.payments = False
    world.snapshot = _ends(-timedelta(days=30))

    assert await entitlement.paywall_reason("u", "team-org") is None
    assert not await entitlement.org_plan_has_ended("team-org")


@pytest.mark.asyncio
async def test_with_payments_off_whether_the_plan_ended_reads_nothing(
    world, grace_days
):
    """The scheduler and the turn queue ask for every run, so a self-hosted
    install, where plans never end, must not pay a lookup for each."""
    world.payments = False
    world.snapshot = _ends(-timedelta(days=30))

    assert not await entitlement.org_plan_has_ended("team-org")
    entitlement.get_org_plan_snapshot.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_canceled_plan_is_not_an_ended_one(world, grace_days):
    world.snapshot = _team(_plan(status="canceled"))

    assert await entitlement.paywall_reason("u", "team-org") == "org_plan_required"
    assert not await entitlement.org_plan_has_ended("team-org")


@pytest.mark.asyncio
async def test_whether_the_plan_ended_never_reads_a_personal_plan(world, grace_days):
    """Work that needs no plan of its own asks it, so a personal account's
    plan, or an outage reading it, must not come into it."""
    world.snapshot = OrgPlanSnapshot(
        org_id="personal-org", exists=True, is_personal=True, is_live=True
    )

    assert not await entitlement.org_plan_has_ended("personal-org")
    assert not await entitlement.org_plan_has_ended(None)
    entitlement.rate_limit.is_user_paywalled.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_http_gate_for_work_without_a_plan_refuses_an_ended_org(
    world, grace_days
):
    world.snapshot = _ends(-timedelta(days=1))

    with pytest.raises(UserPaywalledError, match="you can't send messages until"):
        await entitlement.refuse_if_org_plan_ended(
            "u", "team-org", action="send messages"
        )

    world.snapshot = _ends(timedelta(days=1))
    await entitlement.refuse_if_org_plan_ended("u", "team-org", action="send messages")


_ENDED = (
    "This organization's plan has ended, so you can't run workflows until "
    "it's renewed. Its workflows and chats stay open to read. "
)


def _member_context() -> RequestContext:
    return RequestContext(
        user_id="u",
        org_id="team-org",
        team_id=None,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


# The gates of the app's own surfaces, as those surfaces call them: each may
# name the owner to an active member.
_IN_THE_APP = [
    lambda: entitlement.enforce_entitlement(
        "u", "team-org", action="run workflows", name_the_owner=True
    ),
    lambda: entitlement.refuse_if_org_plan_ended(
        "u", "team-org", action="run workflows", name_the_owner=True
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role, owner_name, last_words",
    [
        ("renewer", "Dana", "Contact AutoGPT to renew it."),
        ("member", "Dana", "Ask Dana to renew it."),
        ("member", None, "Ask its owner to renew it."),
        (
            "member",
            ConnectionError("database unavailable"),
            "Ask its owner to renew it.",
        ),
        (
            ConnectionError("database unavailable"),
            "Dana",
            "Contact AutoGPT, or ask its owner, to renew it.",
        ),
    ],
    ids=[
        "owner-admin-or-billing-manager",
        "member",
        "member-of-an-org-whose-owner-has-no-name",
        "member-whose-owner-cant-be-read",
        "role-unreadable",
    ],
)
async def test_an_ended_plans_refusal_tells_each_reader_whom_to_ask(
    world, grace_days, role, owner_name, last_words
):
    """As the banner does, in the app: those who can renew the plan, its
    owners, admins and billing managers whom the banner offers Renew, are
    sent to AutoGPT, and every other active member to the owner, by display
    name, or "its owner". A role that can't be read still refuses, in words
    that fit both. The owner is read only for a member who can't renew."""
    world.snapshot = _ends(-timedelta(days=1))
    world.role = role
    world.owner_name = owner_name

    for gate in _IN_THE_APP:
        with pytest.raises(UserPaywalledError) as refused:
            await gate()
        assert str(refused.value) == _ENDED + last_words
        assert (refused.value.reason, refused.value.org_id) == (
            "org_plan_ended",
            "team-org",
        )
    members = entitlement.org_plan_db.return_value
    assert members.query_renewal_role.await_args_list == [call("team-org", "u")] * 2
    owner_reads = members.query_owner_display_name.await_args_list
    assert owner_reads == ([call("team-org")] * 2 if role == "member" else [])


@pytest.mark.asyncio
async def test_the_route_dependency_names_the_owner_to_a_member(world, grace_days):
    """The app's routes behind ``enforce_payment_paywall`` word the refusal
    as the chat does."""
    world.snapshot = _ends(-timedelta(days=1))
    world.owner_name = "Dana"

    with pytest.raises(UserPaywalledError) as refused:
        await entitlement.enforce_payment_paywall(_member_context())

    assert str(refused.value).endswith("Ask Dana to renew it.")


@pytest.mark.asyncio
async def test_an_ended_plans_refusal_names_nobody_to_someone_outside_the_org(
    world, grace_days
):
    """The plan gate doesn't check membership, so it can refuse someone who
    is no longer an active member, such as one continuing an old chat: they
    are told to ask "its owner", and the owner isn't read."""
    world.snapshot = _ends(-timedelta(days=1))
    world.role = "outsider"
    world.owner_name = "Dana"

    with pytest.raises(UserPaywalledError) as refused:
        await entitlement.refuse_if_org_plan_ended(
            "u", "team-org", action="run workflows", name_the_owner=True
        )

    assert str(refused.value) == _ENDED + "Ask its owner to renew it."
    entitlement.org_plan_db.return_value.query_owner_display_name.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_ended_plans_refusal_names_nobody_outside_the_app(world, grace_days):
    """Background work, the External API and MCP tools call the gates as
    they are: their refusal sends a member to "its owner", unnamed, and the
    owner isn't read. The exception carries the reason and the organization,
    which is what a log records."""
    world.snapshot = _ends(-timedelta(days=1))
    world.owner_name = "Dana"
    gates = [
        entitlement.require_entitlement,
        entitlement.enforce_entitlement,
        entitlement.refuse_if_org_plan_ended,
    ]

    for gate in gates:
        with pytest.raises(UserPaywalledError) as refused:
            await gate("u", "team-org", action="run workflows")
        assert str(refused.value) == _ENDED + "Ask its owner to renew it."
        assert (refused.value.reason, refused.value.org_id) == (
            "org_plan_ended",
            "team-org",
        )
    entitlement.org_plan_db.return_value.query_owner_display_name.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_ended_plans_refusal_stands_when_no_database_client_is_at_hand(
    world, grace_days, mocker
):
    """The accessor itself can fail, as the reads can: the refusal still
    stands, in the words that fit everyone."""
    world.snapshot = _ends(-timedelta(days=1))
    mocker.patch.object(
        entitlement, "org_plan_db", side_effect=RuntimeError("no database client")
    )

    with pytest.raises(UserPaywalledError) as refused:
        await entitlement.refuse_if_org_plan_ended(
            "u", "team-org", action="run workflows", name_the_owner=True
        )

    assert str(refused.value) == (
        _ENDED + "Contact AutoGPT, or ask its owner, to renew it."
    )


# A plan refusal for work in a team organization other than the one open, as a
# route that finds the work by id words it.
_ELSEWHERE = {
    "org_plan_required": (
        "{org} needs an active plan to run workflows. Ask its owner to contact "
        "AutoGPT about a team plan."
    ),
    "org_plan_ended": (
        "{org}'s plan has ended, so you can't run workflows until it's renewed. "
        "Its workflows and chats stay open to read. Ask its owner to renew it."
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["org_plan_required", "org_plan_ended"])
@pytest.mark.parametrize(
    "org_name, called",
    [
        ("Acme Robotics", "Acme Robotics"),
        (None, "Another organization"),
        (ConnectionError("database unavailable"), "Another organization"),
    ],
    ids=["named", "nameless", "name-unreadable"],
)
async def test_a_plan_refusal_for_work_in_another_organization_says_which(
    world, reason, org_name, called
):
    """With another organization open, "this organization" would point at the
    one open, so the refusal names the one the work is in, and one whose name
    can't be read is "another organization"."""
    world.org_name = org_name

    words = await entitlement.refusal_message(
        "u", "team-org", reason, "run workflows", on_screen="other-org"
    )

    assert words == _ELSEWHERE[reason].format(org=called)
