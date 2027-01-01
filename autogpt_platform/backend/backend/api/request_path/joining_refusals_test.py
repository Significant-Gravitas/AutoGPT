"""What someone invited to an organization is told, end to end through the real
app and Postgres: a code beside the sentence each time their answer is refused,
by the emailed link and by the invitation's id alike, and who sent each
invitation in their own list."""

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import get_args

import httpx
import pytest
import pytest_asyncio
from prisma.models import OrgInvitation
from pydantic import BaseModel

from backend.api.features.orgs import db as org_db
from backend.api.features.orgs import invitation_routes, invitee_routes, seats
from backend.api.features.orgs.invitation_refusal import (
    InvitationNotSent,
    InvitationRefusalCode,
)
from backend.api.features.orgs.rollout import COLLABORATION_REFUSED
from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

ALREADY_ACCEPTED = "Invitation already accepted"
EXPIRED = "Invitation has expired"
NO_LONGER_AVAILABLE = "Invitation is no longer available"
OTHER_ADDRESS = "This invitation was sent to a different email address"


class Invited(BaseModel):
    owner: Account
    newcomer: Account
    org_id: str
    general: str

    async def invitation(self, **changed: object) -> OrgInvitation:
        return await prisma.orginvitation.create(
            data={
                "orgId": self.org_id,
                "email": f"{self.newcomer.user_id}@example.com",
                "invitedByUserId": self.owner.user_id,
                "expiresAt": datetime.now(UTC) + timedelta(days=3),
                **changed,
            }
        )

    async def plan(self, *, seats: int, days: int = 90) -> None:
        await prisma.organizationsubscription.create(
            data={
                "organizationId": self.org_id,
                "planTier": "BUSINESS",
                "status": "active",
                "seats": seats,
                "endsAt": datetime.now(UTC) + timedelta(days=days),
            }
        )


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def invited(accounts: Accounts) -> AsyncIterator[Invited]:
    owner, newcomer = await accounts.personal(), await accounts.personal()
    await accounts.prove_email(newcomer)
    org_id, general = await accounts.team_org(owner)
    yield Invited(owner=owner, newcomer=newcomer, org_id=org_id, general=general)


Case = Callable[
    [Invited, Accounts, pytest.MonkeyPatch, Callable[[bool], None]],
    Awaitable[OrgInvitation],
]


async def _accepted(invited: Invited, *_: object) -> OrgInvitation:
    return await invited.invitation(acceptedAt=datetime.now(UTC))


async def _taken_back(invited: Invited, *_: object) -> OrgInvitation:
    return await invited.invitation(revokedAt=datetime.now(UTC))


async def _run_out(invited: Invited, *_: object) -> OrgInvitation:
    return await invited.invitation(expiresAt=datetime.now(UTC) - timedelta(days=1))


async def _a_member_already(
    invited: Invited, accounts: Accounts, *_: object
) -> OrgInvitation:
    await accounts.join(invited.newcomer, invited.org_id, invited.general)
    return await invited.invitation()


async def _in_too_many(
    invited: Invited, _: Accounts, monkeypatch: pytest.MonkeyPatch, *__: object
) -> OrgInvitation:
    # Their personal one is all they may have.
    monkeypatch.setattr(org_db, "MAX_ORGS_PER_USER", 1)
    return await invited.invitation()


async def _organizations_off(
    invited: Invited, _: Accounts, monkeypatch: pytest.MonkeyPatch, *__: object
) -> OrgInvitation:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    return await invited.invitation()


async def _no_plan(
    invited: Invited,
    _: Accounts,
    __: pytest.MonkeyPatch,
    payments: Callable[[bool], None],
) -> OrgInvitation:
    payments(True)
    return await invited.invitation()


async def _plan_ended(
    invited: Invited,
    _: Accounts,
    __: pytest.MonkeyPatch,
    payments: Callable[[bool], None],
) -> OrgInvitation:
    payments(True)
    await invited.plan(seats=9, days=-1)
    return await invited.invitation()


async def _no_seat(
    invited: Invited,
    _: Accounts,
    __: pytest.MonkeyPatch,
    payments: Callable[[bool], None],
) -> OrgInvitation:
    payments(True)
    await invited.plan(seats=1)
    return await invited.invitation()


async def _sender_lost_the_role(
    invited: Invited, accounts: Accounts, *_: object
) -> OrgInvitation:
    sender = await accounts.personal()
    await accounts.join(sender, invited.org_id, invited.general)
    return await invited.invitation(
        invitedByUserId=sender.user_id, isBillingManager=True
    )


async def _to_a_personal_one(invited: Invited, *_: object) -> OrgInvitation:
    return await invited.invitation(orgId=invited.owner.org_id)


SEATS_TAKEN = (
    "All 1 seats on this organization's plan are taken by members and pending "
    "invitations. Ask AutoGPT to add seats, or revoke a pending invitation."
)
REFUSALS: dict[str, tuple[Case, int, InvitationRefusalCode, str]] = {
    "accepted": (_accepted, 400, "already_accepted", ALREADY_ACCEPTED),
    "taken back": (_taken_back, 400, "revoked", "Invitation has been revoked"),
    "run out": (_run_out, 400, "expired", EXPIRED),
    "a member already": (
        _a_member_already,
        409,
        "already_a_member",
        "This user is already a member",
    ),
    "in too many": (
        _in_too_many,
        400,
        "too_many_organizations",
        "An account belongs to at most 1 organizations",
    ),
    "organizations off": (
        _organizations_off,
        403,
        "not_open_to_account",
        COLLABORATION_REFUSED,
    ),
    "no plan": (_no_plan, 409, "no_plan", seats.NO_PLAN_REFUSAL),
    "plan ended": (_plan_ended, 409, "no_plan", seats.NO_PLAN_REFUSAL),
    "no seat": (_no_seat, 409, "no_free_seat", SEATS_TAKEN),
    "sender lost the role": (
        _sender_lost_the_role,
        409,
        "sender_may_not_give_role",
        invitation_routes.BILLING_INVITE_LAPSED,
    ),
    "to a personal one": (
        _to_a_personal_one,
        409,
        "personal_organization",
        invitation_routes.PERSONAL_ORG_JOIN_REFUSED,
    ),
}


@pytest.mark.parametrize("door", ["link", "id"])
@pytest.mark.parametrize("why", REFUSALS)
async def test_a_refused_join_says_why_beside_todays_sentence(
    api: httpx.AsyncClient,
    accounts: Accounts,
    invited: Invited,
    monkeypatch: pytest.MonkeyPatch,
    set_platform_payment: Callable[[bool], None],
    why: str,
    door: str,
) -> None:
    case, status, code, sentence = REFUSALS[why]
    invitation = await case(invited, accounts, monkeypatch, set_platform_payment)

    refused = await _answer(api, invited.newcomer, invitation, door, "accept")

    assert (refused.status_code, refused.json()) == (
        status,
        {"detail": sentence, "code": code},
    )


async def test_a_join_from_another_address_or_one_not_proved_says_so(
    api: httpx.AsyncClient, accounts: Accounts, invited: Invited
) -> None:
    unproven, other = await accounts.personal(), await accounts.personal()
    admins = await invited.invitation(
        email=f"{unproven.user_id}@example.com", isAdmin=True
    )

    by_link = await _answer(api, unproven, admins, "link", "accept")
    by_id = await _answer(api, unproven, admins, "id", "accept")
    by_another = await _answer(api, other, admins, "link", "accept")
    # An id proves nothing about who holds it, so it says nothing either.
    by_anothers_id = await _answer(api, other, admins, "id", "accept")

    assert by_link.json() == {
        "detail": invitation_routes.ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL,
        "code": "email_not_proven",
    }
    assert by_id.json() == {
        "detail": invitee_routes.EMAIL_NOT_PROVEN,
        "code": "email_not_proven",
    }
    assert by_another.json() == {
        "detail": OTHER_ADDRESS,
        "code": "sent_to_another_address",
    }
    assert by_anothers_id.status_code == 404
    assert "code" not in by_anothers_id.json()


async def test_one_taken_back_as_it_is_answered_is_no_longer_available(
    api: httpx.AsyncClient, invited: Invited, monkeypatch: pytest.MonkeyPatch
) -> None:
    invitation = await invited.invitation()
    count = invitation_routes.check_membership_count

    async def taken_back_meanwhile(*args: object, **kwargs: object) -> None:
        await count(*args, **kwargs)
        await prisma.orginvitation.update(
            where={"id": invitation.id}, data={"revokedAt": datetime.now(UTC)}
        )

    monkeypatch.setattr(
        invitation_routes, "check_membership_count", taken_back_meanwhile
    )

    refused = await _answer(api, invited.newcomer, invitation, "link", "accept")

    assert (refused.status_code, refused.json()) == (
        409,
        {"detail": NO_LONGER_AVAILABLE, "code": "no_longer_available"},
    )


async def test_a_refused_decline_says_why_too(
    api: httpx.AsyncClient, accounts: Accounts, invited: Invited
) -> None:
    now = datetime.now(UTC)
    told = {}
    for name, changed in {
        "accepted": {"acceptedAt": now},
        "taken back": {"revokedAt": now},
        "run out": {"expiresAt": now - timedelta(days=1)},
    }.items():
        invitation = await invited.invitation(**changed)
        refused = await _answer(api, invited.newcomer, invitation, "link", "decline")
        told[name] = (refused.status_code, refused.json()["code"])
        # One to an address waits at a time, and one run out still does.
        await prisma.orginvitation.delete(where={"id": invitation.id})
    waiting = await invited.invitation()
    other = await accounts.personal()
    refused = await _answer(api, other, waiting, "link", "decline")

    assert told == {
        "accepted": (400, "already_accepted"),
        "taken back": (400, "revoked"),
        "run out": (400, "expired"),
    }
    assert refused.json()["code"] == "sent_to_another_address"


async def test_the_link_of_a_closed_organization_says_so(
    api: httpx.AsyncClient, invited: Invited, monkeypatch: pytest.MonkeyPatch
) -> None:
    invitation = await invited.invitation()
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")

    refused = await api.get(
        f"/api/invitations/{invitation.token}/details",
        headers=invited.newcomer.signed_in(),
    )

    assert (refused.status_code, refused.json()) == (
        403,
        {
            "detail": invitee_routes.ORG_CLOSED_TO_INVITEES,
            "code": "not_open_to_account",
        },
    )


async def test_a_member_without_a_seat_to_give_is_told_the_same_code(
    api: httpx.AsyncClient,
    invited: Invited,
    set_platform_payment: Callable[[bool], None],
) -> None:
    set_platform_payment(True)
    await invited.plan(seats=1)

    refused = await api.post(
        f"/api/orgs/{invited.org_id}/invitations",
        json={"email": "one-more@example.com"},
        headers=invited.owner.headers(invited.org_id, invited.general),
    )

    assert (refused.status_code, refused.json()) == (
        409,
        {"detail": SEATS_TAKEN, "code": "no_free_seat"},
    )


async def test_an_invitation_not_sent_for_another_reason_has_no_code(
    api: httpx.AsyncClient, invited: Invited
) -> None:
    refused = await api.post(
        f"/api/orgs/{invited.org_id}/invitations",
        json={"email": f"{invited.owner.user_id}@example.com"},
        headers=invited.owner.headers(invited.org_id, invited.general),
    )

    assert (refused.status_code, refused.json()) == (
        409,
        {"detail": "This user is already a member"},
    )
    assert InvitationNotSent.model_validate(refused.json()).code is None


async def test_the_list_of_ones_invitations_names_who_sent_each(
    api: httpx.AsyncClient, accounts: Accounts, invited: Invited
) -> None:
    """As the email and its link name them: by name, else by address; nobody once
    their account is gone. Only the account they were sent to gets the list."""
    nameless = await accounts.personal()
    await prisma.user.update(
        where={"id": invited.owner.user_id}, data={"name": "Nicole Owner"}
    )
    other_org, _ = await accounts.team_org(nameless)
    gone_org, _ = await accounts.team_org(nameless)
    named = await invited.invitation()
    by_address = await invited.invitation(
        orgId=other_org, invitedByUserId=nameless.user_id
    )
    by_nobody = await invited.invitation(orgId=gone_org, invitedByUserId="gone")

    listed = await api.get(
        "/api/invitations/pending", headers=invited.newcomer.signed_in()
    )

    assert {row["id"]: row["invited_by"] for row in listed.json()} == {
        named.id: "Nicole Owner",
        by_address.id: f"{nameless.user_id}@example.com",
        by_nobody.id: None,
    }
    for row in (named, by_address, by_nobody):
        assert row.token not in listed.text
        link = await api.get(
            f"/api/invitations/{row.token}/details",
            headers=invited.newcomer.signed_in(),
        )
        [in_list] = [one for one in listed.json() if one["id"] == row.id]
        assert link.json()["invited_by"] == in_list["invited_by"]

    unproven = await accounts.personal()
    await invited.invitation(email=f"{unproven.user_id}@example.com")
    for person in (unproven, invited.owner):
        theirs = await api.get("/api/invitations/pending", headers=person.signed_in())
        assert theirs.json() == []


@pytest.mark.parametrize("door", ["link", "id"])
@pytest.mark.parametrize("sender", ["named", "nameless", "gone"])
async def test_having_joined_one_is_told_who_invited_them(
    api: httpx.AsyncClient, invited: Invited, sender: str, door: str
) -> None:
    owner = invited.owner.user_id
    if sender == "named":
        await prisma.user.update(where={"id": owner}, data={"name": "Nicole Owner"})
    invitation = await invited.invitation(
        **({"invitedByUserId": "gone"} if sender == "gone" else {})
    )

    joined = await _answer(api, invited.newcomer, invitation, door, "accept")

    assert (joined.status_code, joined.json()) == (
        200,
        {
            "orgId": invited.org_id,
            "message": "Invitation accepted",
            "invited_by": {
                "named": "Nicole Owner",
                "nameless": f"{owner}@example.com",
                "gone": None,
            }[sender],
        },
    )


async def test_every_code_is_met_somewhere_here() -> None:
    """A new one comes with the refusal it stands for."""
    met = {code for _, _, code, _ in REFUSALS.values()} | {
        "email_not_proven",
        "sent_to_another_address",
        "no_longer_available",
    }
    assert met == set(get_args(InvitationRefusalCode))


async def _answer(
    api: httpx.AsyncClient,
    person: Account,
    invitation: OrgInvitation,
    door: str,
    answer: str,
) -> httpx.Response:
    named = invitation.token if door == "link" else f"by-id/{invitation.id}"
    return await api.post(
        f"/api/invitations/{named}/{answer}", headers=person.signed_in()
    )
