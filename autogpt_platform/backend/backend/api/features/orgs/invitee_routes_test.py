"""The invitee's routes: an invitation's details through its link, and
accepting or declining from their own list by id."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs import invitation_routes, invitee_routes
from backend.api.features.orgs.invitee_routes import (
    EMAIL_NOT_PROVEN,
    ORG_CLOSED_TO_INVITEES,
)
from backend.api.features.orgs.model import InvitationAcceptResponse
from backend.api.utils.exceptions import add_exception_handlers

NOW = datetime.now(timezone.utc)
INVITED = "sam@example.com"


@pytest.mark.parametrize(
    "refusal",
    [EMAIL_NOT_PROVEN, invitation_routes.ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL],
)
def test_a_refusal_for_an_unproven_address_starts_as_the_web_app_reads_it(refusal):
    """The web app offers to verify the address by how these start:
    ``VERIFY_EMAIL_REFUSAL`` in ``services/org-team/invitation-refusal.ts``."""
    assert refusal.startswith("Verify your email address")


def _invitation(**overrides):
    invitation = MagicMock()
    invitation.id = "inv-1"
    invitation.token = "tok-1"
    invitation.email = INVITED
    invitation.orgId = "org-1"
    invitation.invitedByUserId = "user-owner"
    invitation.isAdmin = True
    invitation.isBillingManager = False
    invitation.acceptedAt = None
    invitation.revokedAt = None
    invitation.expiresAt = NOW + timedelta(days=3)
    invitation.Org = MagicMock(deletedAt=None)
    invitation.Org.name = "Acme Inc"
    for key, value in overrides.items():
        setattr(invitation, key, value)
    return invitation


def _person(email: str, name: str | None = None):
    person = MagicMock(email=email)
    person.name = name
    return person


@pytest.fixture
def db(mocker, test_user_id):
    prisma = MagicMock()
    prisma.orginvitation.find_unique = AsyncMock(return_value=_invitation())
    prisma.orgmember.find_unique = AsyncMock(return_value=None)
    people = {
        test_user_id: _person("Sam@Example.com"),
        "user-owner": _person("jane@acme.test", "Jane Doe"),
    }
    prisma.user.find_unique = AsyncMock(
        side_effect=lambda where: people.get(where["id"])
    )
    prisma.people = people
    mocker.patch.object(invitee_routes, "prisma", prisma)
    return prisma


@pytest.fixture
def client(mock_jwt_user):
    app = fastapi.FastAPI()
    app.include_router(invitee_routes.router, prefix="/invitations")
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    add_exception_handlers(app)
    return fastapi.testclient.TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def org_gate(mocker):
    return mocker.patch.object(
        invitee_routes, "org_collaboration_enabled", AsyncMock(return_value=True)
    )


class TestDetails:
    def test_the_invitee_sees_who_invited_them_to_what(
        self, db, client, org_gate, test_user_id
    ):
        response = client.get("/invitations/tok-1/details")

        # A "no" cached before the invitation was sent must not close it.
        org_gate.assert_awaited_once_with(test_user_id, recheck_refusal=True)
        assert response.status_code == 200
        assert response.json() == {
            "org_id": "org-1",
            "org_name": "Acme Inc",
            "invited_by": "Jane Doe",
            "email": INVITED,
            "email_matches": True,
            "status": "pending",
            "is_member": False,
            "is_admin": True,
            "is_billing_manager": False,
            "expires_at": response.json()["expires_at"],
        }

    def test_another_account_sees_only_the_org_and_the_address_partly(
        self, db, client, org_gate, test_user_id
    ):
        db.people[test_user_id] = _person("bob@other.test")

        body = client.get("/invitations/tok-1/details").json()

        assert body == {
            "org_id": None,
            "org_name": "Acme Inc",
            "invited_by": None,
            "email": "s•••@example.com",
            "email_matches": False,
            "status": None,
            "is_member": False,
            "is_admin": None,
            "is_billing_manager": None,
            "expires_at": None,
        }
        org_gate.assert_not_awaited()

    def test_another_account_already_a_member_can_open_the_org(
        self, db, client, org_gate, test_user_id
    ):
        db.people[test_user_id] = _person("bob@other.test")
        db.orgmember.find_unique = AsyncMock(return_value=MagicMock(status="ACTIVE"))

        body = client.get("/invitations/tok-1/details").json()

        assert (body["org_id"], body["is_member"], body["is_admin"]) == (
            "org-1",
            True,
            None,
        )

    @pytest.mark.parametrize(
        "change, status",
        [
            ({"acceptedAt": NOW}, "accepted"),
            ({"revokedAt": NOW}, "revoked"),
            ({"expiresAt": NOW - timedelta(minutes=1)}, "expired"),
        ],
    )
    def test_a_used_or_lapsed_invitation_says_which(
        self, db, client, org_gate, change, status
    ):
        db.orginvitation.find_unique = AsyncMock(return_value=_invitation(**change))
        # Only a pending invitation asks whether the org takes members, so an
        # org closed since still tells the invitee what became of their link.
        org_gate.return_value = False

        response = client.get("/invitations/tok-1/details")

        assert (response.status_code, response.json()["status"]) == (200, status)
        org_gate.assert_not_awaited()

    def test_a_member_is_told_they_already_belong(self, db, client, org_gate):
        db.orgmember.find_unique = AsyncMock(return_value=MagicMock(status="ACTIVE"))
        db.orginvitation.find_unique = AsyncMock(
            return_value=_invitation(acceptedAt=NOW)
        )

        body = client.get("/invitations/tok-1/details").json()

        assert (body["status"], body["is_member"]) == ("accepted", True)

    @pytest.mark.parametrize(
        "invitation",
        [None, _invitation(Org=MagicMock(deletedAt=NOW))],
        ids=["unknown token", "deleted org"],
    )
    def test_an_unknown_link_is_not_found(self, db, client, org_gate, invitation):
        db.orginvitation.find_unique = AsyncMock(return_value=invitation)

        assert client.get("/invitations/tok-1/details").status_code == 404

    def test_an_org_that_takes_no_members_says_so_to_its_invitee(
        self, db, client, org_gate
    ):
        org_gate.return_value = False

        response = client.get("/invitations/tok-1/details")

        assert response.status_code == 403
        assert response.json()["detail"] == ORG_CLOSED_TO_INVITEES

    @pytest.mark.parametrize(
        "viewer, invited_by",
        [("Sam@Example.com", "jane@acme.test"), ("bob@other.test", None)],
        ids=["the invitee", "another account"],
    )
    def test_an_inviter_without_a_name_is_shown_by_address_to_the_invitee_only(
        self, db, client, org_gate, test_user_id, viewer, invited_by
    ):
        db.people["user-owner"] = _person("jane@acme.test")
        db.people[test_user_id] = _person(viewer)

        assert client.get("/invitations/tok-1/details").json()["invited_by"] == (
            invited_by
        )

    def test_an_inviter_whose_account_is_gone_is_left_unnamed(
        self, db, client, org_gate
    ):
        del db.people["user-owner"]

        assert client.get("/invitations/tok-1/details").json()["invited_by"] is None


class TestByID:
    @pytest.fixture(autouse=True)
    def edges(self, mocker):
        self.org_gate = mocker.patch.object(
            invitation_routes, "org_collaboration_enabled", AsyncMock(return_value=True)
        )
        self.proven = mocker.patch.object(
            invitee_routes,
            "has_proven_email",
            AsyncMock(return_value=True),
        )
        self.join = mocker.patch.object(
            invitee_routes,
            "join_from_invitation",
            AsyncMock(
                return_value=InvitationAcceptResponse(
                    orgId="org-1", message="Invitation accepted"
                )
            ),
        )
        self.decline = mocker.patch.object(
            invitee_routes, "decline_loaded_invitation", AsyncMock()
        )

    def test_the_invitee_accepts_from_their_list(self, db, client, test_user_id):
        response = client.post("/invitations/by-id/inv-1/accept")

        assert response.status_code == 200
        assert response.json() == {
            "orgId": "org-1",
            "message": "Invitation accepted",
            "invited_by": None,
        }
        invitation, user_id = self.join.await_args.args
        assert (invitation.id, user_id) == ("inv-1", test_user_id)
        self.org_gate.assert_awaited_once_with(test_user_id, recheck_refusal=True)

    def test_the_invitee_declines_from_their_list(self, db, client, test_user_id):
        response = client.post("/invitations/by-id/inv-1/decline")

        assert response.status_code == 204
        invitation, user_id = self.decline.await_args.args
        assert (invitation.id, user_id) == ("inv-1", test_user_id)

    @pytest.mark.parametrize("action", ["accept", "decline"])
    def test_someone_elses_invitation_is_not_found(
        self, db, client, test_user_id, action
    ):
        db.people[test_user_id] = _person("bob@other.test")

        response = client.post(f"/invitations/by-id/inv-1/{action}")

        assert response.status_code == 404
        self.join.assert_not_awaited()
        self.decline.assert_not_awaited()

    @pytest.mark.parametrize("action", ["accept", "decline"])
    def test_an_unknown_id_is_not_found(self, db, client, action):
        db.orginvitation.find_unique = AsyncMock(return_value=None)

        assert client.post(f"/invitations/by-id/inv-9/{action}").status_code == 404

    @pytest.mark.parametrize("action", ["accept", "decline"])
    def test_an_unproven_address_must_use_the_link(self, db, client, action):
        """Without the link's token, only an address the account proved is its
        own may answer: anyone can sign up with an address."""
        self.proven.return_value = False

        response = client.post(f"/invitations/by-id/inv-1/{action}")

        assert response.status_code == 403
        detail = response.json()["detail"]
        assert detail == EMAIL_NOT_PROVEN
        # Where the address can't be verified, it says the way round too.
        assert "open the invitation's link" in detail
        assert "invite you as a member and then give you the role" in detail
        self.join.assert_not_awaited()
        self.decline.assert_not_awaited()


EXPIRY = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


class _AtExpiry(datetime):
    """The clock stopped at the invitation's last instant."""

    @classmethod
    def now(cls, tz=None):
        return EXPIRY


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["accept", "decline"])
async def test_an_answer_at_the_invitations_last_instant_is_told_it_expired(
    mocker, test_user_id, answer
):
    """Its last instant counts as run out everywhere, as it does for the
    queries that keep only ``expiresAt > now``: the answer is refused as
    expired before anything is written."""
    mocker.patch.object(invitation_routes, "datetime", _AtExpiry)
    prisma = MagicMock()
    prisma.user.find_unique = AsyncMock(return_value=_person(INVITED))
    prisma.orginvitation.update_many = AsyncMock(
        side_effect=AssertionError("wrote to the invitation")
    )
    mocker.patch.object(invitation_routes, "prisma", prisma)
    joining = mocker.patch.object(
        invitation_routes,
        "transaction",
        MagicMock(side_effect=AssertionError("began joining")),
    )
    run_out = _invitation(expiresAt=EXPIRY)

    with pytest.raises(fastapi.HTTPException) as refused:
        if answer == "accept":
            await invitation_routes.join_from_invitation(run_out, test_user_id)
        else:
            await invitation_routes.decline_loaded_invitation(run_out, test_user_id)

    assert (refused.value.status_code, refused.value.detail) == (
        400,
        "Invitation has expired",
    )
    joining.assert_not_called()
    prisma.orginvitation.update_many.assert_not_awaited()
