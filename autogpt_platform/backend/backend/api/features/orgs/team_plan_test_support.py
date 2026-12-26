"""What the end-to-end tests of team organizations' plans share: accounts with
a plan of their own, their personal organizations, and team organizations they
are active members of, with or without a plan, all made as the app makes them
(``create_personal_org``, ``create_org``) in the test database."""

import uuid
from datetime import datetime, timedelta, timezone

from prisma.enums import OrgMemberStatus, SubscriptionTier
from pydantic import BaseModel

from backend.api.features.orgs.db import create_org
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org


class Account(BaseModel):
    user_id: str
    email: str
    personal_org_id: str

    def payload(self) -> dict[str, str]:
        """The signed-in user's token, as ``get_jwt_payload`` gives it."""
        return {"sub": self.user_id, "role": "user", "email": self.email}


class Plan(BaseModel):
    """A team organization's plan: its tier, and whether it has ended."""

    tier: str
    ended: bool = False


async def make_account(label: str, own_tier: str) -> Account:
    """An account on *own_tier* (its own plan) with its personal organization."""
    user_id = str(uuid.uuid4())
    email = f"{label}-{user_id[:8]}@example.com"
    await prisma.user.create(
        data={
            "id": user_id,
            "email": email,
            "subscriptionTier": SubscriptionTier(own_tier),
        }
    )
    org = await create_personal_org(user_id, f"{label}-{user_id[:8]}", label)
    return Account(user_id=user_id, email=email, personal_org_id=org.id)


async def make_team_org(
    owner: Account, plan: Plan | None, *members: Account
) -> tuple[str, str]:
    """A team organization *owner* made, with *members* active in it and its
    default team, and *plan* as its plan. Its id and its default team's."""
    suffix = uuid.uuid4().hex[:8]
    org = await create_org(f"Team {suffix}", f"team-plans-{suffix}", owner.user_id)
    team = await prisma.team.find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    for member in members:
        await prisma.orgmember.create(
            data={
                "orgId": org.id,
                "userId": member.user_id,
                "status": OrgMemberStatus.ACTIVE,
            }
        )
        await prisma.teammember.create(
            data={
                "teamId": team.id,
                "userId": member.user_id,
                "status": OrgMemberStatus.ACTIVE,
            }
        )
    if plan is not None:
        await set_plan(org.id, plan)
    return org.id, team.id


async def set_plan(org_id: str, plan: Plan) -> None:
    """*plan* as the organization's plan row, as staff set one."""
    ends_at = datetime.now(timezone.utc) - timedelta(days=1) if plan.ended else None
    await prisma.organizationsubscription.upsert(
        where={"organizationId": org_id},
        data={
            "create": {
                "organizationId": org_id,
                "planTier": plan.tier,
                "status": "active",
                "seats": 5,
                "endsAt": ends_at,
            },
            "update": {
                "planTier": plan.tier,
                "status": "active",
                "seats": 5,
                "endsAt": ends_at,
            },
        },
    )


async def clean_up(accounts: list[Account]) -> None:
    """The accounts and every organization any of them belongs to."""
    users = [account.user_id for account in accounts]
    memberships = await prisma.orgmember.find_many(where={"userId": {"in": users}})
    orgs = sorted({membership.orgId for membership in memberships})
    await prisma.chatsession.delete_many(where={"userId": {"in": users}})
    await prisma.user.delete_many(where={"id": {"in": users}})
    await prisma.organization.delete_many(where={"id": {"in": orgs}})
