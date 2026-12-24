"""Seed the accounts that ``org_gate_answers_record.py`` records, into the
database in ``DATABASE_URL``, and write their ids to a file.

- ``orgs_off_paid``: a personal organization only, on a paid plan.
- ``orgs_off_unpaid``: a personal organization only, on no plan, so the
  paywall refuses it while ``ENABLE_PLATFORM_PAYMENT`` is on.
- ``flag_on``: like ``orgs_off_paid``; the recorder answers
  ``SHOW_ORG_SETTINGS`` on for it, as PostHog would.
- ``granted``: an admin's grant, and a team organization it made, which the
  grant switched on.
- ``team_member``: a plain member of a team organization whose owner holds no
  grant, with an invitation pending to another such organization.

Run on the newer of the two trees being compared, which has the grant tables:

    python -m scripts.org_gate_answers_seed seed.json
"""

import asyncio
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from prisma.models import OrgInvitation, Team, User

from backend.api.features.orgs.db import (
    add_org_member,
    create_org,
    get_user_default_team,
)
from backend.data import db
from backend.data.org_access import grant_org_access
from backend.data.user import get_or_create_user, mark_signup_reported
from scripts.org_gate_answers import Seed, SeededAccount


def main() -> None:
    seed = asyncio.run(_seed())
    Path(sys.argv[1]).write_text(seed.model_dump_json(indent=1))


async def _seed() -> Seed:
    await db.connect()
    try:
        return Seed(
            accounts=[
                await _account("orgs_off_paid", paid=True),
                await _account("orgs_off_unpaid", paid=False),
                (await _account("flag_on", paid=True)).model_copy(
                    update={"flag_on": True}
                ),
                await _granted_owner(),
                await _team_member(),
            ]
        )
    finally:
        await db.disconnect()


async def _granted_owner() -> SeededAccount:
    account = await _account("granted", paid=True)
    await grant_org_access(account.user_id, account.user_id, "Route answers")
    org_id, team_id = await _team_org(account.user_id, "Granted")
    return account.model_copy(
        update={"team_org_id": org_id, "team_org_team_id": team_id}
    )


async def _team_member() -> SeededAccount:
    owner = await _account("team_owner", paid=True)
    account = await _account("team_member", paid=True)
    org_id, team_id = await _team_org(owner.user_id, "Member's")
    await add_org_member(org_id, account.user_id)
    other_org_id, _ = await _team_org(owner.user_id, "Inviting")
    invitation = await OrgInvitation.prisma().create(
        data={
            "orgId": other_org_id,
            "email": account.email,
            "invitedByUserId": owner.user_id,
            "teamIds": [],
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
        }
    )
    return account.model_copy(
        update={
            "team_org_id": org_id,
            "team_org_team_id": team_id,
            "invitation_token": invitation.token,
            "invitation_id": invitation.id,
        }
    )


async def _account(label: str, paid: bool) -> SeededAccount:
    suffix = uuid.uuid4().hex[:8]
    email = f"route-answers-{label.replace('_', '-')}-{suffix}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": label}
    )
    await mark_signup_reported(user.id)
    if paid:
        await User.prisma().update(
            where={"id": user.id}, data={"subscriptionTier": "PRO"}
        )
    org_id, team_id = await get_user_default_team(user.id)
    if org_id is None or team_id is None:
        raise RuntimeError(f"{label} has no personal organization")
    return SeededAccount(
        label=label,
        user_id=user.id,
        email=email,
        personal_org_id=org_id,
        personal_team_id=team_id,
    )


async def _team_org(owner_id: str, name: str) -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:8]
    org = await create_org(f"{name} {suffix}", f"route-answers-{suffix}", owner_id)
    team = await Team.prisma().find_first(where={"orgId": org.id, "isDefault": True})
    if team is None:
        raise RuntimeError(f"{org.id} has no default team")
    return org.id, team.id


if __name__ == "__main__":
    main()
