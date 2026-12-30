"""An organization's spend by team and person, as one reader sees it.

Spend is the ``USAGE`` ledger type: a debit is a ``USAGE`` row with a negative
``amount``, and a reconciliation refund a positive one, which nets it back
down; top-ups and grants are other types. Rows without a team (work at the
organization's home, and legacy personal-org migrations) form their own
bucket, and rows without a person (charges no one started) their own line.

Which rows a reader counts comes from their view (`backend.data.spend_view`):
every charge, or their own and those of the teams they manage.
"""

import asyncio
from collections import defaultdict
from datetime import datetime

from prisma.enums import CreditTransactionType
from prisma.types import OrgCreditTransactionWhereInput
from pydantic import BaseModel, Field

from backend.data.db import prisma
from backend.data.model import SpendViewKind
from backend.data.org_people import NamedTeam, named_teams, person_names
from backend.data.spend_view import SpendView


class PersonSpend(BaseModel):
    user_id: str | None
    name: str | None
    is_you: bool
    total_spent: int
    transaction_count: int


class TeamSpend(BaseModel):
    team_id: str | None
    team_name: str | None
    team_is_private: bool = Field(
        default=False,
        description="Whether the team it names is private, also for a reader who isn't "
        "in it and finds it in no list of teams.",
    )
    # Whether the bucket counts everyone's charges there, or only the reader's.
    includes_everyone: bool
    total_spent: int
    transaction_count: int
    people: list[PersonSpend]


class OrgSpend(BaseModel):
    view: SpendViewKind
    total_spent: int
    transaction_count: int
    teams: list[TeamSpend]


async def get_org_spend(
    view: SpendView,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> OrgSpend:
    """The credits spent in *view*'s organization that *view* covers, by team
    and person, highest spend first. ``total_spent`` is the positive amount
    spent."""
    rows = await prisma.orgcredittransaction.group_by(
        by=["teamId", "initiatedByUserId"],
        where=_spend_where(view, start_time, end_time),
        sum={"amount": True},
        count=True,
    )
    people, teams = await asyncio.gather(
        person_names(
            {row.get("initiatedByUserId") for row in rows}, view.organization_id
        ),
        named_teams({row.get("teamId") for row in rows}, view.organization_id),
    )
    by_team: dict[str | None, list[PersonSpend]] = defaultdict(list)
    for row in rows:
        user_id = row.get("initiatedByUserId")
        by_team[row.get("teamId")].append(
            PersonSpend(
                user_id=user_id,
                name=people.get(user_id or ""),
                is_you=user_id == view.user_id,
                total_spent=-int((row.get("_sum") or {}).get("amount") or 0),
                transaction_count=int((row.get("_count") or {}).get("_all") or 0),
            )
        )
    buckets = [
        _bucket(view, team_id, teams.get(team_id or ""), members)
        for team_id, members in by_team.items()
    ]
    buckets.sort(key=lambda bucket: bucket.total_spent, reverse=True)
    return OrgSpend(
        view=view.kind,
        total_spent=sum(bucket.total_spent for bucket in buckets),
        transaction_count=sum(bucket.transaction_count for bucket in buckets),
        teams=buckets,
    )


def _spend_where(
    view: SpendView, start_time: datetime | None, end_time: datetime | None
) -> OrgCreditTransactionWhereInput:
    where: OrgCreditTransactionWhereInput = {
        "orgId": view.organization_id,
        "type": CreditTransactionType.USAGE,
        "isActive": True,
    }
    if start_time and end_time:
        where["createdAt"] = {"gte": start_time, "lte": end_time}
    elif start_time:
        where["createdAt"] = {"gte": start_time}
    elif end_time:
        where["createdAt"] = {"lte": end_time}
    if not view.every_charge:
        where["OR"] = [
            {"initiatedByUserId": view.user_id},
            {"teamId": {"in": view.team_ids}},
        ]
    return where


def _bucket(
    view: SpendView,
    team_id: str | None,
    team: NamedTeam | None,
    people: list[PersonSpend],
) -> TeamSpend:
    people.sort(key=lambda person: person.total_spent, reverse=True)
    return TeamSpend(
        team_id=team_id,
        team_name=team.name if team else None,
        team_is_private=team is not None and team.is_private,
        includes_everyone=view.every_charge
        or (team_id is not None and team_id in view.team_ids),
        total_spent=sum(person.total_spent for person in people),
        transaction_count=sum(person.transaction_count for person in people),
        people=people,
    )
