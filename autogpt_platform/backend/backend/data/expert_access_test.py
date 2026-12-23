"""The forms of the expert access rule, the check on a row and the filters,
answer alike, and refuse everything but a person's own PRIVATE hire and a team's
own expert, to someone with a standing in that team."""

import itertools
from typing import Any

import pytest
from prisma.enums import OwnerType, ResourceVisibility
from prisma.models import Expert

from backend.data.expert_access import (
    ExpertAccess,
    TeamExpertStanding,
    expert_access,
    owned_rows_where,
    owner_access_where,
    team_experts_where,
)

ROWS = list(
    itertools.product(
        OwnerType, ("me", "someone else", None), (False, True), ResourceVisibility
    )
)
STANDING = TeamExpertStanding(
    organization_id="org",
    team_id="squad",
    access=ExpertAccess.TEAM_MEMBER,
    may_manage=False,
    may_stop=False,
)


@pytest.mark.parametrize("owner_type, owner, template, visibility", ROWS)
def test_only_a_persons_own_private_hire_is_theirs(
    owner_type: OwnerType,
    owner: str | None,
    template: bool,
    visibility: ResourceVisibility,
):
    row = {
        "ownerType": owner_type,
        "ownerUserId": owner,
        "isTemplate": template,
        "visibility": visibility,
    }
    theirs = row == {
        "ownerType": OwnerType.USER,
        "ownerUserId": "me",
        "isTemplate": False,
        "visibility": ResourceVisibility.PRIVATE,
    }

    access = expert_access("me", Expert.model_construct(**row))

    assert access is (ExpertAccess.OWNER if theirs else None)
    assert (owner_access_where("me").items() <= row.items()) is theirs


@pytest.mark.parametrize("team", ["squad", "other", None])
@pytest.mark.parametrize("owner_type, owner, template, visibility", ROWS)
def test_only_a_teams_own_expert_is_reached_by_a_standing_in_it(
    owner_type: OwnerType,
    owner: str | None,
    template: bool,
    visibility: ResourceVisibility,
    team: str | None,
):
    row = {
        "ownerType": owner_type,
        "ownerUserId": owner,
        "organizationId": "org",
        "teamId": team,
        "isTemplate": template,
        "visibility": visibility,
    }
    teams = row == {
        "ownerType": OwnerType.TEAM,
        "ownerUserId": None,
        "organizationId": "org",
        "teamId": "squad",
        "isTemplate": False,
        "visibility": ResourceVisibility.TEAM,
    }

    access = expert_access("me", Expert.model_construct(**row), STANDING)

    own = owner_access_where("me").items() <= row.items()
    assert access is (
        ExpertAccess.OWNER if own else ExpertAccess.TEAM_MEMBER if teams else None
    )
    assert (team_experts_where(STANDING).items() <= row.items()) is teams


def test_a_persons_rows_are_found_whatever_their_visibility():
    assert owned_rows_where("me") == {"ownerUserId": "me"}


@pytest.mark.parametrize("own", [owned_rows_where, owner_access_where])
def test_nobodys_own_rows_are_not_the_teams(own: Any):
    """A team's rows have no owner, so "no person" would find them."""
    with pytest.raises(ValueError):
        own(None)
