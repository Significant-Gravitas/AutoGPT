"""The two forms of the expert access rule, the check on a row and the filter,
answer alike, and refuse everything but a person's own PRIVATE hire."""

import itertools

import pytest
from prisma.enums import ResourceVisibility
from prisma.models import Expert

from backend.data.expert_access import (
    ExpertAccess,
    expert_access,
    owned_rows_where,
    owner_access_where,
)

ROWS = list(
    itertools.product(("me", "someone else", None), (False, True), ResourceVisibility)
)


@pytest.mark.parametrize("owner, template, visibility", ROWS)
def test_only_a_persons_own_private_hire_is_theirs(
    owner: str | None, template: bool, visibility: ResourceVisibility
):
    row = {"ownerUserId": owner, "isTemplate": template, "visibility": visibility}
    theirs = row == {
        "ownerUserId": "me",
        "isTemplate": False,
        "visibility": ResourceVisibility.PRIVATE,
    }

    access = expert_access("me", Expert.model_construct(**row))

    assert access is (ExpertAccess.OWNER if theirs else None)
    assert (owner_access_where("me").items() <= row.items()) is theirs


def test_a_persons_rows_are_found_whatever_their_visibility():
    assert owned_rows_where("me") == {"ownerUserId": "me"}
