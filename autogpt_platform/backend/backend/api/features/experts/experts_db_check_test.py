"""How a turn's expert check reads: no database, so none of experts_db_test's
seeding or cleanup.

An expert works in the organization and team saved on its row, so the check
reads the row and then checks its owner's live access there; there is no read
of the owner's personal scope to run beside the row's.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import prisma.models
import pytest

from backend.api.features.experts import experts_db
from backend.util.exceptions import ExpertPrivateTenancyNotFoundError


def _rows(row: SimpleNamespace | None) -> SimpleNamespace:
    return SimpleNamespace(find_first=AsyncMock(return_value=row))


@pytest.mark.asyncio(loop_scope="session")
async def test_check_private_expert_works_in_the_scope_saved_on_the_hire():
    row = SimpleNamespace(id="expert-1", organizationId="org-1", teamId="team-1")
    access = AsyncMock(return_value=True)
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=_rows(row)),
        patch.object(experts_db, "has_live_resource_access", new=access),
        patch.object(experts_db, "_to_model", return_value=row),
        patch.object(experts_db, "CheckedExpert", side_effect=SimpleNamespace),
    ):
        check = await experts_db.check_private_expert("owner-1", "expert-1")

    assert check.expert is row
    assert (check.organization_id, check.team_id) == ("org-1", "team-1")
    access.assert_awaited_once_with("owner-1", "org-1", "team-1", "execute")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_missing_hire_is_the_error_and_no_scope_is_checked():
    access = AsyncMock(return_value=True)
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=_rows(None)),
        patch.object(experts_db, "has_live_resource_access", new=access),
        pytest.raises(experts_db.ExpertNotFoundError),
    ):
        await experts_db.check_private_expert("owner-1", "expert-1")

    access.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "organization_id, has_access",
    [("org-1", False), (None, True)],
    ids=["access-ended", "no-organization"],
)
async def test_a_hire_its_owner_cannot_act_in_is_refused(
    organization_id: str | None, has_access: bool
):
    row = SimpleNamespace(id="expert-1", organizationId=organization_id, teamId=None)
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=_rows(row)),
        patch.object(
            experts_db,
            "has_live_resource_access",
            new=AsyncMock(return_value=has_access),
        ),
        pytest.raises(ExpertPrivateTenancyNotFoundError),
    ):
        await experts_db.check_private_expert("owner-1", "expert-1")
