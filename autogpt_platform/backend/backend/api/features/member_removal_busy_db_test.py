"""A removal whose last step, or whose undo, meets a busy organization asks
again until it isn't (`member_removal._until_not_busy`). The member's part is
cleared and committed by then, so a single refusal would leave the membership
suspended, and a removal starts only from an active one.

Lives outside ``orgs/``, whose conftest stubs out the ``server`` fixture these
tests need for Postgres."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Coroutine
from datetime import timedelta
from typing import Any, Literal, LiteralString
from unittest.mock import AsyncMock

import prisma.models
import pytest
import pytest_asyncio
from prisma import Prisma

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal, team_db
from backend.data import tenancy
from backend.data.db import prisma as db_client
from backend.data.user import get_or_create_user
from backend.util.exceptions import REMOVAL_UNFINISHED_MESSAGE, OrganizationBusyError

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]

Removal = Literal["organization", "team"]


@pytest_asyncio.fixture(loop_scope="session")
async def people() -> AsyncIterator[list[str]]:
    """Ids of the people a test makes; they and every organization they belong
    to go after it."""
    made: list[str] = []
    try:
        yield made
    finally:
        await prisma.models.Organization.prisma().delete_many(
            where={"Members": {"some": {"userId": {"in": made}}}}
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made}})


async def _person(people: list[str]) -> str:
    """Someone with an organization of their own, so leaving another doesn't
    lock them out."""
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"busy-removal-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Busy Removal",
        }
    )
    people.append(user.id)
    return user.id


async def _shared_organization(people: list[str]) -> tuple[str, str, str, str]:
    """An organization its owner shares with a member, and a team of the
    owner's the member is in: (organization, team, owner, member)."""
    owner, member = await _person(people), await _person(people)
    org = await orgs_db.create_org(
        "Busy Removal", f"busy-removal-{uuid.uuid4().hex[:12]}", owner
    )
    await orgs_db.add_org_member(org.id, member)
    team = await team_db.create_team(org.id, "Squad", owner)
    await team_db.add_team_member(team.id, member, org.id)
    return org.id, team.id, owner, member


class _HeldScope:
    """A request holding an organization's scope, shared, on a connection of
    its own, from when it starts until it is let go."""

    def __init__(self, organization_id: str) -> None:
        self._key = f"tenancy:org:{organization_id}"
        self._holding = asyncio.Event()
        self._let_go = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def start(self, *_args: Any, **_kwargs: Any) -> None:
        """Stands in for clearing the member's part, which the removal has
        committed when it returns: the steps after it meet the held scope."""
        self._task = asyncio.create_task(self._hold())
        await self._holding.wait()

    async def _hold(self) -> None:
        async with db_client.tx(timeout=timedelta(seconds=60)) as tx:
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))",
                self._key,
            )
            self._holding.set()
            await self._let_go.wait()

    async def let_go(self) -> None:
        self._let_go.set()
        if self._task is not None:
            await self._task


class _Refusals:
    """The busy refusals of the changes' lock statements
    (`tenancy._take_a_changes_locks`), counted as they happen."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        self.first = asyncio.Event()
        counted = tenancy._take_a_changes_locks

        async def counting(
            client: Prisma, lock: LiteralString, keys: list[str]
        ) -> None:
            try:
                await counted(client, lock, keys)
            except OrganizationBusyError:
                self.count += 1
                self.first.set()
                raise

        monkeypatch.setattr(tenancy, "_take_a_changes_locks", counting)


def _removal(
    removal: Removal, org: str, team: str, owner: str, member: str
) -> Coroutine[Any, Any, None]:
    if removal == "organization":
        return member_removal.remove_org_member(org, member, requesting_user_id=owner)
    return member_removal.remove_team_member(
        team, member, org_id=org, requesting_user_id=owner
    )


async def _membership(removal: Removal, org: str, team: str, member: str) -> object:
    """The membership's status, or None once it is gone."""
    if removal == "organization":
        row = await prisma.models.OrgMember.prisma().find_unique(
            where={"orgId_userId": {"orgId": org, "userId": member}}
        )
    else:
        row = await prisma.models.TeamMember.prisma().find_unique(
            where={"teamId_userId": {"teamId": team, "userId": member}}
        )
    return None if row is None else row.status


async def _remove_while_held(
    removal: Removal,
    people: list[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    schedules_left: bool,
    held_to_the_end: bool = False,
) -> tuple[str, str, str, BaseException | None, int]:
    """Remove the member while a request holds the organization's scope from
    the moment their part is cleared until the first busy refusal after it,
    or, *held_to_the_end*, until the removal has ended. Returns the
    organization, the team, the member, what the removal raised, and how
    many refusals there were."""
    # Short, so each refusal comes quickly; a refusal releases the holder.
    monkeypatch.setattr(tenancy, "CHANGE_LOCK_TIMEOUT", timedelta(seconds=1))
    org, team, owner, member = await _shared_organization(people)
    refusals = _Refusals(monkeypatch)
    held = _HeldScope(org)
    monkeypatch.setattr(member_removal, "_clear_their_part", held.start)
    monkeypatch.setattr(
        orgs_db,
        "assert_no_owned_schedules",
        AsyncMock(
            side_effect=ValueError("They own schedules") if schedules_left else None
        ),
    )

    removing = asyncio.create_task(_removal(removal, org, team, owner, member))
    try:
        async with asyncio.timeout(30):
            if not held_to_the_end:
                await refusals.first.wait()
                await held.let_go()
            raised = (await asyncio.gather(removing, return_exceptions=True))[0]
    finally:
        await held.let_go()
        removing.cancel()
        await asyncio.gather(removing, return_exceptions=True)
    return org, team, member, raised, refusals.count


@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_a_removal_whose_last_step_meets_a_busy_organization_still_ends_it(
    removal: Removal, people: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The member's part is cleared; then a request holds the organization's
    scope past the bound. The step that ends the membership is refused, asks
    again, and ends it once the request lets go."""
    org, team, member, raised, refusals = await _remove_while_held(
        removal, people, monkeypatch, schedules_left=False
    )

    assert (raised, refusals >= 1, await _membership(removal, org, team, member)) == (
        None,
        True,
        None,
    )


@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_a_failed_removal_whose_undo_meets_a_busy_organization_still_undoes(
    removal: Removal, people: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The member's part is cleared, then the removal fails; a request holds
    the organization's scope past the bound. The step that gives the
    membership back is refused, asks again, and gives it back once the
    request lets go: the removal answers with its own failure."""
    org, team, member, raised, refusals = await _remove_while_held(
        removal, people, monkeypatch, schedules_left=True
    )

    assert (
        repr(raised),
        refusals >= 1,
        await _membership(removal, org, team, member),
    ) == (repr(ValueError("They own schedules")), True, "ACTIVE")


@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_a_failed_removal_whose_undo_stays_busy_is_left_unfinished(
    removal: Removal, people: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The member's part is cleared, then the removal fails; a request holds
    the organization's scope for as long as the undo may ask again. The undo
    gives up: the membership is left suspended, and the removal answers that
    it didn't finish, sending the person to support, since asking again
    can't finish a removal from a suspended membership."""
    monkeypatch.setattr(member_removal, "FINISHING_BUSY_LIMIT", timedelta(seconds=2))
    org, team, member, raised, refusals = await _remove_while_held(
        removal, people, monkeypatch, schedules_left=True, held_to_the_end=True
    )

    assert (
        type(raised).__name__,
        str(raised),
        refusals >= 1,
        await _membership(removal, org, team, member),
    ) == ("RemovalUnfinishedError", REMOVAL_UNFINISHED_MESSAGE, True, "SUSPENDED")
