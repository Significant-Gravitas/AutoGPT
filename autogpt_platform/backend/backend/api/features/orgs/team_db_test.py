"""Tests for workspace member guards in team_db:

- #15259: leave/demote must not leave a workspace without an admin.
- #15264: adding an existing member is a 409 ConflictError, not a 500.
- #15265: updating a non-member is a 404 NotFoundError, not StopIteration.

Like the other org tests these run without a database: ``prisma`` (and the
transaction it hands out) is replaced by a small in-memory store that
implements the TeamMember queries team_db uses, so the real guard logic runs
against real-looking rows. The live tenancy locks and the owned-resource checks
around a removal are stubbed here; the locking and the concurrent cases are
covered against Postgres in ``backend/api/features/team_membership_db_test.py``.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from prisma.errors import UniqueViolationError

from backend.api.features.orgs import member_removal, team_db
from backend.util.exceptions import ConflictError, NotFoundError

WS = "ws-1"
ORG = "org-1"


class _TeamMembers:
    def __init__(self):
        self.rows: dict[tuple[str, str], SimpleNamespace] = {}

    def add(self, user_id, *, is_admin=False, status="ACTIVE"):
        self.rows[(WS, user_id)] = SimpleNamespace(
            id=f"tm-{user_id}",
            teamId=WS,
            userId=user_id,
            isAdmin=is_admin,
            isBillingManager=False,
            status=status,
            joinedAt=datetime(2026, 1, 1, tzinfo=timezone.utc),
            invitedByUserId=None,
            User=SimpleNamespace(email=f"{user_id}@example.com", name=user_id),
        )

    @staticmethod
    def _key(where):
        k = where["teamId_userId"]
        return (k["teamId"], k["userId"])

    @staticmethod
    def _matches(row, where):
        return all(getattr(row, f) == v for f, v in where.items())

    async def find_unique(self, where, include=None):
        return self.rows.get(self._key(where))

    async def find_many(self, where, include=None):
        return [r for r in self.rows.values() if self._matches(r, where)]

    async def count(self, where):
        return len(await self.find_many(where))

    async def create(self, data, include=None):
        if (data["teamId"], data["userId"]) in self.rows:
            raise UniqueViolationError(
                {"user_facing_error": {"message": "Unique constraint failed"}}
            )
        self.add(data["userId"], is_admin=data.get("isAdmin", False))
        return self.rows[(data["teamId"], data["userId"])]

    async def update(self, where, data, include=None):
        row = self.rows.get(self._key(where))
        if row is None:
            return None  # prisma-client-py returns None for a missing row
        for field, value in data.items():
            setattr(row, field, value)
        return row

    async def delete(self, where):
        return self.rows.pop(self._key(where), None)

    async def delete_many(self, where):
        doomed = [k for k, r in self.rows.items() if self._matches(r, where)]
        for k in doomed:
            del self.rows[k]
        return len(doomed)

    async def update_many(self, where, data):
        rows = [r for r in self.rows.values() if self._matches(r, where)]
        for row in rows:
            for field, value in data.items():
                setattr(row, field, value)
        return len(rows)


class _Store:
    def __init__(self):
        self.teammember = _TeamMembers()
        self.team = SimpleNamespace(find_unique=self._find_team)
        self.orgmember = SimpleNamespace(find_unique=self._find_org_member)
        self.organization = SimpleNamespace(find_first=self._find_org)
        self.teaminvite = SimpleNamespace(update_many=self._no_invites)
        # What ran, in order: "lock" for each live tenancy lock, "count" for
        # each admin count.
        self.events: list[str] = []
        self.apikey = SimpleNamespace(update_many=self._revoke_keys)
        self.locked: list[str] = []
        self.revoked_keys: list[dict] = []

    async def _revoke_keys(self, where, data):
        self.revoked_keys.append(where)
        return 0

    def tx(self, timeout=None):
        @asynccontextmanager
        async def transaction():
            yield self

        return transaction()

    async def _find_team(self, where):
        return SimpleNamespace(id=WS, orgId=ORG, isDefault=False, archivedAt=None)

    async def _find_org_member(self, where):
        return SimpleNamespace(
            orgId=ORG, userId=where["orgId_userId"]["userId"], status="ACTIVE"
        )

    async def _find_org(self, where):
        return SimpleNamespace(id=ORG, deletedAt=None)

    async def _no_invites(self, where, data):
        return 0


@pytest.fixture
def store():
    fake = _Store()
    count = fake.teammember.count

    async def counted(where):
        fake.events.append("count")
        return await count(where)

    fake.teammember.count = counted

    async def lock(*_args, **_kwargs):
        fake.events.append("lock")
        return SimpleNamespace()

    locks = {
        name: AsyncMock(side_effect=lock)
        for name in (
            "_lock_team_manager",
            "_lock_team",
            "lock_live_org_permission_scope",
            "lock_live_org_membership_scopes",
            "lock_org_membership",
        )
    }
    with (
        patch.object(team_db, "prisma", fake),
        patch.multiple(team_db, **locks),
        patch.object(team_db, "assert_no_owned_resources", AsyncMock()),
        # Clearing the member's part of the team runs on a real database; its
        # tests are in account_erasure/org_segment_db_test.py.
        patch.multiple(
            member_removal,
            assert_somebody_takes_over=AsyncMock(),
            stop_member_work_in_org=AsyncMock(),
            stop_member_runs=AsyncMock(),
            hand_over_in_org=AsyncMock(),
            delete_org_segment=AsyncMock(),
        ),
        patch.object(member_removal.org_db, "assert_no_owned_schedules", AsyncMock()),
    ):
        yield fake


# --- #15259 ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_sole_admin_cannot_leave(store):
    store.teammember.add("admin", is_admin=True)
    store.teammember.add("member")

    with pytest.raises(ValueError, match="team's last admin"):
        await member_removal.leave_team(WS, "admin", ORG)
    assert (WS, "admin") in store.teammember.rows


@pytest.mark.asyncio
async def test_sole_admin_cannot_be_demoted(store):
    store.teammember.add("admin", is_admin=True)

    with pytest.raises(ValueError, match="team's last admin"):
        await team_db.update_team_member(WS, "admin", False, None)
    assert store.teammember.rows[(WS, "admin")].isAdmin is True


@pytest.mark.asyncio
async def test_one_of_two_admins_can_leave_or_be_demoted(store):
    store.teammember.add("a1", is_admin=True)
    store.teammember.add("a2", is_admin=True)

    updated = await team_db.update_team_member(WS, "a1", False, None)
    assert updated.is_admin is False

    store.teammember.rows[(WS, "a1")].isAdmin = True
    await member_removal.leave_team(WS, "a2", ORG)
    assert (WS, "a2") not in store.teammember.rows


@pytest.mark.asyncio
async def test_non_admin_can_leave(store):
    store.teammember.add("admin", is_admin=True)
    store.teammember.add("member")

    await member_removal.leave_team(WS, "member", ORG)
    assert (WS, "member") not in store.teammember.rows
    assert [w["teamIdRestriction"] for w in store.revoked_keys] == [WS]
    assert [w["userId"] for w in store.revoked_keys] == ["member"]


@pytest.mark.asyncio
async def test_remove_still_guards_last_admin(store):
    store.teammember.add("admin", is_admin=True)

    with pytest.raises(ValueError, match="Cannot remove the team's last admin"):
        await member_removal.remove_team_member(WS, "admin")


@pytest.mark.asyncio
async def test_admin_count_checks_run_under_the_live_membership_lock(store):
    """Demote, remove and leave each count admins only after taking the live
    org membership lock, which serializes them across the org."""
    store.teammember.add("a1", is_admin=True)
    store.teammember.add("a2", is_admin=True)
    store.teammember.add("a3", is_admin=True)

    async def counts_after_locking(change):
        store.events.clear()
        await change
        assert "count" in store.events
        assert "lock" in store.events[: store.events.index("count")]

    await counts_after_locking(team_db.update_team_member(WS, "a1", False, None))
    await counts_after_locking(member_removal.remove_team_member(WS, "a2"))
    store.teammember.rows[(WS, "a1")].isAdmin = True
    await counts_after_locking(member_removal.leave_team(WS, "a3", ORG))


@pytest.mark.asyncio
async def test_a_suspended_admin_does_not_count_and_is_already_being_removed(store):
    """A SUSPENDED membership is one a removal has started on: it is not an
    admin the guard counts, and a second removal finds nothing to remove."""
    store.teammember.add("admin", is_admin=True)
    store.teammember.add("gone", is_admin=True, status="SUSPENDED")

    with pytest.raises(ValueError, match="team's last admin"):
        await member_removal.leave_team(WS, "admin", ORG)
    with pytest.raises(NotFoundError):
        await member_removal.remove_team_member(WS, "gone")
    assert (WS, "admin") in store.teammember.rows


# --- #15264 ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_adding_existing_member_is_a_conflict(store):
    await team_db.add_team_member(WS, "u1", ORG)

    with pytest.raises(ConflictError, match="already a member"):
        await team_db.add_team_member(WS, "u1", ORG)


@pytest.mark.asyncio
async def test_add_race_unique_violation_is_a_conflict(store):
    # Another request inserts the row between the existence check and create.
    real_find_unique = store.teammember.find_unique

    async def miss_then_real(where, include=None):
        store.teammember.find_unique = real_find_unique
        return None

    store.teammember.add("u1")
    store.teammember.find_unique = miss_then_real

    with pytest.raises(ConflictError):
        await team_db.add_team_member(WS, "u1", ORG)


# --- #15265 ---------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("flags", [(True, None), (None, None)])
async def test_updating_non_member_is_not_found(store, flags):
    store.teammember.add("admin", is_admin=True)

    with pytest.raises(NotFoundError):
        await team_db.update_team_member(WS, "stranger", *flags)


@pytest.mark.asyncio
async def test_updating_a_non_active_member_is_not_found_and_writes_nothing(store):
    store.teammember.add("admin", is_admin=True)
    store.teammember.add("invited", status="INVITED")

    with pytest.raises(NotFoundError):
        await team_db.update_team_member(WS, "invited", True, None)
    assert store.teammember.rows[(WS, "invited")].isAdmin is False


@pytest.mark.asyncio
async def test_update_existing_member_returns_new_flags(store):
    store.teammember.add("admin", is_admin=True)
    store.teammember.add("member")

    updated = await team_db.update_team_member(WS, "member", True, True)
    assert (updated.is_admin, updated.is_billing_manager) == (True, True)
