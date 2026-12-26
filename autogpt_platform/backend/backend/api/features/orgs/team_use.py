"""When a member last used a team, which orders their teams in the sidebar.

Kept in ``TeamMemberUse``, not on the membership row: every write to a
``TeamMember`` row fires its trigger ``a_lock_live_tenancy_change``, which
takes the organization's exclusive tenancy lock, while every live check in the
organization holds the shared side. A use row takes a key-share lock on its
one membership row and nothing else, and is deleted with the membership."""

from datetime import datetime

from prisma.models import TeamMember

from backend.data.db import execute_raw_with_schema


def last_used_at(membership: TeamMember | None) -> datetime | None:
    """When an active member last used the team, else when they joined it;
    None for anyone else. *membership* is their ACTIVE row, read with its use
    row (``include={"Use": True}``)."""
    if membership is None:
        return None
    if membership.Use is not None:
        return membership.Use.lastUsedAt
    return membership.joinedAt


async def record_team_use(ws_id: str, user_id: str, org_id: str) -> bool:
    """Record that *user_id* used team *ws_id* of *org_id* just now. False, with
    nothing written, unless they are an active member of that live team: someone
    who only looks at a team has no membership row to record it beside."""
    written = await execute_raw_with_schema(_RECORD_USE, ws_id, user_id, org_id)
    return written > 0


# One statement, so the membership it reads is the one it writes beside. The
# key-share lock waits out a removal deleting the membership and then skips it,
# where the foreign key's own check would fail the insert instead.
_RECORD_USE = """
    INSERT INTO {schema_prefix}"TeamMemberUse" ("teamId", "userId", "lastUsedAt")
    SELECT m."teamId", m."userId", now() AT TIME ZONE 'UTC'
    FROM {schema_prefix}"TeamMember" m
    JOIN {schema_prefix}"Team" t ON t."id" = m."teamId"
    WHERE m."teamId" = $1
      AND m."userId" = $2
      AND m."status" = 'ACTIVE'
      AND t."orgId" = $3
      AND t."archivedAt" IS NULL
    FOR KEY SHARE OF m
    ON CONFLICT ("teamId", "userId")
    DO UPDATE SET "lastUsedAt" = EXCLUDED."lastUsedAt"
"""
