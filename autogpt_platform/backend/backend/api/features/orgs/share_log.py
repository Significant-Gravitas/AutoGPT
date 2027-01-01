"""What a team was given of a workflow, and when: each share, each change of one and its
end, as the activity log keeps them. The share's own row holds only what the team has now.
"""

from datetime import timedelta
from typing import Literal

from prisma import Prisma
from prisma.models import AgentGraphGrant, AuditLog
from pydantic import BaseModel, ValidationError

from backend.util.json import SafeJson

Action = Literal["WORKFLOW_SHARED", "WORKFLOW_SHARE_CHANGED", "WORKFLOW_SHARE_STOPPED"]

_ENTITY = "AgentGraphGrant"


class Given(BaseModel):
    """What a share gave its team at one time."""

    graph_id: str
    version: int
    follow_latest: bool
    capability: str
    # Whether it was still as it was made.
    untouched: bool

    @staticmethod
    def of(share: AgentGraphGrant) -> "Given":
        return Given(
            graph_id=share.agentGraphId,
            version=share.agentGraphVersion,
            follow_latest=share.followLatest,
            capability=share.capability,
            untouched=share.updatedAt - share.createdAt < timedelta(seconds=1),
        )


async def record(
    tx: Prisma,
    action: Action,
    actor_user_id: str,
    *,
    before: AgentGraphGrant | None = None,
    after: AgentGraphGrant | None = None,
) -> None:
    """In the transaction that writes the share."""
    share = after or before
    if share is None:
        raise ValueError("A record of a share names one")
    await tx.auditlog.create(
        data={
            "organizationId": share.organizationId,
            "teamId": share.principalId,
            "actorUserId": actor_user_id,
            "entityType": _ENTITY,
            "entityId": share.id,
            "action": action,
            "beforeJson": SafeJson(Given.of(before).model_dump() if before else None),
            "afterJson": SafeJson(Given.of(after).model_dump() if after else None),
        }
    )


async def first_versions(shares: list[AgentGraphGrant]) -> dict[str, int]:
    """The version each of *shares* began with, by its id. One that was changed before
    this log began isn't in it: nobody kept what it began with."""
    if not shares:
        return {}
    entries = await AuditLog.prisma().find_many(
        where={
            "entityType": _ENTITY,
            "entityId": {"in": [share.id for share in shares]},
        },
        order={"createdAt": "asc"},
    )
    oldest: dict[str | None, AuditLog] = {}
    for entry in entries:
        oldest.setdefault(entry.entityId, entry)
    began = {
        share.id: (
            _as_it_began(oldest[share.id]) if share.id in oldest else Given.of(share)
        )
        for share in shares
    }
    return {
        id: given.version
        for id, given in began.items()
        if given is not None and given.untouched
    }


def _as_it_began(entry: AuditLog) -> Given | None:
    """From the oldest entry of a share. One made before this log began was written down
    as it was until its next change."""
    kept = entry.afterJson if entry.action == "WORKFLOW_SHARED" else entry.beforeJson
    try:
        return Given.model_validate(kept)
    except ValidationError:
        return None
