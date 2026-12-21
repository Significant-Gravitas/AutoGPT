"""What other members still have in the organizations that go with the
account, cleared as removing each of them would clear it, before those
organizations are deleted.

An organization goes with the account when nobody else is an active member
of it (`preflight._orgs`). A member who is suspended, or whose removal from it
or from one of its teams didn't finish, can still have workflows, runs, chats
and the like in its teams. Deleting the organization deletes its teams, and
every team key refuses a team's delete while the team holds a row (ON DELETE
RESTRICT), so their part goes first, by the rule their removal follows
(`orgs.member_removal.remove_org_member`): their schedules, Otto turns and
runs there stop, what others use goes over, and the rest of what they had
there is deleted (`org_segment.delete_org_segment`).

What others use leaves the organization, still theirs: to their own personal
org and its default team, with their listings of it
(`shared_agents.hand_over_from_leaving_org`). A removal gives it to someone in
the organization (`hand_over_in_org`), but here the one active there is the
account itself; the "deleted user" account takes only the erased account's
own. Release D's clean-up moves what an erasure before it left the same way.

Once their work there has stopped, and before any of their parts goes,
whatever inside those organizations holds a workflow there is deleted,
whoever's it is: library entries, presets with their saved inputs, and
grants. It all goes with the organizations anyway (the account's own, a
team's or the organization's, another member's), and the account's entry of
a member's workflow, say, would refuse that workflow's delete.
"""

from datetime import timedelta

from backend.api.features.account_deletion.scheduled_work import stop_member_work_in_org
from backend.api.features.orgs.member_runs import stop_member_runs
from backend.data.account_erasure.deleted_user import DELETED_USER_ID
from backend.data.account_erasure.models import StepReport, StepStatus, Subject
from backend.data.account_erasure.org_segment import delete_org_segment
from backend.data.account_erasure.shared_agents import (
    clear_store_caches_quietly,
    hand_over_from_leaving_org,
    plan_transfer,
)
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction

# Everyone but the account ($2) and the "deleted user" account ($3) who has
# a part in the organizations that go with it ($1) and is not active there: a
# membership, or a row in a table whose team key refuses the team's delete.
_OTHER_MEMBERS = """
    SELECT DISTINCT part."orgId" AS organization_id, part."userId" AS user_id
      FROM (
        SELECT "orgId", "userId" FROM {schema_prefix}"OrgMember"
         WHERE "orgId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"AgentGraph"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"LibraryAgent"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"LibraryFolder"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"AgentPreset"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"AgentGraphExecution"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"ChatSession"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "userId" FROM {schema_prefix}"IntegrationWebhook"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "organizationId", "ownerUserId" FROM {schema_prefix}"Expert"
         WHERE "organizationId" = ANY($1::text[])
        UNION ALL
        SELECT "owningOrgId", "owningUserId" FROM {schema_prefix}"StoreListing"
         WHERE "owningOrgId" = ANY($1::text[])
      ) part
     WHERE part."userId" IS NOT NULL
       AND part."userId" <> $2 AND part."userId" <> $3
       AND NOT EXISTS (
           SELECT 1 FROM {schema_prefix}"OrgMember" active
            WHERE active."orgId" = part."orgId"
              AND active."userId" = part."userId"
              AND active."status" = 'ACTIVE')
     ORDER BY 1, 2
"""
# What holds a workflow inside the organizations that go with the account
# ($1), whoever's it is, in an order the foreign keys accept: an entry's
# search entry, the entries, a preset's saved inputs (ON DELETE SET NULL),
# the presets, the grants. Each of the others holds its workflow with ON
# DELETE RESTRICT.
_HOLDERS: list[tuple[str, str]] = [
    (
        "held_search_entries",
        'DELETE FROM {schema_prefix}"UnifiedContentEmbedding" '
        'WHERE "contentType" = \'LIBRARY_AGENT\' AND "contentId" IN '
        '(SELECT "id" FROM {schema_prefix}"LibraryAgent" '
        'WHERE "organizationId" = ANY($1::text[]))',
    ),
    (
        "held_library_entries",
        'DELETE FROM {schema_prefix}"LibraryAgent" '
        'WHERE "organizationId" = ANY($1::text[])',
    ),
    (
        "held_preset_inputs",
        'DELETE FROM {schema_prefix}"AgentNodeExecutionInputOutput" '
        'WHERE "agentPresetId" IN (SELECT "id" FROM {schema_prefix}"AgentPreset" '
        'WHERE "organizationId" = ANY($1::text[]))',
    ),
    (
        "held_presets",
        'DELETE FROM {schema_prefix}"AgentPreset" '
        'WHERE "organizationId" = ANY($1::text[])',
    ),
    (
        "held_grants",
        'DELETE FROM {schema_prefix}"AgentGraphGrant" '
        'WHERE "organizationId" = ANY($1::text[])',
    ),
]
_TRANSACTION_TIMEOUT = timedelta(minutes=5)
# A dry run clears nothing, so the steps after it still see these members'
# part: the account's own hand-over, say, may count a workflow that only they
# used, which a real run would delete with their part instead.
_DRY_RUN_NOTE = (
    "Later steps count before these members' parts are cleared: a real run "
    "hands over no more than they show, and may hand over less."
)


async def clear_other_members(subject: Subject, *, dry_run: bool) -> StepReport:
    """Clear every other member's part of the organizations that go with the
    account, as their removal would. Then plan the account's own hand-over
    again, as what they used of it there is gone."""
    parts = (
        await query_raw_with_schema(
            _OTHER_MEMBERS, subject.sole_org_ids, subject.user_id, DELETED_USER_ID
        )
        if subject.sole_org_ids
        else []
    )
    counts = {"other_members": len(parts)}
    if dry_run:
        return StepReport(
            name="other_members",
            status=StepStatus.WOULD_DO,
            counts=counts,
            note=_DRY_RUN_NOTE if parts else "",
        )
    for part in parts:
        await stop_member_work_in_org(part["user_id"], part["organization_id"])
        await stop_member_runs(part["organization_id"], part["user_id"])
    if parts:
        counts.update(await _delete_holders(subject.sole_org_ids))
    for part in parts:
        user_id, organization_id = part["user_id"], part["organization_id"]
        handed_over = await hand_over_from_leaving_org(user_id, organization_id)
        counts["agents_handed_over"] = counts.get("agents_handed_over", 0) + len(
            handed_over.graph_ids
        )
        for label, count in (
            await delete_org_segment(user_id, organization_id)
        ).items():
            counts[label] = counts.get(label, 0) + count
    if counts.get("agents_handed_over"):
        clear_store_caches_quietly()
    if parts:
        plan = await plan_transfer(subject.user_id, leaving=subject.sole_org_ids)
        subject.shared_graph_ids = plan.graph_ids
        subject.kept_listing_ids = plan.listing_ids
    return StepReport(name="other_members", status=StepStatus.DONE, counts=counts)


async def _delete_holders(organization_ids: list[str]) -> dict[str, int]:
    """Whatever inside *organization_ids* holds a workflow there, whoever's it
    is, in one transaction; how much went, by kind."""
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        return {
            label: await execute_raw_with_schema(sql, organization_ids, client=tx)
            for label, sql in _HOLDERS
        }
