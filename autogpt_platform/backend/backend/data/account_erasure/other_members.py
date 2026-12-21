"""What other members still have in the organizations that go with the
account, cleared as removing each of them would clear it, before those
organizations are deleted.

An organization goes with the account when nobody else is an active member
of it (`preflight._orgs`). A member who is suspended, or whose removal from it
didn't finish, keeps a membership there that isn't active, and can still have
workflows, runs, chats and the like in its teams. Deleting the organization
deletes its teams, and every team key refuses a team's delete while the team
holds a row (ON DELETE RESTRICT), so their part goes first, by the rule their
removal follows (`orgs.member_removal.remove_org_member`): their schedules,
Otto turns and runs there stop, what others use goes over, and the rest of
what they had there is deleted (`org_segment.delete_org_segment`).

What others use leaves the organization, still theirs, to their own personal
org: a workflow, to its default team, with their listings of it and the
grants that open it to someone outside the organization
(`shared_agents.hand_over_from_leaving_org`), and an OAuth app another
account holds a live grant to. A removal gives these to someone in the
organization (`hand_over_in_org`, and the owner for an app), but here the one
active there is the account itself; the "deleted user" account takes only the
erased account's own. The clean-up migration
20261222120000_fill_rows_the_rollout_left moves what an earlier erasure left
to the same places by a broader rule: any store listing version or grant left
on a workflow keeps it, and so does any live token on an app, its owner's too.

Once their work there has stopped, and before any of their parts goes,
whatever inside those organizations holds a workflow there is deleted,
whoever's it is: library entries, presets with their saved inputs, and the
grants to the organizations' own teams and members. It all goes with the
organizations anyway (the account's own, a team's or the organization's,
another member's), and the account's entry of a member's workflow, say,
would refuse that workflow's delete. A grant to someone outside stays, so
the hand-over sees it. Under each organization's lock, which a membership
change takes too, the account must still be its only active member first.
"""

from datetime import timedelta

from backend.api.features.account_deletion.scheduled_work import stop_member_work_in_org
from backend.api.features.orgs.member_runs import stop_member_runs
from backend.data.account_erasure.deleted_user import DELETED_USER_ID
from backend.data.account_erasure.models import StepReport, StepStatus, Subject
from backend.data.account_erasure.org_segment import (
    OAUTH_APP_OTHERS_USE,
    delete_org_segment,
)
from backend.data.account_erasure.shared_agents import (
    clear_store_caches_quietly,
    hand_over_from_leaving_org,
    plan_transfer,
)
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.data.org_migration import personal_org_tenancy
from backend.data.tenancy import lock_live_org_scope


class MemberActiveAgainError(Exception):
    """An organization that was to go with the account has another active
    member since the erasure loaded the account: nothing inside it was
    deleted, and the next run finds that it no longer goes."""


# Everyone but the account ($2) and the "deleted user" account ($3) who is a
# member of an organization that goes with it ($1), and not an active one:
# suspended, invited, or whose removal didn't finish. Whoever has rows there
# has a membership: only an active member makes rows there, and a removal
# deletes them before the membership goes (`member_removal`), as erasing that
# member's account does. So no table of rows is read whole to find them.
_OTHER_MEMBERS = """
    SELECT m."orgId" AS organization_id, m."userId" AS user_id
      FROM {schema_prefix}"OrgMember" m
     WHERE m."orgId" = ANY($1::text[]) AND m."status" <> 'ACTIVE'
       AND m."userId" <> $2 AND m."userId" <> $3
     ORDER BY m."orgId", m."userId"
"""
# What holds a workflow inside the organizations that go with the account
# ($1), whoever's it is, in an order the foreign keys accept: an entry's
# search entry, the entries, a preset's saved inputs (ON DELETE SET NULL),
# the presets, the grants to the organization's own teams and members. Each
# of the others holds its workflow with ON DELETE RESTRICT.
_HOLDERS: list[tuple[str, str]] = [
    (
        "held_search_entries",
        """
        DELETE FROM {schema_prefix}"UnifiedContentEmbedding"
         WHERE "contentType" = 'LIBRARY_AGENT'
           AND "contentId" IN (SELECT "id" FROM {schema_prefix}"LibraryAgent"
                                WHERE "organizationId" = ANY($1::text[]))
        """,
    ),
    (
        "held_library_entries",
        """
        DELETE FROM {schema_prefix}"LibraryAgent"
         WHERE "organizationId" = ANY($1::text[])
        """,
    ),
    (
        "held_preset_inputs",
        """
        DELETE FROM {schema_prefix}"AgentNodeExecutionInputOutput"
         WHERE "agentPresetId" IN (SELECT "id" FROM {schema_prefix}"AgentPreset"
                                    WHERE "organizationId" = ANY($1::text[]))
        """,
    ),
    (
        "held_presets",
        """
        DELETE FROM {schema_prefix}"AgentPreset"
         WHERE "organizationId" = ANY($1::text[])
        """,
    ),
    (
        "held_grants",
        """
        DELETE FROM {schema_prefix}"AgentGraphGrant" gr
         WHERE gr."organizationId" = ANY($1::text[])
           AND ((gr."principalType" = 'TEAM'
                 AND gr."principalId" IN (
                   SELECT t."id" FROM {schema_prefix}"Team" t
                    WHERE t."orgId" = gr."organizationId"))
                OR (gr."principalType" = 'USER'
                    AND EXISTS (SELECT 1 FROM {schema_prefix}"OrgMember" m
                                 WHERE m."orgId" = gr."organizationId"
                                   AND m."userId" = gr."principalId")))
        """,
    ),
]
# Someone other than the account ($2) active in an organization that was to
# go with it ($1).
_ACTIVE_AGAIN = """
    SELECT m."orgId" FROM {schema_prefix}"OrgMember" m
     WHERE m."orgId" = ANY($1::text[]) AND m."status" = 'ACTIVE'
       AND m."userId" <> $2
     LIMIT 1
"""
# A member's ($1) OAuth apps in an organization ($2) that another account
# holds a live grant to.
_APPS_OTHERS_USE = f"""
    SELECT a."id" FROM {{schema_prefix}}"OAuthApplication" a
     WHERE a."ownerId" = $1 AND a."organizationId" = $2
       AND {OAUTH_APP_OTHERS_USE}
"""
# They move to the member's personal organization ($3), out of the
# organization that goes and any team of it. $4 = the apps.
_APPS_TO_PERSONAL_ORG = """
    UPDATE {schema_prefix}"OAuthApplication"
       SET "organizationId" = $3, "teamIdRestriction" = NULL
     WHERE "id" = ANY($4::text[]) AND "ownerId" = $1 AND "organizationId" = $2
"""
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
        counts.update(await _delete_holders(subject))
    for part in parts:
        user_id, organization_id = part["user_id"], part["organization_id"]
        handed_over = await hand_over_from_leaving_org(user_id, organization_id)
        kept_apps = await _keep_apps_others_use(user_id, organization_id)
        deleted = await delete_org_segment(user_id, organization_id)
        for label, count in (
            ("agents_handed_over", len(handed_over.graph_ids)),
            ("oauth_apps_kept", kept_apps),
            *deleted.items(),
        ):
            counts[label] = counts.get(label, 0) + count
    if counts.get("agents_handed_over"):
        clear_store_caches_quietly()
    if parts:
        plan = await plan_transfer(subject.user_id, leaving=subject.sole_org_ids)
        subject.shared_graph_ids = plan.graph_ids
        subject.kept_listing_ids = plan.listing_ids
    return StepReport(name="other_members", status=StepStatus.DONE, counts=counts)


async def _delete_holders(subject: Subject) -> dict[str, int]:
    """Whatever inside the organizations that go with the account holds a
    workflow there, whoever's it is, in one transaction; how much went, by
    kind. First, under each organization's lock, which a membership change
    takes too, the account must still be the only active member there:
    someone active again since preflight stops the step before anything
    goes, rather than lose their entries (`MemberActiveAgainError`)."""
    organization_ids = sorted(subject.sole_org_ids)
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        for organization_id in organization_ids:
            await lock_live_org_scope(tx, organization_id)
        if await query_raw_with_schema(
            _ACTIVE_AGAIN, organization_ids, subject.user_id, client=tx
        ):
            raise MemberActiveAgainError()
        return {
            label: await execute_raw_with_schema(sql, organization_ids, client=tx)
            for label, sql in _HOLDERS
        }


async def _keep_apps_others_use(user_id: str, organization_id: str) -> int:
    """Move the member's OAuth apps in the organization that another account
    holds a live grant to into the member's own personal org, so they stay
    the member's, with the tokens others hold. `delete_org_segment` would
    give them to the organization's owner, here the account being erased,
    whose delete takes them. Returns how many moved; the rest go with the
    member's part."""
    rows = await query_raw_with_schema(_APPS_OTHERS_USE, user_id, organization_id)
    if not rows:
        return 0
    home_org_id, _ = await personal_org_tenancy(user_id)
    return await execute_raw_with_schema(
        _APPS_TO_PERSONAL_ORG,
        user_id,
        organization_id,
        home_org_id,
        [row["id"] for row in rows],
    )
