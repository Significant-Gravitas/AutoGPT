"""Agents other accounts still use, handed over instead of deleted, so the
deletion breaks nothing of theirs.

An agent is shared when another account has it in its library or presets, has
run it, lists it, or an expert of theirs (or a roster template) installed its
listing, or when it is granted to another team or person. So is an agent in an
org another member is active in, at the org's home or in one of its teams:
every member of the org (or of the team) can open it
(`tenancy.visibility_filter`) without a row of their own pointing at it. It
keeps its org and team, unless that org goes with the account (its personal
org, say): then it, and its listing, move to the "deleted user" account's own
org. Its own listing alone
does not make it shared: closing the account took every listing of its own
down, so nobody can add it any more.

An agent that stays in an org goes to someone there, since an org resource's
owner must be an active member of its org and team: to the org's owner at the
org's home; in a team, to someone in that team so it stays there (the org's
owner if they are in it, else its longest-standing admin, else its
longest-standing member). In a team nobody else is left in, the org's owner
takes it and joins the team, so nobody new can open it; when they are the one who
leaves it, the removal is refused before it stops anything
(`assert_somebody_takes_over`). An archived team's
agent goes to the org's home instead. The account's own library entries for
it go to the same person, so it stays in the org's library. Every other
shared agent goes to the "deleted user" account (`deleted_user.py`).

Deleting a shared agent would take their library entries, presets and runs
with it, and the database refuses while one of their rows still points at
it. Every version of a shared agent goes over, since their library entries
and runs pin versions; and so does every agent one of those runs as a
sub-agent, at any depth, because `get_sub_graphs` only loads sub-agents
owned by the owner of the agent it was asked for, the top one, in its org and
team: one person takes every agent of an org and team, so they stay together.
The listings of shared agents go over with them, to whoever takes the agent,
renamed to a free slug if the slug is taken among their listings or in the
org the listing ends up in (slugs are unique per creator and per org), and stay
taken down: closing the account took every listing of its own down
(`close_account`), and nothing here puts one back up. Agents nobody else uses
are deleted with the account. What other members who aren't active there still
have in an org that goes with the account goes before this step, as their
removal would take it (`other_members.py`), their listings with it.

Removing a member from an org, or from one of its teams, hands over the same
way, there only (`hand_over_in_org`): what others there use goes to someone
there, with the member's library entries and listings for it, which stay up
or down as they were. The removal deletes the rest of what they had there
(`org_segment.py`).
"""

import logging
from datetime import timedelta

from prisma import Prisma
from prisma.models import OrgMember, Profile, StoreListing, Team, TeamMember
from pydantic import BaseModel

from backend.api.features.store.cache import clear_all_caches as clear_store_caches
from backend.blocks.agent import AgentExecutorBlock
from backend.data.account_erasure.deleted_user import (
    DELETED_USER_ID,
    ensure_deleted_user,
)
from backend.data.account_erasure.models import (
    SoleOrgsHold,
    StepReport,
    StepStatus,
    Subject,
)
from backend.data.account_erasure.sole_orgs import hold_sole_orgs
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.data.graph import (
    hand_over_graphs,
    hand_over_graphs_in_org,
    move_graphs_out_of_orgs,
)
from backend.data.org_migration import personal_org_tenancy
from backend.data.profile import ensure_user_profile
from backend.util.exceptions import ConflictError

logger = logging.getLogger(__name__)

# Whether anyone but the account ($1) is active in the org a team's row of the
# table aliased %s is in. What a team keeps in an org only the account belongs
# to goes with it.
TEAM_OF_OTHERS = """EXISTS (
    SELECT 1 FROM {schema_prefix}"OrgMember" o
     WHERE o."orgId" = %s."organizationId"
       AND o."userId" <> $1 AND o."status" = 'ACTIVE')"""

# $1 = the account, $2 = the sub-agent block's ID, $3 = the one org to look
# in, or NULL for all of the account's agents, $4 = the one team in it, or
# NULL for all of the org's.
_SHARED_GRAPHS = f"""
    WITH RECURSIVE shared("id") AS (
        SELECT g."id"
          FROM {{schema_prefix}}"AgentGraph" g
         WHERE g."userId" = $1
           AND ($3::text IS NULL OR g."organizationId" = $3)
           AND ($4::text IS NULL OR g."teamId" = $4)
           AND (
             EXISTS (SELECT 1 FROM {{schema_prefix}}"LibraryAgent" la
                      WHERE la."agentGraphId" = g."id"
                        AND (la."userId" <> $1
                             -- One a team keeps names nobody.
                             OR (la."userId" IS NULL
                                 AND {TEAM_OF_OTHERS % "la"})))
             OR EXISTS (SELECT 1 FROM {{schema_prefix}}"AgentPreset" p
                         WHERE p."agentGraphId" = g."id" AND p."userId" <> $1)
             OR EXISTS (SELECT 1 FROM {{schema_prefix}}"AgentGraphExecution" e
                         WHERE e."agentGraphId" = g."id" AND e."userId" <> $1)
             OR EXISTS (SELECT 1 FROM {{schema_prefix}}"StoreListingVersion" v
                          JOIN {{schema_prefix}}"StoreListing" l
                            ON l."id" = v."storeListingId"
                         WHERE v."agentGraphId" = g."id"
                           AND l."owningUserId" <> $1)
             OR EXISTS (SELECT 1 FROM {{schema_prefix}}"StoreListingVersion" v
                          JOIN {{schema_prefix}}"ExpertWorkflow" w
                            ON w."storeListingVersionId" = v."id"
                          JOIN {{schema_prefix}}"Expert" x ON x."id" = w."expertId"
                         WHERE v."agentGraphId" = g."id"
                           AND x."ownerUserId" IS DISTINCT FROM $1
                           AND (x."ownerType" <> 'TEAM'
                                OR {TEAM_OF_OTHERS % "x"}))
             -- Granted to another team, or to someone else.
             OR EXISTS (SELECT 1 FROM {{schema_prefix}}"AgentGraphGrant" gr
                         WHERE gr."agentGraphId" = g."id"
                           AND NOT (gr."principalType" = 'USER'
                                    AND gr."principalId" = $1))
             -- Org-home and team agents: seen by the org's (or team's)
             -- members, so shared while anyone else is active in the org.
             -- Orgs nobody else is active in go with the account
             -- (`preflight._orgs`), and their agents with them.
             -- A team agent only by its team's members
             -- (`tenancy.visibility_filter`).
             OR (g."teamId" IS NULL AND EXISTS (
                  SELECT 1 FROM {{schema_prefix}}"OrgMember" m
                   WHERE m."orgId" = g."organizationId"
                     AND m."userId" <> $1 AND m."status" = 'ACTIVE'))
             OR EXISTS (SELECT 1 FROM {{schema_prefix}}"TeamMember" tm
                          JOIN {{schema_prefix}}"Team" t ON t."id" = tm."teamId"
                          JOIN {{schema_prefix}}"OrgMember" m
                            ON m."orgId" = t."orgId" AND m."userId" = tm."userId"
                         WHERE tm."teamId" = g."teamId"
                           AND tm."userId" <> $1 AND tm."status" = 'ACTIVE'
                           AND m."status" = 'ACTIVE')
           )
        UNION
        SELECT sub."id"
          FROM shared s
          JOIN {{schema_prefix}}"AgentNode" n
            ON n."agentGraphId" = s."id" AND n."agentBlockId" = $2
          JOIN {{schema_prefix}}"AgentGraph" sub
            ON sub."id" = n."constantInput"->>'graph_id' AND sub."userId" = $1
           AND ($3::text IS NULL OR sub."organizationId" = $3)
           AND ($4::text IS NULL OR sub."teamId" = $4)
    )
    SELECT DISTINCT "id" FROM shared ORDER BY "id"
"""
# The workflows a team or the organization itself owns, in the orgs that go
# with the account ($1), that another account uses: in its library or
# presets, by its runs, its listing or its expert, or by a grant to anyone but
# the account or the orgs' own teams. They leave with the account's own
# (`graph.move_graphs_out_of_orgs`) rather than go with the orgs, with every
# workflow of the orgs' they run. $2 = the block that runs a sub-workflow,
# $3 = the account. Unlike a leaving member's rule below, a workflow outside
# that runs one of these as a sub-workflow doesn't count, so a sub-workflow
# link between one of these and a member's workflow is kept in neither
# direction: one is deleted from under the other that runs it.
_SOLE_ORG_GRAPHS_OTHERS_USE = """
    WITH RECURSIVE shared("id") AS (
        SELECT g."id"
          FROM {schema_prefix}"AgentGraph" g
         WHERE g."userId" IS NULL
           AND g."organizationId" = ANY($1::text[])
           AND (
             EXISTS (SELECT 1 FROM {schema_prefix}"LibraryAgent" la
                      WHERE la."agentGraphId" = g."id"
                        AND (NOT (la."organizationId" = ANY($1::text[]))
                             OR la."userId" <> $3))
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentPreset" p
                         WHERE p."agentGraphId" = g."id" AND p."userId" <> $3)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphExecution" e
                         WHERE e."agentGraphId" = g."id" AND e."userId" <> $3)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"StoreListingVersion" v
                          JOIN {schema_prefix}"StoreListing" l
                            ON l."id" = v."storeListingId"
                         WHERE v."agentGraphId" = g."id"
                           AND l."owningUserId" IS DISTINCT FROM $3)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"StoreListingVersion" v
                          JOIN {schema_prefix}"ExpertWorkflow" w
                            ON w."storeListingVersionId" = v."id"
                          JOIN {schema_prefix}"Expert" x ON x."id" = w."expertId"
                         WHERE v."agentGraphId" = g."id"
                           AND x."ownerUserId" IS DISTINCT FROM $3)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphGrant" gr
                         WHERE gr."agentGraphId" = g."id"
                           AND NOT (gr."principalType" = 'USER'
                                    AND gr."principalId" = $3)
                           AND NOT (gr."principalType" = 'TEAM'
                                    AND gr."principalId" IN (
                                      SELECT t."id" FROM {schema_prefix}"Team" t
                                       WHERE t."orgId" = ANY($1::text[]))))
           )
        UNION
        SELECT sub."id"
          FROM shared s
          JOIN {schema_prefix}"AgentNode" n
            ON n."agentGraphId" = s."id" AND n."agentBlockId" = $2
          JOIN {schema_prefix}"AgentGraph" sub
            ON sub."id" = n."constantInput"->>'graph_id' AND sub."userId" IS NULL
           AND sub."organizationId" = ANY($1::text[])
    )
    SELECT DISTINCT "id" FROM shared ORDER BY "id"
"""
# The workflows a member ($1) has in an organization that goes with another
# account ($2), that something outside it uses: a library entry, preset or run
# in another organization, a listing or an expert of someone else's, a grant
# to someone outside it (neither the member, one of its members nor one of its
# teams), or a workflow outside it that runs it as a sub-workflow (another
# member's that was handed over before, say); with every workflow of theirs
# there they run. What is inside that organization goes with it, so nothing
# there counts. $3 = the block that runs a sub-workflow.
#
# The same rule has two more copies, each broader where its comment says: the
# clean-up migration's (20261222120000_fill_rows_the_rollout_left,
# gone_workflow_in_use) and the read-only check's (sections A2 and D of
# scripts/check_before_tenancy_keys.sql). `outside_use_rule_test` checks that
# all three read the same kinds of use.
_LEAVING_MEMBER_GRAPHS_OTHERS_USE = """
    WITH RECURSIVE shared("id") AS (
        SELECT g."id"
          FROM {schema_prefix}"AgentGraph" g
         WHERE g."userId" = $1 AND g."organizationId" = $2
           AND (
             EXISTS (SELECT 1 FROM {schema_prefix}"LibraryAgent" la
                      WHERE la."agentGraphId" = g."id"
                        AND la."organizationId" <> $2)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentPreset" p
                         WHERE p."agentGraphId" = g."id"
                           AND p."organizationId" <> $2)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphExecution" e
                         WHERE e."agentGraphId" = g."id"
                           AND e."organizationId" <> $2)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"StoreListingVersion" v
                          JOIN {schema_prefix}"StoreListing" l
                            ON l."id" = v."storeListingId"
                         WHERE v."agentGraphId" = g."id"
                           AND l."owningUserId" IS DISTINCT FROM $1)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"StoreListingVersion" v
                          JOIN {schema_prefix}"ExpertWorkflow" w
                            ON w."storeListingVersionId" = v."id"
                          JOIN {schema_prefix}"Expert" x ON x."id" = w."expertId"
                         WHERE v."agentGraphId" = g."id"
                           AND x."organizationId" IS DISTINCT FROM $2)
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphGrant" gr
                         WHERE gr."agentGraphId" = g."id"
                           AND NOT (gr."principalType" = 'USER'
                                    AND (gr."principalId" = $1
                                         OR EXISTS (
                                           SELECT 1 FROM {schema_prefix}"OrgMember" m
                                            WHERE m."orgId" = $2
                                              AND m."userId" = gr."principalId")))
                           AND NOT (gr."principalType" = 'TEAM'
                                    AND gr."principalId" IN (
                                      SELECT t."id" FROM {schema_prefix}"Team" t
                                       WHERE t."orgId" = $2)))
             OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentNode" n
                          JOIN {schema_prefix}"AgentGraph" parent
                            ON parent."id" = n."agentGraphId"
                           AND parent."version" = n."agentGraphVersion"
                         WHERE n."agentBlockId" = $3
                           AND n."constantInput"->>'graph_id' = g."id"
                           AND parent."organizationId" IS DISTINCT FROM $2)
           )
        UNION
        SELECT sub."id"
          FROM shared s
          JOIN {schema_prefix}"AgentNode" n
            ON n."agentGraphId" = s."id" AND n."agentBlockId" = $3
          JOIN {schema_prefix}"AgentGraph" sub
            ON sub."id" = n."constantInput"->>'graph_id' AND sub."userId" = $1
           AND sub."organizationId" = $2
    )
    SELECT DISTINCT "id" FROM shared ORDER BY "id"
"""
# A grant to someone outside the organization a workflow leaves ($3) goes
# with the workflow, to the organization it moves to ($1): one to the
# organization's teams or members goes with the organization.
# $2 = the workflows.
_GRANTS_FOLLOW = """
    UPDATE {schema_prefix}"AgentGraphGrant" gr SET "organizationId" = $1
     WHERE gr."agentGraphId" = ANY($2::text[]) AND gr."organizationId" = $3
       AND gr."principalType" = 'USER'
       AND NOT EXISTS (SELECT 1 FROM {schema_prefix}"OrgMember" m
                        WHERE m."orgId" = $3 AND m."userId" = gr."principalId")
"""
_KEPT_LISTINGS = """
    SELECT l."id" FROM {schema_prefix}"StoreListing" l
     WHERE l."owningUserId" = $1 AND l."agentGraphId" = ANY($2::text[])
     ORDER BY l."id"
"""
# The account's listings in an org ($2) of workflows a team or the org itself
# owns there, which stay when the account leaves it. $1 = the account.
_LISTINGS_OF_ORG_WORKFLOWS = """
    SELECT l."id" FROM {schema_prefix}"StoreListing" l
     WHERE l."owningUserId" = $1 AND l."owningOrgId" = $2
       AND EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraph" g
                    WHERE g."id" = l."agentGraphId" AND g."userId" IS NULL
                      AND g."organizationId" = $2)
     ORDER BY l."id"
"""
_TRANSFER_LISTING = """
    UPDATE {schema_prefix}"StoreListing" SET "owningUserId" = $1, "owningOrgId" = $2,
           "slug" = $3
     WHERE "id" = $4 AND "owningUserId" = $5
"""
# Locked before they are read, so a transfer committing meanwhile is read, not
# written over. $1 = the listings, $2 = the account.
_LOCK_KEPT_LISTINGS = """
    SELECT "id" FROM {schema_prefix}"StoreListing"
     WHERE "id" = ANY($1::text[]) AND "owningUserId" = $2
     ORDER BY "id" FOR UPDATE
"""
# A listing's versions go with it, each to the team of the workflow version it
# lists, which moved first: a version is in its workflow's place.
_REHOME_VERSIONS = """
    UPDATE {schema_prefix}"StoreListingVersion" v
       SET "organizationId" = $1,
           "teamId" = (SELECT g."teamId" FROM {schema_prefix}"AgentGraph" g
                        WHERE g."id" = v."agentGraphId"
                          AND g."version" = v."agentGraphVersion")
     WHERE v."storeListingId" = ANY($2::text[])
"""
# The shared agents that stay in an org, by org and team. $1 = the account,
# $2 = the graphs that go over, $3 = the orgs that go with the account, whose
# agents leave them instead.
_GRAPHS_IN_ORGS = """
    SELECT DISTINCT "id", "organizationId", "teamId"
      FROM {schema_prefix}"AgentGraph"
     WHERE "userId" = $1 AND "id" = ANY($2::text[])
       AND NOT ("organizationId" = ANY($3::text[]))
     ORDER BY "id"
"""
# The account's own library entries for the agents that go over in an org go
# along, out of its folders, unless the taker already has one for that
# version there. $1 = who takes them, $2 = the account, $3 = the graphs,
# $4 = their org, $5 = their team or NULL, $6 = whether they leave that team
# for the org's home.
_LIBRARY_TO_HEIR = """
    UPDATE {schema_prefix}"LibraryAgent" AS la
       SET "userId" = $1, "folderId" = NULL,
           "teamId" = CASE WHEN $6::boolean THEN NULL ELSE la."teamId" END
     WHERE la."userId" = $2 AND la."agentGraphId" = ANY($3::text[])
       AND la."organizationId" = $4 AND la."teamId" IS NOT DISTINCT FROM $5::text
       AND NOT la."isDeleted"
       AND NOT EXISTS (
           SELECT 1 FROM {schema_prefix}"LibraryAgent" theirs
            WHERE theirs."userId" = $1
              AND theirs."agentGraphId" = la."agentGraphId"
              AND theirs."agentGraphVersion" = la."agentGraphVersion"
              AND theirs."scopeKey" = $4 || ':' || COALESCE(
                  CASE WHEN $6::boolean THEN NULL ELSE la."teamId" END, '__org__'))
"""
# A submission still waiting for review would otherwise be published under
# whoever took the listing, after its author left. REJECTED still counts as
# submitted, so nobody who has that version in their library loses it.
_WITHDRAW_PENDING = """
    UPDATE {schema_prefix}"StoreListingVersion" SET "submissionStatus" = 'REJECTED'
     WHERE "storeListingId" = ANY($1::text[]) AND "submissionStatus" = 'PENDING'
"""
# Other accounts' entries, taken in the order of `graph.lock_library_entries`.
_RELABEL_LIBRARY = """
    UPDATE {schema_prefix}"LibraryAgent" SET "creatorId" = $1
     WHERE "id" = ANY(ARRAY(
           SELECT "id" FROM {schema_prefix}"LibraryAgent"
            WHERE "creatorId" = $2 AND "userId" <> $3
            ORDER BY "id" FOR UPDATE))
"""
_COUNT_RELABEL = """
    SELECT COUNT(*)::int AS n FROM {schema_prefix}"LibraryAgent" la
      JOIN {schema_prefix}"Profile" p ON p."id" = la."creatorId"
     WHERE p."userId" = $1 AND la."userId" <> $1
"""
_TRANSACTION_TIMEOUT = timedelta(minutes=2)
# The second is for whoever takes over once the one chosen first can't any more.
HAND_OVER_TRIES = 2
PEOPLE_CHANGED = (
    "Somebody else's place here changed at the same moment, so this didn't finish. Try "
    "again in a moment."
)


class TransferPlan(BaseModel):
    graph_ids: list[str] = []
    listing_ids: list[str] = []


async def plan_transfer(
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    leaving: list[str] | None = None,
) -> TransferPlan:
    """Read-only: which of the account's agents and listings go over (only
    those in *organization_id*, and in *team_id* there, when given), and of
    the orgs *leaving* names, which go with the account, the agents their
    teams or the orgs themselves own that other accounts use."""
    rows = await query_raw_with_schema(
        _SHARED_GRAPHS, user_id, AgentExecutorBlock().id, organization_id, team_id
    )
    if leaving:
        rows += await query_raw_with_schema(
            _SOLE_ORG_GRAPHS_OTHERS_USE, leaving, AgentExecutorBlock().id, user_id
        )
    graph_ids = sorted({row["id"] for row in rows})
    if not graph_ids:
        return TransferPlan()
    listings = await query_raw_with_schema(_KEPT_LISTINGS, user_id, graph_ids)
    return TransferPlan(
        graph_ids=graph_ids, listing_ids=[row["id"] for row in listings]
    )


async def transfer_shared_agents(subject: Subject, *, dry_run: bool) -> StepReport:
    counts = {
        "agents": len(subject.shared_graph_ids),
        "listings": len(subject.kept_listing_ids),
    }
    if subject.shared_graph_ids:
        counts["library_entries_relabelled"] = await _count_relabel(subject.user_id)
    if dry_run:
        return _report(counts, dry_run)
    if subject.shared_graph_ids:
        await _transfer(subject)
        clear_store_caches_quietly()
    return _report(counts, dry_run)


def clear_store_caches_quietly() -> None:
    """So the marketplace shows the new creator now rather than within the
    caches' five minutes. Best effort: the transfer is already committed, and
    a rerun has nothing left to transfer, so failing the step would help
    nobody."""
    try:
        clear_store_caches()
    except Exception as e:
        logger.warning(f"Could not clear the store caches: {type(e).__name__}")


async def _transfer(subject: Subject) -> None:
    uid = subject.user_id
    placeholder_profile, placeholder_org_id, placeholder_team_id = await _placeholder()
    await _give_heirs_profiles(
        uid,
        subject.shared_graph_ids,
        subject.kept_listing_ids,
        leaving=subject.sole_org_ids,
    )
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        # Only while the orgs it takes agents out of still go with it.
        await hold_sole_orgs(tx, subject)
        heirs = await _hand_over_in_orgs(
            tx, uid, subject.shared_graph_ids, leaving=subject.sole_org_ids
        )
        if subject.sole_org_ids:
            # Those orgs go with the account, so what others still use leaves
            # them: their teams are deleted (a graph's team is ON DELETE
            # RESTRICT). It goes to the placeholder's own org, as the
            # placeholder's, since an org resource's owner must be a member of
            # its org; one a team or the org owned goes too.
            await move_graphs_out_of_orgs(
                subject.shared_graph_ids,
                from_user_id=uid,
                leaving=subject.sole_org_ids,
                to_user_id=DELETED_USER_ID,
                to_organization_id=placeholder_org_id,
                to_team_id=placeholder_team_id,
                tx=tx,
            )
        await hand_over_graphs(
            subject.shared_graph_ids,
            from_user_id=uid,
            to_user_id=DELETED_USER_ID,
            tx=tx,
        )
        await _transfer_listings(
            tx,
            uid,
            subject.kept_listing_ids,
            heirs,
            others_to=DELETED_USER_ID,
            rehome=dict.fromkeys(subject.sole_org_ids, placeholder_org_id),
        )
        own_profile = await Profile.prisma(tx).find_unique(where={"userId": uid})
        if own_profile:
            await execute_raw_with_schema(
                _RELABEL_LIBRARY, placeholder_profile, own_profile.id, uid, client=tx
            )


class NobodyTakesOverError(RuntimeError):
    """Nobody is left who could own *workflows* that others still use."""

    def __init__(self, organization_id: str, workflows: int) -> None:
        super().__init__(
            f"Organization {organization_id} has no other owner to take its agents"
        )
        self.workflows = workflows


async def assert_somebody_takes_over(
    user_id: str, organization_id: str, team_id: str
) -> None:
    """Asked before anything of *user_id*'s in the team is stopped, as
    `hand_over_in_org` can only fail then. Somebody else who owns the organization
    always can.

    Raises:
        NobodyTakesOverError: others use workflows of theirs there, and nobody can.
    """
    if await _other_owner(None, user_id, organization_id) is not None:
        return
    plan = await plan_transfer(user_id, organization_id, team_id)
    if plan.graph_ids:
        await _heir(None, user_id, organization_id, team_id, len(plan.graph_ids))


class _TakerWithoutProfileError(Exception):
    """A listing would go to somebody who has no profile yet, so to somebody else than
    was chosen a moment before."""


async def hand_over_in_org(
    user_id: str, organization_id: str, team_id: str | None = None
) -> TransferPlan:
    """Give the agents others in the org use to someone there, as a member
    is removed from it, or from *team_id* there (see the module docstring).
    Returns what went over.

    Raises:
        NobodyTakesOverError: nobody is left who could take it, although somebody was
            when `assert_somebody_takes_over` asked. Nothing went over.
        ConflictError: whoever takes it changed twice meanwhile. Nothing went over.
    """
    for _ in range(HAND_OVER_TRIES):
        try:
            return await _hand_over_in_org(user_id, organization_id, team_id)
        except _TakerWithoutProfileError:
            logger.info(f"Whoever takes over from user {user_id} changed meanwhile")
    raise ConflictError(PEOPLE_CHANGED)


async def _hand_over_in_org(
    user_id: str, organization_id: str, team_id: str | None
) -> TransferPlan:
    plan = await plan_transfer(user_id, organization_id, team_id)
    # Leaving the organization, their listings there of workflows a team or
    # the organization itself owns stay with those workflows, the org's
    # owner's now, rather than go with the rest of theirs (`org_segment`).
    kept = (
        []
        if team_id is not None
        else [
            row["id"]
            for row in await query_raw_with_schema(
                _LISTINGS_OF_ORG_WORKFLOWS, user_id, organization_id
            )
        ]
    )
    if not plan.graph_ids and not kept:
        return plan
    owner_now = await _other_owner(None, user_id, organization_id) if kept else None
    if owner_now is not None:
        # A listing names its creator's profile: the owner gets their default
        # one first, if account setup never made it.
        await ensure_user_profile(owner_now.userId)
    await _give_heirs_profiles(user_id, plan.graph_ids, plan.listing_ids)
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        if plan.graph_ids:
            heirs = await _hand_over_in_orgs(tx, user_id, plan.graph_ids)
            await _transfer_listings(
                tx,
                user_id,
                plan.listing_ids,
                heirs,
                others_to=None,
                takers_may_change=True,
            )
        if kept:
            owner = await _heir(tx, user_id, organization_id, None, len(kept))
            await _transfer_listings(
                tx,
                user_id,
                kept,
                {},
                others_to=owner.user_id,
                takers_may_change=True,
            )
    clear_store_caches_quietly()
    return plan


async def hand_over_from_leaving_org(
    user_id: str, organization_id: str, *, hold: SoleOrgsHold | None = None
) -> TransferPlan:
    """Take what something outside *organization_id* uses, of a member's
    there, out of it as it goes with another account: to the member's own
    personal org and its default team, still theirs, with their listings of
    it under a slug free there and the grants that open it to someone outside
    the organization. Their account stays, so they keep what they made; the
    "deleted user" account takes only an erased account's own (`_transfer`).
    Not to someone in the organization, as a removal hands it over
    (`hand_over_in_org`): the one active there is the account it goes with.
    The clean-up migration 20261222120000_fill_rows_the_rollout_left moves
    what an erasure without the other-members step left to the same place, by
    a broader rule: any store listing version or grant still on a workflow
    keeps it. A workflow another member's runs as a sub-workflow counts as
    used outside once that one has left, so the caller hands over everyone's
    until nothing more goes (`other_members._hand_over_all`). Returns what
    went over; the caller clears the store caches once it has handed over
    everyone's (`clear_store_caches_quietly`). *hold* runs first in the
    move's transaction: erasure's check that the organization still goes
    with the account."""
    rows = await query_raw_with_schema(
        _LEAVING_MEMBER_GRAPHS_OTHERS_USE,
        user_id,
        organization_id,
        AgentExecutorBlock().id,
    )
    graph_ids = [row["id"] for row in rows]
    if not graph_ids:
        return TransferPlan()
    listings = await query_raw_with_schema(_KEPT_LISTINGS, user_id, graph_ids)
    plan = TransferPlan(
        graph_ids=graph_ids, listing_ids=[row["id"] for row in listings]
    )
    home_org_id, home_team_id = await personal_org_tenancy(user_id)
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        if hold is not None:
            await hold(tx)
        await move_graphs_out_of_orgs(
            plan.graph_ids,
            from_user_id=user_id,
            leaving=[organization_id],
            to_user_id=user_id,
            to_organization_id=home_org_id,
            to_team_id=home_team_id,
            tx=tx,
        )
        await execute_raw_with_schema(
            _GRANTS_FOLLOW, home_org_id, plan.graph_ids, organization_id, client=tx
        )
        # Still theirs, so a submission waiting for review stays.
        await _transfer_listings(
            tx,
            user_id,
            plan.listing_ids,
            {},
            others_to=user_id,
            rehome={organization_id: home_org_id},
            withdraw_pending=False,
        )
    return plan


async def _transfer_listings(
    tx: Prisma,
    user_id: str,
    listing_ids: list[str],
    heirs: dict[str, str],
    *,
    others_to: str | None,
    rehome: dict[str, str] | None = None,
    withdraw_pending: bool = True,
    takers_may_change: bool = False,
) -> None:
    """Each listing to whoever took its agent, else to *others_to* (or kept,
    when None), under a slug free both among their listings and in the org it
    ends up in; one in an org *rehome* names moves, with its versions, to the
    org it maps that one to. A submission still waiting for review is
    withdrawn, unless *withdraw_pending* is False. With *takers_may_change*, raises
    `_TakerWithoutProfileError` for the caller to choose again."""
    await query_raw_with_schema(_LOCK_KEPT_LISTINGS, listing_ids, user_id, client=tx)
    listings = await StoreListing.prisma(tx).find_many(
        where={"id": {"in": listing_ids}, "owningUserId": user_id}
    )
    takers = {
        taker
        for listing in listings
        if (taker := heirs.get(listing.agentGraphId, others_to))
    }
    if (
        takers_may_change
        and takers
        and len(takers)
        > await Profile.prisma(tx).count(where={"userId": {"in": list(takers)}})
    ):
        raise _TakerWithoutProfileError()
    moved: dict[str, list[str]] = {}
    for listing in listings:
        owner = heirs.get(listing.agentGraphId, others_to)
        if owner is None:
            continue
        org_id = (rehome or {}).get(listing.owningOrgId, listing.owningOrgId)
        slug = await _free_slug(tx, listing.slug, listing.id, owner, org_id)
        await execute_raw_with_schema(
            _TRANSFER_LISTING, owner, org_id, slug, listing.id, user_id, client=tx
        )
        if org_id != listing.owningOrgId:
            moved.setdefault(org_id, []).append(listing.id)
    if listing_ids and withdraw_pending:
        await execute_raw_with_schema(_WITHDRAW_PENDING, listing_ids, client=tx)
    for org_id, rehomed in moved.items():
        await execute_raw_with_schema(_REHOME_VERSIONS, org_id, rehomed, client=tx)


class _Heir(BaseModel):
    """Who takes an org's or team's agents over from the account."""

    user_id: str
    # The org's owner, joining a team nobody else is left in.
    joins_team: bool = False
    # The team is archived, so the agents move to the org's home.
    leaves_team: bool = False


async def _give_heirs_profiles(
    user_id: str,
    graph_ids: list[str],
    listing_ids: list[str],
    *,
    leaving: list[str] | None = None,
) -> None:
    """A listing names its creator's profile, so whoever takes a listed agent over in
    an org gets their default one first, if account setup never made it. Before the
    transfer's transaction, which a taken username would end; it decides again who
    takes them, and stops if they have none (`_TakerWithoutProfileError`)."""
    if not listing_ids:
        return
    listings = await StoreListing.prisma().find_many(where={"id": {"in": listing_ids}})
    listed = {listing.agentGraphId for listing in listings}
    places = await _by_place(None, user_id, graph_ids, leaving or [])
    for (organization_id, team_id), there in places.items():
        if listed.isdisjoint(there):
            continue
        heir = await _heir(None, user_id, organization_id, team_id, len(there))
        await ensure_user_profile(heir.user_id)


async def _by_place(
    client: Prisma | None, user_id: str, graph_ids: list[str], leaving: list[str]
) -> dict[tuple[str, str | None], list[str]]:
    """Those of *graph_ids* that stay in an org, by the org and team they are in."""
    places: dict[tuple[str, str | None], list[str]] = {}
    for row in await query_raw_with_schema(
        _GRAPHS_IN_ORGS, user_id, graph_ids, leaving, client=client
    ):
        places.setdefault((row["organizationId"], row["teamId"]), []).append(row["id"])
    return places


async def _hand_over_in_orgs(
    tx: Prisma, uid: str, graph_ids: list[str], *, leaving: list[str] | None = None
) -> dict[str, str]:
    """Give the shared agents that stay in an org to someone there (see the
    module docstring), with the account's library entries for them; those in
    the orgs *leaving* names, which go with the account, stay with it. Returns
    who took each agent."""
    places = await _by_place(tx, uid, graph_ids, leaving or [])
    heirs: dict[str, str] = {}
    for (organization_id, team_id), graph_ids in places.items():
        heir = await _heir(tx, uid, organization_id, team_id, len(graph_ids))
        if heir.joins_team and team_id is not None:
            await TeamMember.prisma(tx).upsert(
                where={"teamId_userId": {"teamId": team_id, "userId": heir.user_id}},
                data={
                    "create": {"teamId": team_id, "userId": heir.user_id},
                    "update": {"status": "ACTIVE"},
                },
            )
        await hand_over_graphs_in_org(
            graph_ids,
            from_user_id=uid,
            to_user_id=heir.user_id,
            organization_id=organization_id,
            team_id=team_id,
            to_org_home=heir.leaves_team,
            tx=tx,
        )
        await execute_raw_with_schema(
            _LIBRARY_TO_HEIR,
            heir.user_id,
            uid,
            graph_ids,
            organization_id,
            team_id,
            heir.leaves_team,
            client=tx,
        )
        heirs.update(dict.fromkeys(graph_ids, heir.user_id))
    return heirs


async def _heir(
    client: Prisma | None,
    user_id: str,
    organization_id: str,
    team_id: str | None,
    workflows: int,
) -> _Heir:
    """Who takes over *workflows* of *user_id*'s there. Raises `NobodyTakesOverError`
    when they are the org's owner and nobody else is left in the team."""
    owner = await _other_owner(client, user_id, organization_id)
    team = (
        await Team.prisma(client).find_unique(where={"id": team_id})
        if team_id is not None
        else None
    )
    if team is not None and team.archivedAt is None:
        # Somebody in it first: the org's owner may be the one who leaves it.
        candidates = await _team_members_who_can_own(
            client, user_id, organization_id, team.id
        )
        if owner is not None and owner.userId in candidates:
            return _Heir(user_id=owner.userId)
        admins = [member for member, is_admin in candidates.items() if is_admin]
        if candidates:
            return _Heir(user_id=(admins or list(candidates))[0])
    if owner is None:
        # Preflight refuses to erase the only owner of an org others are in.
        raise NobodyTakesOverError(organization_id, workflows)
    if team is not None and team.archivedAt is None:
        return _Heir(user_id=owner.userId, joins_team=True)
    return _Heir(user_id=owner.userId, leaves_team=team_id is not None)


async def _other_owner(
    client: Prisma | None, user_id: str, organization_id: str
) -> OrgMember | None:
    """The organization's active owner other than *user_id*, through *client*
    (the global one when None)."""
    return await OrgMember.prisma(client).find_first(
        where={
            "orgId": organization_id,
            "isOwner": True,
            "status": "ACTIVE",
            "userId": {"not": user_id},
        }
    )


async def _team_members_who_can_own(
    tx: Prisma | None, user_id: str, organization_id: str, team_id: str
) -> dict[str, bool]:
    """The team's other active members, active in the organization too,
    longest-standing first, each with whether they are its admin."""
    members = await TeamMember.prisma(tx).find_many(
        where={"teamId": team_id, "status": "ACTIVE", "userId": {"not": user_id}},
        order=[{"joinedAt": "asc"}, {"userId": "asc"}],
    )
    in_org = {
        member.userId
        for member in await OrgMember.prisma(tx).find_many(
            where={
                "orgId": organization_id,
                "status": "ACTIVE",
                "userId": {"in": [m.userId for m in members]},
            }
        )
    }
    return {
        member.userId: member.isAdmin for member in members if member.userId in in_org
    }


async def _free_slug(
    tx: Prisma, slug: str, listing_id: str, owner_id: str, org_id: str
) -> str:
    """The listing's slug, or the first `slug-N` free both among *owner_id*'s
    listings and in the org it ends up in: slugs are unique per creator and per
    org."""
    candidate, n = slug, 2
    while await StoreListing.prisma(tx).find_first(
        where={
            "slug": candidate,
            "OR": [{"owningUserId": owner_id}, {"owningOrgId": org_id}],
            "NOT": [{"id": listing_id}],
        }
    ):
        candidate, n = f"{slug}-{n}", n + 1
    return candidate


async def _placeholder() -> tuple[str, str, str | None]:
    """The placeholder account's Profile ID, and its personal org and that
    org's default team, all made on first use: the org takes what leaves the
    orgs deleted with the account."""
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        profile_id = await ensure_deleted_user(tx)
    organization_id, team_id = await personal_org_tenancy(DELETED_USER_ID)
    return profile_id, organization_id, team_id


async def _count_relabel(user_id: str) -> int:
    rows = await query_raw_with_schema(_COUNT_RELABEL, user_id)
    return int(rows[0]["n"]) if rows else 0


def _report(counts: dict[str, int], dry_run: bool) -> StepReport:
    return StepReport(
        name="shared_agents",
        status=StepStatus.WOULD_DO if dry_run else StepStatus.DONE,
        counts=counts,
    )
