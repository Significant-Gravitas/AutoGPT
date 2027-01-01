"""The account's rows, last, in one transaction.

Most tables cascade from `User`. This deletes, before it, the rows that would
block that delete or survive it: rows with a user ID and no foreign key, grants
on its workflows, and leftover webhook rows; and after it, the orgs only this
account belongs to, whose teams its workflows would otherwise hold. The auth
identity goes in the same transaction as the `User` row, so the
orphan-healing job (`heal_orphaned_auth_identities`) never sees an identity
without its account and re-creates it. A run or chat of another org that
names a team of one of those orgs leaves that team first, in the same
transaction, as the team's delete would otherwise be refused, and becomes
private.

Kept on purpose:
- The credit ledger (`CreditTransaction`), a billing record kept for six
  years, with its user ID: `ledger.py` strips the personal content from its
  metadata, in the same transaction.
- `PlatformCostLog` (our provider costs): the foreign key nulls its user ID.
- `SubscriptionTrialClaim`: hashes that stop a re-signup from claiming a
  second trial; they carry no account ID.
- `AuditLog` rows of shared orgs the account acted in. Those that only name it, as the
  colleague somebody asked to take a routine over, stay without it.
"""

from pydantic import BaseModel

from backend.data.account_erasure.ledger import count_unscrubbed, scrub_ledger
from backend.data.account_erasure.models import (
    ERASURE_TRANSACTION_TIMEOUT,
    StepReport,
    StepStatus,
    Subject,
)
from backend.data.account_erasure.skills_cache import delete_skills_cache
from backend.data.account_erasure.sole_orgs import hold_sole_orgs
from backend.data.customer_setup_owner import IS_SETUP_OF_ACCOUNT
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.data.organization_access import lock_account_orgs
from backend.data.user import _invalidate_user_caches

# Executions hold most of an active account's rows (node executions and their
# inputs and outputs), so they go first, in batches, outside the transaction.
# Only its own: an agent another account has run went to the "deleted user"
# account (`shared_agents.py`) with those runs.
_EXECUTIONS = """
    FROM {schema_prefix}"AgentGraphExecution" e
   WHERE e."userId" = $1
"""
_EXECUTION_BATCH = 200
# A run or chat of another org naming a team of an org that goes with the
# account ($1). No trigger checks either table's team against its org, and
# each team key refuses the team's delete (ON DELETE RESTRICT). The row stays
# in its own org without that team, and private, so whoever could see it
# through the team can't through the org; in a personal org, its trigger
# (a0_normalize_personal_team) puts it in that org's default team.
_IN_TEAMS_OF_OTHER_ORGS = (
    '"teamId" IN (SELECT "id" FROM {schema_prefix}"Team" '
    'WHERE "orgId" = ANY($1::text[])) '
    'AND NOT ("organizationId" = ANY($1::text[]))'
)
_UNTEAMED = [
    ("other_orgs_runs_unteamed", "AgentGraphExecution"),
    ("other_orgs_chats_unteamed", "ChatSession"),
]


# Somebody else's question whether this account takes a routine over
# (`team_routine_hand_over`). Through the index on the entries' type.
_ASKED_TO_TAKE_OVER = (
    "\"entityType\" = 'TeamRoutineHandOver' AND \"afterJson\"->>'askedUserId' = $1"
)

SqlArg = str | list[str]


class Deletion(BaseModel):
    label: str
    table: str
    condition: str
    args: list[SqlArg]


async def delete_rows(subject: Subject, *, dry_run: bool) -> StepReport:
    deletions = planned_deletions(subject)
    if dry_run:
        counts = {
            "executions": await _count(_EXECUTIONS, [subject.user_id]),
            "credit_transactions_scrubbed": await count_unscrubbed(subject.user_id),
            "hand_overs_unnamed": await _count(
                f'FROM {{schema_prefix}}"AuditLog" WHERE {_ASKED_TO_TAKE_OVER}',
                [subject.user_id],
            ),
        }
        if subject.sole_org_ids:
            for label, table in _UNTEAMED:
                counts[label] = await _count(
                    f'FROM {{schema_prefix}}"{table}" WHERE {_IN_TEAMS_OF_OTHER_ORGS}',
                    [subject.sole_org_ids],
                )
        for deletion in deletions:
            counts[deletion.label] = await _count(
                f'FROM {{schema_prefix}}"{deletion.table}" WHERE {deletion.condition}',
                deletion.args,
            )
        return StepReport(name="database", status=StepStatus.WOULD_DO, counts=counts)

    counts = {"executions": await _delete_executions(subject.user_id)}
    async with transaction(timeout=ERASURE_TRANSACTION_TIMEOUT) as tx:
        # A customer setup is saved for the account under this lock, and not
        # once its erasure has begun, so none can slip in behind the deletion.
        # It sets the transaction's isolation level, so it comes first.
        await lock_account_orgs(tx, subject.user_id)
        # The orgs below go only while they are still the account's alone.
        await hold_sole_orgs(tx, subject)
        if subject.sole_org_ids:
            for label, table in _UNTEAMED:
                counts[label] = await execute_raw_with_schema(
                    f'UPDATE {{schema_prefix}}"{table}" '
                    'SET "teamId" = NULL, "visibility" = \'PRIVATE\' '
                    f"WHERE {_IN_TEAMS_OF_OTHER_ORGS}",
                    subject.sole_org_ids,
                    client=tx,
                )
        counts["credit_transactions_scrubbed"] = await scrub_ledger(
            subject.user_id, client=tx
        )
        counts["hand_overs_unnamed"] = await execute_raw_with_schema(
            'UPDATE {schema_prefix}"AuditLog" '
            'SET "afterJson" = "afterJson" - \'askedUserId\' '
            f"WHERE {_ASKED_TO_TAKE_OVER}",
            subject.user_id,
            client=tx,
        )
        for deletion in deletions:
            counts[deletion.label] = await execute_raw_with_schema(
                f'DELETE FROM {{schema_prefix}}"{deletion.table}" '
                f"WHERE {deletion.condition}",
                *deletion.args,
                client=tx,
            )
    await _invalidate_user_caches(subject.user_id, subject.email)
    counts["skill_cache_entries"] = await delete_skills_cache(subject.user_id)
    return StepReport(name="database", status=StepStatus.DONE, counts=counts)


def planned_deletions(subject: Subject) -> list[Deletion]:
    """In order: everything that references the account without cascading,
    the auth identity and the account, then its sole orgs. The orgs go last:
    the account's workflows, library entries and experts in an org's teams
    block deleting the teams (ON DELETE RESTRICT), and the account's delete
    takes them. What the orgs' teams keep of the account's own workflows would
    block that delete, so it goes before the account."""
    return [
        *_by_user(subject.user_id, _BEFORE_ORGS),
        *_invitation_deletions(subject),
        _customer_setup_deletion(subject),
        *_by_user(subject.user_id, _BEFORE_ACCOUNT),
        _verification_deletion(subject),
        *_sole_org_holdings(subject.sole_org_ids),
        *_by_user(subject.user_id, _LAST),
        *_sole_org_deletions(subject.sole_org_ids),
    ]


# (label, table, condition on $1 = the user ID)
_BEFORE_ORGS = [
    ("kv_data", "AgentNodeExecutionKeyValueData", '"userId" = $1'),
    ("refund_requests", "CreditRefundRequest", '"userId" = $1'),
    ("private_embeddings", "UnifiedContentEmbedding", '"userId" = $1'),
    # Its chats, deleted here rather than left to the account's cascade: a
    # database can lack that foreign key (dev did, 11 Nov 2026), and then
    # chats outlive the account and the search backfill re-indexes their
    # titles. Messages, shared files, links and background tasks cascade
    # from the session. In the same transaction as the embeddings, so the
    # backfill never sees a session without its embedding.
    ("chat_sessions", "ChatSession", '"userId" = $1'),
    # The account's own stored credentials in shared orgs; those in its sole
    # orgs go with the org. Team and org credentials stay.
    (
        "personal_credentials",
        "IntegrationCredential",
        '"ownerType" = \'USER\' AND "ownerId" = $1',
    ),
]
_BEFORE_ACCOUNT = [
    # Grants on its workflows block their delete with ON DELETE RESTRICT.
    # Those in its sole orgs would go with the orgs, which now go after it.
    (
        "graph_grants",
        "AgentGraphGrant",
        (
            '"agentGraphId" IN (SELECT "id" FROM {schema_prefix}"AgentGraph" '
            'WHERE "userId" = $1)'
        ),
    ),
    # These would cascade from the account too, but they reference its agent
    # graphs and library folders with ON DELETE RESTRICT; deleting them first
    # keeps the cascade from depending on trigger order.
    ("library_agents", "LibraryAgent", '"userId" = $1'),
    # A preset's saved inputs point at it with ON DELETE SET NULL, so the
    # preset's delete would leave them, inputs and all, with no owner.
    (
        "preset_inputs",
        "AgentNodeExecutionInputOutput",
        (
            '"agentPresetId" IN (SELECT "id" FROM {schema_prefix}"AgentPreset" '
            'WHERE "userId" = $1)'
        ),
    ),
    ("presets", "AgentPreset", '"userId" = $1'),
    # Its notification batches cascade from the account, but their events
    # point at them with ON DELETE SET NULL and would stay, data and all.
    (
        "notification_events",
        "NotificationEvent",
        (
            '"userNotificationBatchId" IN (SELECT "id" FROM '
            '{schema_prefix}"UserNotificationBatch" WHERE "userId" = $1)'
        ),
    ),
    ("webhooks", "IntegrationWebhook", '"userId" = $1'),
]
_LAST = [
    # Cascades to its sessions and linked sign-in accounts.
    ("auth_identity", "UserAuthIdentity", '"id" = $1'),
    ("user", "User", '"id" = $1'),
]


def _by_user(user_id: str, rows: list[tuple[str, str, str]]) -> list[Deletion]:
    return [
        Deletion(label=label, table=table, condition=condition, args=[user_id])
        for label, table, condition in rows
    ]


def _invitation_deletions(subject: Subject) -> list[Deletion]:
    """Invitations to this account into other orgs and teams, by ID or by
    the email they were sent to, and those it sent that nobody has answered, which
    removing it from the org would revoke."""
    condition = '"targetUserId" = $1'
    args: list[SqlArg] = [subject.user_id]
    if subject.email:
        condition += ' OR LOWER("email") = LOWER($2)'
        args.append(subject.email)
    unanswered = (
        '"invitedByUserId" = $1 AND "acceptedAt" IS NULL AND "revokedAt" IS NULL'
    )
    tables = (("org_invitations", "OrgInvitation"), ("team_invitations", "TeamInvite"))
    return [
        *(
            Deletion(label=label, table=table, condition=condition, args=args)
            for label, table in tables
        ),
        *(
            Deletion(
                label=f"sent_{label}",
                table=table,
                condition=unanswered,
                args=[subject.user_id],
            )
            for label, table in tables
        ),
    ]


def _customer_setup_deletion(subject: Subject) -> Deletion:
    """A team plan an admin set up for this account that still waits for it:
    one it claimed, or one nobody claimed that was saved under the address it
    proved is its own. One under an address it never proved, or that another
    account claimed, is someone else's and stays. Runs while the account and
    its sign-in identity, which say so, are still there."""
    return Deletion(
        label="org_customer_setups",
        table="OrgCustomerSetup",
        condition=IS_SETUP_OF_ACCOUNT,
        args=[subject.user_id],
    )


def _verification_deletion(subject: Subject) -> Deletion:
    """Better Auth's verification rows of the account: reset links hold its
    ID as the value, and the sign-up and verification email cooldowns
    (`auth-email-cooldown.ts`) name its address after the kind, as
    `verify-email:<email>`. The cooldowns expire within minutes, but carry
    the email until Better Auth clears them."""
    condition = '"value" = $1'
    args: list[SqlArg] = [subject.user_id]
    if subject.email:
        condition += (
            ' OR RIGHT(LOWER("identifier"), LENGTH($2::text) + 1) '
            "= ':' || LOWER($2::text)"
        )
        args.append(subject.email)
    return Deletion(
        label="auth_verifications",
        table="UserAuthVerification",
        condition=condition,
        args=args,
    )


# The workflows a team or the organization itself owns, in orgs $1. The
# schema prefix stays a placeholder for execute_raw_with_schema.
_SHARED_GRAPHS_OF_ORGS = (
    'SELECT "id" FROM {schema_prefix}"AgentGraph" '
    'WHERE "organizationId" = ANY($1::text[]) AND "userId" IS NULL'
)


def _sole_org_holdings(org_ids: list[str]) -> list[Deletion]:
    """The experts and library entries owned by orgs only this account
    belongs to, or by their teams. They name no person, so they don't go with
    the account, and they would refuse the delete of their team, and of any
    workflow of the account's they name."""
    if not org_ids:
        return []
    ids: list[SqlArg] = [org_ids]
    return [
        # What is installed on them cascades.
        Deletion(
            label="org_team_experts",
            table="Expert",
            condition=""""organizationId" = ANY($1::text[]) AND "ownerType" = 'TEAM'""",
            args=ids,
        ),
        # Whatever they name: a workflow others use left with the account
        # (`shared_agents`).
        Deletion(
            label="org_library_agents",
            table="LibraryAgent",
            condition='"organizationId" = ANY($1::text[]) AND "userId" IS NULL',
            args=ids,
        ),
    ]


def _sole_org_deletions(org_ids: list[str]) -> list[Deletion]:
    """Orgs only this account belongs to. Their ledger and transfer rows would
    refuse the delete; everything else of theirs (teams, members, stored
    integration credentials, balance, profile) cascades."""
    if not org_ids:
        return []
    ids: list[SqlArg] = [org_ids]
    return [
        # What the org, or one of its teams, owns names no person, so it
        # didn't go with the account: it goes with the org. Its entries,
        # presets and grants first, as they refuse their workflow's delete.
        Deletion(
            label="org_shared_library_agents",
            table="LibraryAgent",
            condition=f'"agentGraphId" IN ({_SHARED_GRAPHS_OF_ORGS})',
            args=ids,
        ),
        Deletion(
            label="org_shared_preset_inputs",
            table="AgentNodeExecutionInputOutput",
            condition=(
                '"agentPresetId" IN (SELECT "id" FROM {schema_prefix}"AgentPreset" '
                f'WHERE "agentGraphId" IN ({_SHARED_GRAPHS_OF_ORGS}))'
            ),
            args=ids,
        ),
        Deletion(
            label="org_shared_presets",
            table="AgentPreset",
            condition=f'"agentGraphId" IN ({_SHARED_GRAPHS_OF_ORGS})',
            args=ids,
        ),
        Deletion(
            label="org_shared_graph_grants",
            table="AgentGraphGrant",
            condition=f'"agentGraphId" IN ({_SHARED_GRAPHS_OF_ORGS})',
            args=ids,
        ),
        Deletion(
            label="org_shared_graphs",
            table="AgentGraph",
            condition='"organizationId" = ANY($1::text[]) AND "userId" IS NULL',
            args=ids,
        ),
        Deletion(
            label="org_credit_transactions",
            table="OrgCreditTransaction",
            condition='"orgId" = ANY($1::text[])',
            args=ids,
        ),
        Deletion(
            label="org_transfer_requests",
            table="TransferRequest",
            condition='"sourceOrganizationId" = ANY($1::text[]) '
            'OR "targetOrganizationId" = ANY($1::text[])',
            args=ids,
        ),
        Deletion(
            label="org_audit_logs",
            table="AuditLog",
            condition='"organizationId" = ANY($1::text[])',
            args=ids,
        ),
        Deletion(
            label="organizations",
            table="Organization",
            condition='"id" = ANY($1::text[])',
            args=ids,
        ),
    ]


async def _delete_executions(user_id: str) -> int:
    deleted = 0
    while True:
        batch = await execute_raw_with_schema(
            'DELETE FROM {schema_prefix}"AgentGraphExecution" WHERE "id" IN '
            f'(SELECT e."id" {_EXECUTIONS} LIMIT {_EXECUTION_BATCH})',
            user_id,
        )
        deleted += batch
        if batch < _EXECUTION_BATCH:
            return deleted


async def _count(from_where: str, args: list[SqlArg]) -> int:
    rows = await query_raw_with_schema(f"SELECT COUNT(*)::int AS n {from_where}", *args)
    return int(rows[0]["n"]) if rows else 0
