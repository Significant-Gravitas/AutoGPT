import re
from pathlib import Path

import pytest
import pytest_asyncio

from backend.data.db import prisma
from backend.data.org_migration import ensure_personal_org
from backend.util.testing import MIGRATIONS, migration_sql, sql_statements


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    """Postgres only. A test that ran earlier in the session may have started
    the real server, which connected the client and disconnects it."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    try:
        yield None
    finally:
        if connected_here and prisma.is_connected():
            await prisma.disconnect()


_SEARCH_PATH_FUNCTIONS = {
    "sync_library_agent_scope_key",
    "personal_routine_organization",
    "enforce_live_tenant_resource_owner",
    "lock_org_member_tenancy_change",
    "lock_team_member_tenancy_change",
    "enforce_store_listing_version_tenancy",
    "enforce_agent_graph_grant_tenancy",
    "enforce_owned_library_agent_tenancy",
    "lock_expert_workflow_graph",
    "enforce_live_team_member_owner",
    "enforce_workspace_artifact_scope",
    "enforce_workspace_folder_scope",
    "enforce_shared_workspace_file_scope",
    "enforce_alert_condition_scope",
}


# The branch's organization migrations, as the later steps of the landing hold
# them (base keys and views, then data steps 1 to 4) beside the two that stay
# on the branch. Steps 3 and 4 are 20261222120000 to 20261222120400, cut into
# files that each hold a lock for the least time.
_BASE_KEYS_AND_VIEWS = "20261219120000_base_keys_and_views"
_DATA_STEP_2 = "20261219140000_data_step_2"
_ROLLOUT_FILL = "20261222120000_fill_rows_the_rollout_left"
_OWNER_KEYS_MERGE = "20261222120100_skill_owner_keys_merge"
_OWNER_KEYS_REWRITE = "20261222120101_skill_owner_keys_rewrite"
_SCOPE_KEY_REQUIRED = "20261222120200_library_agent_scope_key_required"
_GENERAL_TEAM = "20261222120201_general_team"
_GUARDS = "20261222120202_tenancy_guards"
_TENANCY_KEYS_VALIDATE = "20261222120300_tenancy_keys_validate"
_DROP_ROLLOUT_TRIGGERS = "20261222120400_drop_rollout_triggers"
_RELEASE_D = "20261222120000_"


def _sql(migration: str) -> str:
    return migration_sql(migration)


def _base_files() -> list[Path]:
    """The base's keys and views with the files cut from it: its scope-key
    fill, one file per unique key and the validation of its foreign keys."""
    return sorted(
        path / "migration.sql"
        for path in MIGRATIONS.iterdir()
        if path.name.startswith(("20261219115900_", "202612191200", "202612191201"))
    )


def _base_sql() -> str:
    return "".join(path.read_text(encoding="utf-8") for path in _base_files())


def test_no_base_step_holds_up_the_apps_writes() -> None:
    """Each unique key is built CONCURRENTLY as its file's only statement, and
    every other base file waits a bounded time for each lock it takes."""
    keys = [path for path in _base_files() if "CREATE UNIQUE INDEX" in path.read_text()]
    assert len(keys) == 11
    for path in keys:
        statements = sql_statements(path.read_text(encoding="utf-8"))
        assert len(statements) == 1, path
        assert statements[0].startswith("CREATE UNIQUE INDEX CONCURRENTLY"), path
    for path in set(_base_files()) - set(keys):
        assert "SET LOCAL lock_timeout" in path.read_text(encoding="utf-8"), path
    base = _sql(_BASE_KEYS_AND_VIEWS)
    assert "CREATE UNIQUE INDEX" not in base
    assert "VALIDATE CONSTRAINT" not in base


def _landing_files() -> list[Path]:
    """Every file of the landing: the migrations from the base's scope-key fill
    on, through 20261222120400_drop_rollout_triggers. A later one, such as
    20261223120000_org_customer_setup, isn't part of it."""
    return sorted(
        path / "migration.sql"
        for path in MIGRATIONS.iterdir()
        if path.is_dir() and "20261219115900_" <= path.name <= _DROP_ROLLOUT_TRIGGERS
    )


def _release_d_files() -> list[Path]:
    return [path for path in _landing_files() if path.parent.name >= _RELEASE_D]


def test_every_landing_file_bounds_its_lock_waits() -> None:
    """A key built or dropped CONCURRENTLY takes no lock that holds up a read
    or a write, and is its file's only statement (Prisma would otherwise put
    it in a transaction, where it can't run). Every other file sets a lock
    timeout: a file that is one transaction with SET LOCAL (inside its retry,
    for one that closes a table to writes: see migration_lock_retry_test), and
    a file that commits between batches, one DO block, again after each
    COMMIT (a setting made inside the block ends there). Such a block sets no
    statement timeout, which it could not arm."""
    files = _landing_files()
    assert len(files) >= 45
    for path in files:
        sql = path.read_text(encoding="utf-8")
        if "INDEX CONCURRENTLY" in sql:
            statements = sql_statements(sql)
            assert len(statements) == 1, path
            assert statements[0].startswith(
                ("CREATE UNIQUE INDEX CONCURRENTLY", "DROP INDEX CONCURRENTLY")
            ), path
            continue
        if "COMMIT;" in sql:
            assert sql.count("set_config('lock_timeout'") >= 2, path
            assert "statement_timeout'" not in sql, path
            continue
        assert "SET LOCAL lock_timeout" in sql, path


def _function(sql: str, name: str) -> str:
    """Function *name*'s definition in *sql*, through the clauses after its
    body."""
    start = sql.index(f"CREATE OR REPLACE FUNCTION {name}(")
    return sql[start : sql.index(";", sql.index("$$ LANGUAGE", start)) + 1]


# Tables where a personal organization's rows move to its default team.
PERSONAL_SLOT_TABLES = (
    "AgentGraph",
    "AgentGraphExecution",
    "AgentPreset",
    "AlertCondition",
    "APIKey",
    "BuilderSearchHistory",
    "ChatSession",
    "Expert",
    "IntegrationWebhook",
    "LibraryAgent",
    "LibraryFolder",
    "PendingHumanReview",
    "StoreListingVersion",
    "UserNotificationBatch",
    "UserWorkspaceFile",
    "UserWorkspaceFolder",
)


def test_migration_enforces_single_live_org_owner_and_invitation() -> None:
    sql = _base_sql()

    assert 'PARTITION BY "orgId"' in sql
    assert '"OrgMember_one_owner_per_org"' in sql
    assert 'WHERE "isOwner" = true' in sql
    assert 'PARTITION BY "orgId", LOWER(email)' in sql
    assert '"OrgInvitation_one_pending_per_email"' in sql


def test_migration_enforces_one_open_transfer_per_resource() -> None:
    sql = _base_sql()

    assert 'PARTITION BY "resourceType", "resourceId"' in sql
    assert '"TransferRequest_one_open_per_resource"' in sql
    assert "status IN ('PENDING', 'SOURCE_APPROVED', 'TARGET_APPROVED')" in sql
    assert "SET status = 'REJECTED'" in sql


def test_migration_keeps_library_scope_key_in_sync() -> None:
    sql = _base_sql()

    assert '"LibraryAgent_userId_agentGraphId_agentGraphVersion_scopeKey_key"' in sql
    assert "CREATE OR REPLACE FUNCTION sync_library_agent_scope_key()" in sql
    assert 'BEFORE INSERT OR UPDATE OF "organizationId", "teamId"' in sql


def test_migration_installs_live_owner_guards_on_durable_resources() -> None:
    sql = _sql(_GUARDS)

    for table in (
        "AgentGraph",
        "LibraryAgent",
        "LibraryFolder",
        "AgentPreset",
        "IntegrationWebhook",
    ):
        assert (
            "CREATE OR REPLACE TRIGGER enforce_live_tenant_owner\n"
            'BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"\n'
            f'ON "{table}" FOR EACH ROW '
            "EXECUTE FUNCTION enforce_live_tenant_resource_owner();" in sql
        ), table
    for table in ("AgentGraphExecution", "ChatSession"):
        assert f'ON "{table}" FOR EACH ROW' not in sql
    assert 'ON "Expert" FOR EACH ROW' in sql
    assert 'ON "APIKey" FOR EACH ROW' in sql
    assert 'ON "TeamMember" FOR EACH ROW' in sql
    assert 'ON "StoreListing" FOR EACH ROW' in sql
    assert 'ON "StoreListingVersion" FOR EACH ROW' in sql
    assert "store listing tenancy must match its graph" in sql
    assert "listing version tenancy must match its graph and listing" in sql


def test_migration_serializes_membership_changes_before_resource_writes() -> None:
    # In release C: they take locks and refuse nothing an older server does.
    sql = _sql("20261219140200_membership_tenancy_locks")

    assert "CREATE OR REPLACE FUNCTION lock_org_member_tenancy_change()" in sql
    assert "CREATE OR REPLACE FUNCTION lock_team_member_tenancy_change()" in sql
    assert "tenancy:org-user:" in sql
    assert "tenancy:team:" in sql
    assert 'PERFORM 1 FROM "User" WHERE id = member_user_id FOR UPDATE' in sql
    assert 'PERFORM 1 FROM "Organization" WHERE id = member_org_id FOR UPDATE' in sql
    assert 'PERFORM 1 FROM "Team" WHERE id = member_team_id FOR UPDATE' in sql
    assert sql.count("CREATE TRIGGER a_lock_live_tenancy_change") == 2


def test_migration_trigger_search_paths_are_repaired_for_the_active_schema() -> None:
    function_names: set[str] = set()
    for migration in (_BASE_KEYS_AND_VIEWS, _GUARDS):
        sql = _sql(migration)
        (names,) = re.findall(
            r"FOREACH function_name IN ARRAY ARRAY\[(.*?)\]", sql, flags=re.DOTALL
        )
        function_names |= set(re.findall(r"'([a-z_]+)'", names))
        assert "current_schema()" in sql
        assert sql.count("ALTER FUNCTION %I.%I() SET search_path = pg_catalog, %I") == 1
        assert "SET search_path = pg_catalog, public, pg_temp" not in sql

    assert function_names == _SEARCH_PATH_FUNCTIONS


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_migrated_trigger_search_paths_match_the_live_schema(
    server, setup_test_user: str
) -> None:
    await ensure_personal_org(setup_test_user)
    # Every one is in the migrations Prisma applies, the guards' too.
    applied = "".join(
        path.read_text(encoding="utf-8") for path in MIGRATIONS.glob("*/migration.sql")
    )
    live = {
        name
        for name in _SEARCH_PATH_FUNCTIONS
        if re.search(rf"CREATE (OR REPLACE )?FUNCTION {name}\(", applied)
    }
    assert live == _SEARCH_PATH_FUNCTIONS
    names_sql = ", ".join(f"'{name}'" for name in sorted(live))
    rows = await prisma.query_raw(
        f"""
        SELECT p.proname, p.proconfig, current_schema() AS schema_name
        FROM pg_proc AS p
        JOIN pg_namespace AS n ON n.oid = p.pronamespace
        WHERE n.nspname = current_schema()
          AND p.pronargs = 0
          AND p.proname IN ({names_sql})
        """
    )

    assert {row["proname"] for row in rows} == live
    schema_names = {row["schema_name"] for row in rows}
    assert len(schema_names) == 1
    expected = f"search_path=pg_catalog, {schema_names.pop()}, pg_temp"
    assert all(expected in row["proconfig"] for row in rows)

    org_members = await prisma.orgmember.count(where={"userId": setup_test_user})
    team_members = await prisma.teammember.count(where={"userId": setup_test_user})
    assert org_members >= 1
    assert team_members >= 1


_FILL_OWNER_ORGANIZATION = "20261219125901_expert_and_listing_rows_take_an_organization"


def test_rows_an_older_server_writes_take_an_organization_before_data_step_1() -> None:
    """An expert, expert pod or skill listing an older server writes during the
    rollout takes its owner's organization from a trigger that stands before
    data step 1 fills the rows already there, runs first on its table, and
    goes in 20261222120400_drop_rollout_triggers, after the guards."""
    sql = _sql(_FILL_OWNER_ORGANIZATION)
    step_4 = _sql(_DROP_ROLLOUT_TRIGGERS)

    assert _FILL_OWNER_ORGANIZATION < "20261219130000_data_step_1"
    assert "a00_fill_owner_organization" < "a0_normalize_personal_team"
    assert 'IF NEW."organizationId" IS NOT NULL THEN' in sql
    for table in ("Expert", "ExpertPod", "SkillListing"):
        assert (
            f'CREATE TRIGGER a00_fill_owner_organization\nBEFORE INSERT ON "{table}"'
            in sql
        )
        assert (
            f'DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "{table}";'
            in step_4
        )
    assert "DROP FUNCTION IF EXISTS fill_owner_organization();" in step_4


def test_validation_lock_migration_removes_the_legacy_root_name_index() -> None:
    drop = 'DROP INDEX CONCURRENTLY IF EXISTS "UserWorkspaceFolder_workspaceId_name_root_key"'
    assert drop in _sql("20261222120002_drop_workspace_folder_root_name_key")
    assert "UserWorkspaceFolder_workspaceId_name_root_key" not in _sql(
        _BASE_KEYS_AND_VIEWS
    )


def test_workspace_migration_enforces_exact_sources_folders_and_shares() -> None:
    sql = _sql(_GUARDS)

    assert "workspace artifact session scope mismatch" in sql
    assert "workspace artifact execution scope mismatch" in sql
    assert "workspace artifact folder scope mismatch" in sql
    assert "workspace folder parent scope mismatch" in sql
    assert "shared workspace file scope mismatch" in sql
    for function in (
        "enforce_workspace_artifact_scope",
        "enforce_workspace_folder_scope",
        "enforce_shared_workspace_file_scope",
    ):
        assert "SET search_path = pg_catalog, platform, pg_temp" in _function(
            sql, function
        )


def test_notification_migration_enforces_listing_team_provenance() -> None:
    sql = _sql(_GUARDS)

    assert 'SELECT "organizationId", "teamId" INTO graph_org_id, graph_team_id' in sql
    assert 'NEW."teamId" IS DISTINCT FROM graph_team_id' in sql
    assert (
        'UPDATE OF "agentGraphId", "agentGraphVersion", "storeListingId", '
        '"organizationId", "teamId"' in sql
    )


def test_notification_migration_allows_lifecycle_after_source_soft_delete() -> None:
    sql = _sql(_GUARDS)

    assert "IF TG_OP = 'UPDATE' OR NEW.\"sourceGraphExecutionId\" IS NULL THEN" in sql
    assert "alert authorization provenance is immutable" in sql


def test_tenancy_validation_writes_share_hot_parent_locks() -> None:
    sql = _function(_sql(_GUARDS), "enforce_live_tenant_resource_owner")

    assert 'FROM "User" WHERE id = owner_user_id FOR SHARE' in sql
    assert "WHERE id = owner_org_id FOR SHARE" in sql
    assert "FOR UPDATE" not in sql


def test_tenant_owner_hardening_validates_terminal_identity_updates() -> None:
    sql = _sql(_GUARDS)
    function = _function(sql, "enforce_live_tenant_resource_owner")

    assert "to_jsonb(OLD)->>'userId'" in function
    assert "to_jsonb(OLD)->>'organizationId'" in function
    assert "to_jsonb(OLD)->>'teamId'" in function
    assert "team-scoped resource requires organization tenancy" in function
    assert "FOR SHARE" in function
    assert "current_schema()" in sql


def test_tenant_integrity_migration_prevents_team_scope_collapse() -> None:
    """Each team key is swapped for one that refuses its team's delete in a
    file of its own, which takes its table's and the team table's ACCESS
    EXCLUSIVE locks only for the swap, then validated in another."""
    swaps = {
        path.parent.name: path.read_text(encoding="utf-8")
        for path in _release_d_files()
        if "_team_key_restricts_" in path.parent.name
    }
    validate = _sql(_TENANCY_KEYS_VALIDATE)
    tables = [
        "ChatSession",
        "AgentGraph",
        "AgentPreset",
        "LibraryAgent",
        "LibraryFolder",
        "Expert",
        "AgentGraphExecution",
        "IntegrationWebhook",
    ]
    assert len(swaps) == len(tables)
    for table in tables:
        (sql,) = [sql for sql in swaps.values() if f'ALTER TABLE "{table}"' in sql]
        assert sql.count("ALTER TABLE") == 1
        assert (
            f'DROP CONSTRAINT IF EXISTS "{table}_teamId_fkey",\n'
            f'  ADD CONSTRAINT "{table}_teamId_fkey"\n'
            '    FOREIGN KEY ("teamId") REFERENCES "Team"("id") '
            "ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;" in sql
        )
        assert (
            f'ALTER TABLE "{table}" VALIDATE CONSTRAINT "{table}_teamId_fkey";'
            in validate
        )
    # The longest scan last.
    assert validate.rstrip().endswith(
        'ALTER TABLE "AgentGraphExecution" VALIDATE CONSTRAINT '
        '"AgentGraphExecution_teamId_fkey";'
    )


def test_release_d_validates_nothing_it_adds_in_the_same_file() -> None:
    """A constraint added NOT VALID, a dropped or replaced key, a column made
    required and a trigger take a lock that holds up the table's reads or
    writes until the file commits; a validation scans a whole table. So no
    file from 20261222120000 on does both."""
    locking = (
        "ADD CONSTRAINT",
        "DROP CONSTRAINT",
        "SET NOT NULL",
        "CREATE OR REPLACE TRIGGER",
        "DROP TRIGGER",
    )
    for path in _release_d_files():
        sql = "\n".join(sql_statements(path.read_text(encoding="utf-8")))
        if "VALIDATE CONSTRAINT" in sql:
            assert not any(word in sql for word in locking), path
        if "NOT VALID" in sql:
            assert "VALIDATE CONSTRAINT" not in sql, path


def test_release_d_cleans_up_before_its_guards() -> None:
    """The clean-up places every workspace row it can before the workspace
    guard makes a row's scope immutable, and fills the library scope key
    before it becomes required; the owner keys merge before they are
    rewritten; the rollout's placing triggers go only once the guards stand."""
    names = [path.parent.name for path in _release_d_files()]
    assert names[0] == _ROLLOUT_FILL
    assert names[-1] == _DROP_ROLLOUT_TRIGGERS
    for earlier, later in (
        (_ROLLOUT_FILL, _OWNER_KEYS_MERGE),
        (_OWNER_KEYS_MERGE, _OWNER_KEYS_REWRITE),
        (_ROLLOUT_FILL, _SCOPE_KEY_REQUIRED),
        (_ROLLOUT_FILL, _GUARDS),
        (_GUARDS, _TENANCY_KEYS_VALIDATE),
        (_GUARDS, _DROP_ROLLOUT_TRIGGERS),
    ):
        assert names.index(earlier) < names.index(later), (earlier, later)
    fill = _sql(_ROLLOUT_FILL)
    for placed in ('UPDATE "UserWorkspaceFile"', 'UPDATE "UserWorkspaceFolder"'):
        assert placed in fill
    assert 'AND NOT file."scopeResolved"' in fill
    assert 'UPDATE "LibraryAgent"' in fill
    assert '"scopeKey" IS NULL' in _sql(_SCOPE_KEY_REQUIRED)
    # One DO block, which commits between batches.
    rewrite = "\n".join(
        line
        for line in _sql(_OWNER_KEYS_REWRITE).splitlines()
        if not line.lstrip().startswith("--")
    ).strip()
    assert rewrite.startswith("DO $rewrite$") and rewrite.endswith("$rewrite$;")
    assert rewrite.count("COMMIT;") == 2
    general = _sql(_GENERAL_TEAM)
    assert "SET LOCAL lock_timeout" in general
    assert general.index("-- From 20261214130000_general_team_name,") < general.index(
        "DO $$"
    )


def test_release_d_analyzes_each_list_it_fills_before_reading_it() -> None:
    """Autovacuum never analyzes a temporary table, and without statistics
    the planner can scan a large table whole for each statement that reads
    the list: each list the clean-up and the owner-key rewrite fill is
    analyzed after it is filled and before anything reads it."""
    fill = _sql(_ROLLOUT_FILL)
    for table in ("gone_organization", "gone_workflow_in_use"):
        filled = fill.index(f"INSERT INTO {table}")
        analyzed = fill.index(f"ANALYZE {table};")
        read = fill.index(f'(SELECT "id" FROM {table})', filled)
        assert filled < analyzed < read, table
    rewrite = _sql(_OWNER_KEYS_REWRITE)
    assert (
        rewrite.index("CREATE UNIQUE INDEX ON short_owner_keys_to_rewrite")
        < rewrite.index("ANALYZE short_owner_keys_to_rewrite;")
        < rewrite.index("FROM short_owner_keys_to_rewrite AS batch")
    )


def test_personal_slot_migration_normalizes_every_tenant_table() -> None:
    sql = _sql(_DATA_STEP_2)

    for table in PERSONAL_SLOT_TABLES:
        assert f"'{table}'" in sql or f'"{table}"' in sql, table
    assert sql.count("CREATE TRIGGER a0_normalize_personal_team") == 2
    assert 'BEFORE INSERT OR UPDATE OF "organizationId", "teamId"' in sql
    assert (
        'BEFORE INSERT OR UPDATE OF "organizationId", "teamId", "teamIdRestriction"'
        in sql
    )
    assert (
        'ON "APIKey" FOR EACH ROW EXECUTE FUNCTION normalize_personal_api_key_team()'
        in sql
    )
    assert "DROP TRIGGER IF EXISTS a0_normalize_personal_team" in sql
    assert "current_schema()" in sql
    assert "SET search_path = pg_catalog, %I, pg_temp" in sql
