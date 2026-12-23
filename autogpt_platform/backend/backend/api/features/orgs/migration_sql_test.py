import re
from pathlib import Path

import pytest
import pytest_asyncio

from backend.data.db import prisma
from backend.data.org_migration import ensure_personal_org
from backend.util.testing import DATA_STEPS, MIGRATIONS, migration_sql, sql_statements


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
# on the branch.
_BASE_KEYS_AND_VIEWS = "20261219120000_base_keys_and_views"
_DATA_STEP_2 = "20261219140000_data_step_2"
_DATA_STEP_3 = "20261219150000_data_step_3"
_DATA_STEP_4 = "20261219160000_data_step_4"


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
    on, and the data steps a later release applies."""
    return sorted(
        [
            path / "migration.sql"
            for path in MIGRATIONS.iterdir()
            if path.is_dir() and path.name >= "20261219115900_"
        ]
        + [path / "migration.sql" for path in DATA_STEPS.iterdir() if path.is_dir()]
    )


def test_every_landing_file_bounds_its_lock_waits() -> None:
    """An index built CONCURRENTLY, alone in its file, takes no lock that holds
    up a write. Every other file sets a lock timeout: a file that is one
    transaction with SET LOCAL, and a file that commits between batches, one
    DO block, again after each COMMIT (a setting made inside the block ends
    there). Such a block sets no statement timeout, which it could not arm."""
    files = _landing_files()
    assert len(files) >= 20
    for path in files:
        sql = path.read_text(encoding="utf-8")
        if "INDEX CONCURRENTLY IF NOT EXISTS" in sql:
            assert len(sql_statements(sql)) == 1, path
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
    sql = _sql(_DATA_STEP_4)
    (guarded,) = re.findall(
        r"FOREACH table_name IN ARRAY ARRAY\[(.*?)\]", sql, flags=re.DOTALL
    )

    for table in (
        "AgentGraph",
        "LibraryAgent",
        "LibraryFolder",
        "AgentPreset",
        "IntegrationWebhook",
    ):
        assert f"'{table}'" in guarded
    for table in ("AgentGraphExecution", "ChatSession"):
        assert f"'{table}'" not in guarded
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
    for migration in (_BASE_KEYS_AND_VIEWS, _DATA_STEP_4):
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
    # Data step 4's functions come later, from data_steps/: the live
    # schema has those the migrations Prisma applies create.
    applied = "".join(
        path.read_text(encoding="utf-8") for path in MIGRATIONS.glob("*/migration.sql")
    )
    live = {
        name
        for name in _SEARCH_PATH_FUNCTIONS
        if f"CREATE OR REPLACE FUNCTION {name}(" in applied
    }
    assert live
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
    goes in data step 4."""
    sql = _sql(_FILL_OWNER_ORGANIZATION)
    step_4 = _sql(_DATA_STEP_4)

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
    drop = 'DROP INDEX IF EXISTS "UserWorkspaceFolder_workspaceId_name_root_key"'
    assert drop in _sql(_DATA_STEP_3)
    assert drop not in _sql(_BASE_KEYS_AND_VIEWS)


def test_workspace_migration_enforces_exact_sources_folders_and_shares() -> None:
    sql = _sql(_DATA_STEP_4)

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
    sql = _sql(_DATA_STEP_4)

    assert 'SELECT "organizationId", "teamId" INTO graph_org_id, graph_team_id' in sql
    assert 'NEW."teamId" IS DISTINCT FROM graph_team_id' in sql
    assert (
        'UPDATE OF "agentGraphId", "agentGraphVersion", "storeListingId", '
        '"organizationId", "teamId"' in sql
    )


def test_notification_migration_allows_lifecycle_after_source_soft_delete() -> None:
    sql = _sql(_DATA_STEP_4)

    assert "IF TG_OP = 'UPDATE' OR NEW.\"sourceGraphExecutionId\" IS NULL THEN" in sql
    assert "alert authorization provenance is immutable" in sql


def test_tenancy_validation_writes_share_hot_parent_locks() -> None:
    sql = _function(_sql(_DATA_STEP_4), "enforce_live_tenant_resource_owner")

    assert 'FROM "User" WHERE id = owner_user_id FOR SHARE' in sql
    assert "WHERE id = owner_org_id FOR SHARE" in sql
    assert "FOR UPDATE" not in sql


def test_tenant_owner_hardening_validates_terminal_identity_updates() -> None:
    sql = _sql(_DATA_STEP_4)
    function = _function(sql, "enforce_live_tenant_resource_owner")

    assert "to_jsonb(OLD)->>'userId'" in function
    assert "to_jsonb(OLD)->>'organizationId'" in function
    assert "to_jsonb(OLD)->>'teamId'" in function
    assert "team-scoped resource requires organization tenancy" in function
    assert "FOR SHARE" in function
    assert "current_schema()" in sql


def test_tenant_integrity_migration_prevents_team_scope_collapse() -> None:
    sql = _sql(_DATA_STEP_4)

    for table in (
        "ChatSession",
        "AgentGraph",
        "AgentPreset",
        "LibraryAgent",
        "LibraryFolder",
        "Expert",
        "AgentGraphExecution",
        "IntegrationWebhook",
    ):
        assert f'ALTER TABLE "{table}"' in sql
        assert (
            f'ALTER TABLE "{table}" VALIDATE CONSTRAINT "{table}_teamId_fkey";' in sql
        )
    assert sql.count("ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID") == 8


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
