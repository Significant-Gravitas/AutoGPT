"""The migrations from 20261222120200 to 20261222120400, those that let a team
own an expert (2026122313), and those since, that close a table to writes until they
commit (a column, key or check added, a key or check dropped, a column made
required, a trigger made or dropped) each run their statements in a retry,
as the structure test here requires of each of them that does one of those. A try waits at most half a second for each lock, under
Postgres's 1 s deadlock check; a lock not granted in time rolls the try back,
which frees what it locked, and the file tries again half a second later.
After 40 tries it stops with the last try's error, so the deploy's
transaction, and with it the whole file, rolls back.

Here another connection holds a lock the file needs, as an app's open
transaction would. The file sleeps between tries holding none of the app's
tables, and finishes once the lock is gone. Held throughout, the file stops,
run as a deploy runs it, with nothing in the schema changed; that case runs
each file with three tries of a tenth of a second, made from its own text."""

import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from urllib.parse import parse_qs, urlsplit, urlunsplit

import psycopg2
import psycopg2.errors
import pytest
from psycopg2.extensions import connection as Connection

from backend.data.org_customer_setup import ACCESS_NOTE
from backend.util.testing import MIGRATIONS, migration_sql, sql_statements

# Each file, and a table whose lock it needs: the one it changes, or Team,
# whose lock a team key's swap takes after its own table's. Where a file
# locks several tables, the last, so a try that stops has locked the others.
RETRY_FILES = {
    "20261222120200_library_agent_scope_key_required": "LibraryAgent",
    "20261222120202_tenancy_guards": "UserWorkspaceFile",
    "20261222120203_team_key_restricts_integration_webhook": "Team",
    "20261222120204_team_key_restricts_agent_preset": "Team",
    "20261222120205_team_key_restricts_library_folder": "Team",
    "20261222120206_team_key_restricts_expert": "Team",
    "20261222120207_team_key_restricts_library_agent": "Team",
    "20261222120208_team_key_restricts_agent_graph": "Team",
    "20261222120209_team_key_restricts_chat_session": "Team",
    "20261222120210_team_key_restricts_agent_graph_execution": "Team",
    "20261222120211_agent_graph_owner_matches_placement": "AgentGraph",
    "20261222120212_library_agent_owner_matches_placement": "LibraryAgent",
    "20261222120400_drop_rollout_triggers": "UserWorkspaceFile",
    "20261223130000_team_expert_managers": "Team",
    "20261223130100_team_owned_experts": "User",
    "20261225120000_run_human_in_the_loop_safe_mode": "AgentGraphExecution",
    "20261227060000_team_expert_routines": "User",
    "20261227070000_team_routine_next_run": "ExpertRoutine",
    "20261227070100_team_routine_connections": "ExpertRoutine",
    "20261227223000_team_expert_approval_threshold": "Expert",
    "20261227120000_customer_setup_about": "OrgCustomerSetup",
    "20261231070000_org_access_from_setup": "OrgAccessGrant",
    "20261231120000_local_project": "User",
}
# Each adds what the migrated test database already has, so once it has
# its lock it fails here on the check that is there; only the case that
# stops, which never gets the lock, runs them.
ADDS_WHAT_IS_THERE = {
    "20261222120211_agent_graph_owner_matches_placement",
    "20261222120212_library_agent_owner_matches_placement",
}
# Each starts by making what the migrated test database already has, so it runs
# in a schema of its own, with what it changes as it was before. The lock held
# is the last one it takes: a try has done all but that when it gives up, and
# the next one finishes only if nothing of it is left.
RUN_IN_AN_EARLIER_SCHEMA = {
    "20261223130000_team_expert_managers",
    "20261223130100_team_owned_experts",
    "20261225120000_run_human_in_the_loop_safe_mode",
    "20261227060000_team_expert_routines",
    "20261227070000_team_routine_next_run",
    "20261227070100_team_routine_connections",
    "20261227223000_team_expert_approval_threshold",
    "20261227120000_customer_setup_about",
    "20261231070000_org_access_from_setup",
    "20261231120000_local_project",
}
_EARLIER_SCHEMA = """
    CREATE TYPE "OwnerType" AS ENUM ('USER', 'TEAM', 'ORG');
    CREATE TYPE "ResourceVisibility" AS ENUM ('PRIVATE', 'TEAM', 'ORG');
    CREATE TABLE "User" ("id" TEXT PRIMARY KEY);
    CREATE TABLE "Team" ("id" TEXT PRIMARY KEY);
    CREATE TABLE "AgentGraphExecution" ("id" TEXT PRIMARY KEY);
    CREATE TABLE "ExpertRoutine" ("id" TEXT PRIMARY KEY);
    CREATE TABLE "OrgCustomerSetup" ("id" TEXT PRIMARY KEY);
    CREATE TABLE "OrgAccessGrant" ("userId" TEXT PRIMARY KEY, "note" TEXT);
    CREATE TABLE "Expert" (
        "id" TEXT PRIMARY KEY,
        "isTemplate" BOOLEAN NOT NULL,
        "ownerUserId" TEXT,
        "organizationId" TEXT,
        "teamId" TEXT,
        "visibility" "ResourceVisibility" NOT NULL
    );
"""
# The lock the other connection holds: an app's write takes ROW EXCLUSIVE.
# On the migrated test database the triggers 20261222120400 drops are gone,
# and dropping one that isn't there takes only a passing ACCESS SHARE lock,
# which nothing but ACCESS EXCLUSIVE holds up.
_HELD_IN = {"20261222120400_drop_rollout_triggers": "ACCESS EXCLUSIVE"}

RETRY_HEAD = (
    "DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN\n"
    "SET LOCAL lock_timeout = '500ms';\n"
)
RETRY_TAIL = (
    "RETURN;\n"
    "EXCEPTION WHEN lock_not_available OR deadlock_detected THEN\n"
    "  IF attempt = 40 THEN RAISE; END IF;\n"
    "END;\n"
    "PERFORM pg_sleep(0.5);\n"
    "END LOOP; END $retry$;\n"
)
_CLOSES_A_TABLE_TO_WRITES = (
    "ADD COLUMN",
    "ADD CONSTRAINT",
    "DROP CONSTRAINT",
    "SET NOT NULL",
    "CREATE OR REPLACE TRIGGER",
    "DROP TRIGGER",
)


def test_each_file_that_closes_a_table_to_writes_is_one_retry() -> None:
    """Nothing runs outside the retry, which waits at most half a second for
    a lock and raises the last try's error, and nothing in it commits."""
    closes = {
        path.parent.name
        for files in (
            "20261222*",
            "2026122313*",
            "20261225*",
            "20261227*",
            "20261231*",
        )
        for path in MIGRATIONS.glob(f"{files}/migration.sql")
        if any(
            word in "\n".join(sql_statements(path.read_text(encoding="utf-8")))
            for word in _CLOSES_A_TABLE_TO_WRITES
        )
    }
    assert closes == set(RETRY_FILES)
    for name in RETRY_FILES:
        sql = migration_sql(name)
        code = (
            "\n".join(
                line for line in sql.splitlines() if not line.lstrip().startswith("--")
            ).strip()
            + "\n"
        )
        assert code.startswith(RETRY_HEAD), name
        assert code.endswith(RETRY_TAIL), name
        assert sql.count("$retry$") == 2, name
        assert sql.count("lock_timeout") == 1, name
        assert "COMMIT" not in code, name


@pytest.fixture
def schema(request: pytest.FixtureRequest) -> Iterator[str]:
    """The schema the test's file runs in."""
    if request.getfixturevalue("name") not in RUN_IN_AN_EARLIER_SCHEMA:
        yield _app_schema()
        return
    earlier = f"lock_retry_{uuid.uuid4().hex}"
    connection = _connect(earlier, autocommit=True)
    try:
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE SCHEMA {earlier}")
            cursor.execute(_EARLIER_SCHEMA)
        yield earlier
    finally:
        with connection.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {earlier} CASCADE")
        connection.close()


@pytest.mark.parametrize("name", sorted(set(RETRY_FILES) - ADDS_WHAT_IS_THERE))
def test_a_file_waits_out_a_busy_table_then_finishes(name: str, schema: str) -> None:
    """With a lock it needs held, the file gives up a try and sleeps holding
    none of the app's tables; released, the next try finishes. The file runs
    in a transaction this test rolls back."""
    holder = _connect(schema, autocommit=False)
    runner = _connect(schema, autocommit=False)
    watcher = _connect(schema, autocommit=True)
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            with runner.cursor() as cursor:
                cursor.execute(migration_sql(name))
            outcome["finished"] = True
        except Exception as error:
            outcome["error"] = error
        finally:
            runner.rollback()

    runner_pid = runner.get_backend_pid()
    thread = threading.Thread(target=run)
    try:
        _hold(holder, name)
        thread.start()
        _wait_until(
            lambda: _sleeps_holding_no_table(watcher, runner_pid), thread, outcome
        )
        holder.rollback()
        thread.join(timeout=60)

        assert not thread.is_alive()
        assert outcome == {"finished": True}
    finally:
        if thread.is_alive():
            runner.cancel()
            thread.join(timeout=30)
        for connection in (holder, runner, watcher):
            connection.close()


@pytest.mark.parametrize("name", sorted(RETRY_FILES))
def test_a_file_whose_table_stays_busy_stops_with_nothing_changed(
    name: str, schema: str
) -> None:
    """Run as a deploy runs it, outside any transaction, the file stops after
    its last try with the lock's error, and the schema is as it was."""
    holder = _connect(schema, autocommit=False)
    deploy = _connect(schema, autocommit=True)
    try:
        before = _schema(deploy)
        _hold(holder, name)
        started = time.monotonic()
        with pytest.raises(psycopg2.errors.LockNotAvailable):
            with deploy.cursor() as cursor:
                cursor.execute(_with_three_short_tries(migration_sql(name)))
        # Three waits of a tenth of a second and the two pauses between them:
        # a file that stopped at its first try would be back sooner.
        assert time.monotonic() - started >= 0.45
        holder.rollback()

        assert _schema(deploy) == before
    finally:
        holder.close()
        deploy.close()


@pytest.mark.parametrize("name", ["20261231070000_org_access_from_setup"])
def test_the_access_setups_gave_until_now_is_marked_as_theirs(
    name: str, schema: str
) -> None:
    connection = _connect(schema, autocommit=True)
    try:
        with connection.cursor() as cursor:
            for user, note in (("a", ACCESS_NOTE), ("b", "Trial"), ("c", None)):
                cursor.execute(
                    'INSERT INTO "OrgAccessGrant" VALUES (%s, %s)', (user, note)
                )
            cursor.execute(migration_sql(name))
            # As a server from before it writes one.
            cursor.execute(
                'INSERT INTO "OrgAccessGrant" ("userId", "note") VALUES (%s, %s)',
                ("d", ACCESS_NOTE),
            )
            cursor.execute('SELECT "userId", "fromSetup" FROM "OrgAccessGrant"')
            assert dict(cursor.fetchall()) == {
                "a": True,
                "b": False,
                "c": False,
                "d": False,
            }
    finally:
        connection.close()


def _hold(holder: Connection, name: str) -> None:
    """Take the lock file *name* waits for, as another transaction would."""
    mode = _HELD_IN.get(name, "ROW EXCLUSIVE")
    with holder.cursor() as cursor:
        cursor.execute(f'LOCK TABLE "{RETRY_FILES[name]}" IN {mode} MODE')


def _with_three_short_tries(sql: str) -> str:
    for old, new in (
        ("FOR attempt IN 1..40 LOOP", "FOR attempt IN 1..3 LOOP"),
        ("IF attempt = 40 THEN RAISE;", "IF attempt = 3 THEN RAISE;"),
        ("SET LOCAL lock_timeout = '500ms';", "SET LOCAL lock_timeout = '100ms';"),
        ("PERFORM pg_sleep(0.5);", "PERFORM pg_sleep(0.1);"),
    ):
        assert sql.count(old) == 1, old
        sql = sql.replace(old, new)
    return sql


def _app_schema() -> str:
    url = urlsplit(os.environ["DATABASE_URL"])
    return parse_qs(url.query).get("schema", ["public"])[0]


def _connect(schema: str, *, autocommit: bool) -> Connection:
    """A connection of its own to the test database, in *schema*.
    Inside a try the file's own lock timeout applies; the connection's bounds
    any other wait, so a file broken out of its retry fails instead of
    hanging."""
    url = urlsplit(os.environ["DATABASE_URL"])
    connection = psycopg2.connect(
        urlunsplit(url._replace(query="")),
        options=f"-c search_path={schema} -c lock_timeout=30s",
    )
    connection.autocommit = autocommit
    return connection


def _wait_until(
    condition: Callable[[], bool], thread: threading.Thread, outcome: dict
) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and thread.is_alive():
        if condition():
            return
        time.sleep(0.02)
    pytest.fail(f"The file never slept between tries: {outcome.get('error')}")


_APP_SCHEMA = "(SELECT oid FROM pg_namespace WHERE nspname = current_schema())"


def _sleeps_holding_no_table(watcher: Connection, pid: int) -> bool:
    with watcher.cursor() as cursor:
        cursor.execute(
            f"""
            SELECT a.wait_event = 'PgSleep' AND NOT EXISTS (
                SELECT 1 FROM pg_locks l JOIN pg_class c ON c.oid = l.relation
                WHERE l.pid = a.pid AND c.relnamespace = {_APP_SCHEMA}
            )
            FROM pg_stat_activity a WHERE a.pid = %s
            """,
            (pid,),
        )
        row = cursor.fetchone()
    return bool(row and row[0])


def _schema(connection: Connection) -> set[tuple[str, str, str]]:
    """Every constraint, trigger, function, type and column of the schema,
    with the transaction that last wrote its catalog row."""
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            SELECT 'constraint ' || conname || ' on ' || conrelid::regclass,
                   xmin::text, convalidated::text
            FROM pg_constraint WHERE connamespace = {_APP_SCHEMA}
            UNION ALL
            SELECT 'trigger ' || t.tgname || ' on ' || t.tgrelid::regclass,
                   t.xmin::text, t.tgenabled::text
            FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid
            WHERE c.relnamespace = {_APP_SCHEMA} AND NOT t.tgisinternal
            UNION ALL
            SELECT 'function ' || p.oid::regprocedure, p.xmin::text,
                   array_to_string(p.proconfig, ',')
            FROM pg_proc p WHERE p.pronamespace = {_APP_SCHEMA}
            UNION ALL
            SELECT 'type ' || t.typname, t.xmin::text, t.typtype::text
            FROM pg_type t WHERE t.typnamespace = {_APP_SCHEMA}
            UNION ALL
            SELECT 'column ' || a.attrelid::regclass || '.' || a.attname,
                   a.xmin::text, a.attnotnull::text
            FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
            WHERE c.relnamespace = {_APP_SCHEMA} AND c.relkind = 'r'
              AND a.attnum > 0 AND NOT a.attisdropped
            """
        )
        return {(kind, xmin, detail or "") for kind, xmin, detail in cursor.fetchall()}
