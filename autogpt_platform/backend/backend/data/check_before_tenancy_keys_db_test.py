"""The read-only check to run before migrations 20261222120000 to
20261222120400 (scripts/check_before_tenancy_keys.sql), run as it ships:
statement by statement, in order, on a connection of its own, as psql runs a
file. A column or table it names that the migrations rename or drop fails
here, not on an operator's database before an upgrade.

Every "must be 0" line starts so, as the self-hosting docs read it. On the
test database, each one a validated constraint or foreign key holds at 0, and
the encoding's, is 0, whatever another test left there. The other "must be 0"
lines count rows another test may leave in the shared database (a workflow
left in an organization that is gone, a negative skill version). So with an
erased organization's leftovers seeded in a transaction (a team's workflow
someone outside uses, its team gone, and an OAuth app with a live token) and a
chat in another organization's team, what each line counts is compared with a
run without the seed: the lines the clean-up
(20261222120000_fill_rows_the_rollout_left) and the validation
(20261222120300_tenancy_keys_validate) act on count the seed, as does the
information line for chats in another organization's team, and no other line
changes. The seed is never committed: the check's own closing ROLLBACK ends
its transaction.

The check finds the tables' schema itself, so it also runs on a connection
whose search_path holds none of them, as psql's does unless they are in
public, and reads only the schema an operator names for it."""

import asyncio
import os
from urllib.parse import parse_qs, urlsplit, urlunsplit
from uuid import uuid4

import psycopg2
import pytest

from backend.data.db import prisma
from backend.data.org_migration import personal_org_tenancy
from backend.util.test import SpinTestServer
from backend.util.testing import MIGRATIONS

CHECK = MIGRATIONS.parent / "scripts" / "check_before_tenancy_keys.sql"
SECTIONS = {
    "env",
    "A clean-up",
    "A2 gone orgs",
    "B owner keys",
    "C general team",
    "D validate",
    "E guards",
    "F erasure",
}
CANT_MOVE = (
    "must be 0: workflows in organizations that no longer exist that someone "
    "outside uses and the clean-up can't move (no person, or an owner without "
    "a live personal organization)"
)
CHAT_IN_ANOTHER_ORGS_TEAM = (
    "ChatSession rows whose team is in another organization (information: "
    "account erasure moves them off that team)"
)
USED_OUTSIDE = (
    "AgentGraph ids there someone outside uses (kept; the sub-workflows they "
    "run move too, not counted)"
)
APP_TO_MOVE = (
    "OAuthApplication there in use (moved to the owner's personal organization)"
)


# The "must be 0" lines that read 0 on any migrated database, whatever another
# test leaves there: those a validated constraint holds (the owner-and-place
# checks, and each team key's teamId naming no team) and the encoding's.
HELD_AT_0 = 3 + 8 + 1
# A schema that holds none of the platform's tables (it doesn't exist).
NO_TABLES = "no_platform_tables_here"


@pytest.mark.asyncio(loop_scope="session")
async def test_on_the_migrated_database_the_lines_a_constraint_holds_are_0(
    server: SpinTestServer,
):
    rows = await asyncio.to_thread(_run_check)

    assert {section for section, _, _ in rows} == SECTIONS
    # The docs stop an upgrade on a line that starts so, and only on one.
    gating = [item for _, item, _ in rows if "must be 0" in item]
    assert gating and all(item.startswith("must be 0: ") for item in gating)
    held = [row for row in rows if "must be 0" in row[1] and _held(row[1])]
    assert len(held) == HELD_AT_0
    not_0 = [f"{section}: {item} = {n}" for section, item, n in held if n]
    assert not not_0, "\n".join(not_0)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_check_finds_the_tables_schema_on_its_own(server: SpinTestServer):
    """psql's search_path doesn't hold the platform's tables unless their
    schema is public: the check reads the schema that holds
    _prisma_migrations, names it on its first line, and runs every section
    there."""
    rows = await asyncio.to_thread(_run_check, search_path=NO_TABLES)

    assert ("env", f"tables read with search_path {_schema()}, public", 0) in rows
    assert {section for section, _, _ in rows} == SECTIONS


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schema_named_for_the_check_is_the_only_one_it_reads(
    server: SpinTestServer,
):
    named = await asyncio.to_thread(
        _run_check, search_path=NO_TABLES, check_schema=_schema()
    )
    assert ("env", f"tables read with search_path {_schema()}, public", 0) in named

    # A schema without the tables: no first line, and the first table fails.
    with pytest.raises(psycopg2.errors.UndefinedTable):
        await asyncio.to_thread(
            _run_check, search_path=NO_TABLES, check_schema=NO_TABLES
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_erased_organizations_leftovers_show_where_the_migrations_act(
    server: SpinTestServer,
):
    outsider = str(uuid4())
    await prisma.user.create(
        data={"id": outsider, "email": f"{outsider}@example.invalid", "name": "C"}
    )
    home, home_team = await personal_org_tenancy(outsider)
    other = await prisma.organization.create(
        data={"name": "Other", "slug": f"other-{uuid4()}"}
    )
    other_team = await prisma.team.create(data={"name": "Other", "orgId": other.id})
    try:
        # What the database held before the seed, whatever other tests left:
        # only what the seed adds is compared.
        before = _counts(await asyncio.to_thread(_run_check))
        after = _counts(
            await asyncio.to_thread(
                _run_check, _leftovers(outsider, home, home_team, other_team.id)
            )
        )
    finally:
        await prisma.user.delete_many(where={"id": outsider})
        await prisma.organization.delete_many(where={"id": {"in": [home, other.id]}})

    added = {
        line: after.get(line, 0) - before.get(line, 0)
        for line in after.keys() | before.keys()
    }
    assert {line: n for line, n in added.items() if n} == {
        ("D validate", "must be 0: AgentGraph_owner_matches_placement violators"): 1,
        ("D validate", CANT_MOVE): 1,
        ("D validate", CHAT_IN_ANOTHER_ORGS_TEAM): 1,
        ("A2 gone orgs", "organizations gone, still named"): 1,
        ("A2 gone orgs", "AgentGraph"): 1,
        ("A2 gone orgs", USED_OUTSIDE): 1,
        ("A2 gone orgs", "OAuthApplication"): 1,
        ("A2 gone orgs", APP_TO_MOVE): 1,
    }
    # Never committed: the check's ROLLBACK took the seed with it.
    assert not await prisma.oauthapplication.count(where={"ownerId": outsider})


def _held(item: str) -> bool:
    """Whether line *item* reads 0 on any migrated database: a validated
    constraint keeps it there, or it is the database's encoding."""
    return (
        item.endswith(" violators")
        or item.endswith(" teamId naming no Team")
        or item.startswith("must be 0: server_encoding is not UTF8")
    )


def _counts(rows: list[tuple[str, str, int]]) -> dict[tuple[str, str], int]:
    return {(section, item): n for section, item, n in rows}


def _leftovers(
    outsider: str, home: str, home_team: str | None, other_team: str
) -> list[str]:
    """What an erasure before the clean-up could leave, in a transaction the
    check then runs in: a workflow a team owned in an organization that is
    gone, its team NULL as the old team key's delete left it, which the
    outsider has in their library; an OAuth app there with the outsider's
    live token; and a chat of the outsider's organization in another
    organization's team."""
    graph, gone = str(uuid4()), str(uuid4())
    app = str(uuid4())
    return [
        "BEGIN",
        # The check that refuses such a workflow now, and the guards.
        'ALTER TABLE "AgentGraph" DROP CONSTRAINT "AgentGraph_owner_matches_placement"',
        'ALTER TABLE "AgentGraph" DISABLE TRIGGER USER',
        'INSERT INTO "AgentGraph" ("id", "version", "name", "ownerType", '
        '"userId", "organizationId", "teamId") '
        f"VALUES ('{graph}', 1, 'Left by a team', 'TEAM', NULL, '{gone}', NULL)",
        'ALTER TABLE "AgentGraph" ENABLE TRIGGER USER',
        'INSERT INTO "LibraryAgent" ("id", "userId", "agentGraphId", '
        '"agentGraphVersion", "organizationId", "teamId", "isCreatedByUser") '
        f"VALUES ('{uuid4()}', '{outsider}', '{graph}', 1, '{home}', "
        f"'{home_team}', false)",
        'INSERT INTO "OAuthApplication" ("id", "updatedAt", "name", "clientId", '
        '"redirectUris", "scopes", "ownerId", "organizationId") '
        f"VALUES ('{app}', now(), 'Left behind', 'client-{uuid4()}', '{{}}', "
        f"'{{}}', '{outsider}', '{gone}')",
        'INSERT INTO "OAuthAccessToken" ("id", "token", "expiresAt", '
        '"applicationId", "userId", "scopes") '
        f"VALUES ('{uuid4()}', 'token-{uuid4()}', now() + interval '1 hour', "
        f"'{app}', '{outsider}', '{{}}')",
        'INSERT INTO "ChatSession" ("id", "userId", "organizationId", "teamId") '
        f"VALUES ('{uuid4()}', '{outsider}', '{home}', '{other_team}')",
    ]


def _run_check(
    seed: list[str] | None = None,
    *,
    search_path: str | None = None,
    check_schema: str | None = None,
) -> list[tuple[str, str, int]]:
    """The check's statements in order on a connection of its own, and the
    rows they print. *seed* runs first, in a transaction it opens: the
    check's BEGIN then only warns that one is open, and its ROLLBACK ends
    it. The connection's search_path is the tables' schema unless
    *search_path* says otherwise; *check_schema* names a schema for the
    check, as an operator does with PGOPTIONS."""
    url = urlsplit(os.environ["DATABASE_URL"])
    options = f"-c search_path={search_path or _schema()} -c lock_timeout=30s"
    if check_schema is not None:
        options += f" -c autogpt.check_schema={check_schema}"
    connection = psycopg2.connect(urlunsplit(url._replace(query="")), options=options)
    rows: list[tuple[str, str, int]] = []
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            check = _statements(CHECK.read_text(encoding="utf-8"))
            for statement in [*(seed or []), *check]:
                cursor.execute(statement)
                if cursor.description is not None:
                    rows += [(row[0], row[1], int(row[2])) for row in cursor]
    finally:
        connection.close()
    return rows


def _schema() -> str:
    """The schema the test database's tables are in, as DATABASE_URL says."""
    url = urlsplit(os.environ["DATABASE_URL"])
    return parse_qs(url.query).get("schema", ["public"])[0]


def _statements(sql: str) -> list[str]:
    """*sql*'s statements, split as psql splits a file: at each semicolon
    outside a quoted string or name and outside a comment, which goes."""
    statements: list[str] = []
    current: list[str] = []
    quote: str | None = None
    at = 0
    while at < len(sql):
        char = sql[at]
        if quote is None and sql.startswith("--", at):
            line_end = sql.find("\n", at)
            at = len(sql) if line_end == -1 else line_end
            continue
        if quote is None and char == ";":
            statements.append("".join(current).strip())
            current = []
        else:
            if quote is None and char in "'\"":
                quote = char
            elif char == quote:
                # A doubled quote closes the string and opens it again.
                quote = None
            current.append(char)
        at += 1
    statements.append("".join(current).strip())
    return [statement for statement in statements if statement]
