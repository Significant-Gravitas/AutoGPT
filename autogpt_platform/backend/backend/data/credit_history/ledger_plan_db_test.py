"""A member's history is found through the ledger's indexes on their own
charges and their teams', not by reading the organization's whole ledger.

Every member reads an organization's history, most of them only their own
charges and their teams'. The plans checked here are the ones the database
caches for a query run for any reader (a generic plan), where a filter that
also asked "or every charge?" couldn't be answered from those indexes.
"""

import json
import re
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import cast
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma import Prisma
from prisma.errors import RawQueryError
from prisma.models import Organization, OrgCreditTransaction

from backend.data.credit_history.queries import history_query
from backend.data.db import get_database_schema, prisma
from backend.data.spend_view import SpendView

READER_INDEX = "OrgCreditTransaction_orgId_initiatedByUserId_createdAt_idx"
TEAM_INDEX = "OrgCreditTransaction_orgId_teamId_createdAt_idx"
# Three organizations' ledgers of 6,000 charges, 18,000 rows. That is well
# under the 30,000 rows ANALYZE samples, so it reads every row of the table,
# these and the few that other tests leave in it, which shift the statistics a
# little from run to run. It is also well over the size at which the plans
# change: at 2,000 charges each, the team half reads by teamId alone.
CHARGES_EACH = 6000
PEOPLE = 150
TEAMS = 12
# Room for a slow or paused CI runner. Prisma otherwise gives a transaction
# 2 s to start and 5 s to finish, short for a plan read's dozen statements.
START_WITHIN = timedelta(seconds=30)
FINISH_WITHIN = timedelta(seconds=90)


@pytest_asyncio.fixture(loop_scope="session")
async def ledgers(server) -> AsyncIterator[list[str]]:
    """The same 150 people charge in each organization, as people in several
    organizations do; half of their charges are in one of 12 teams."""
    orgs = [
        (
            await Organization.prisma().create(
                data={"name": "Plan", "slug": f"plan-{uuid4()}"}
            )
        ).id
        for _ in range(3)
    ]
    try:
        await prisma.execute_raw(
            f"""
            INSERT INTO {_prefix()}"OrgCreditTransaction"
                ("transactionKey", "createdAt", "orgId", "initiatedByUserId",
                 "teamId", amount, type)
            SELECT gen_random_uuid()::text, now() - make_interval(secs => n), org,
                   'person-' || (n % {PEOPLE}),
                   CASE WHEN n % 2 = 0 THEN org || '-team-' || (n % {TEAMS}) END,
                   -1, 'USAGE'
            FROM unnest($1::text[]) AS org, generate_series(1, {CHARGES_EACH}) AS n
            """,
            orgs,
        )
        await prisma.execute_raw(f'ANALYZE {_prefix()}"OrgCreditTransaction"')
        yield orgs
    finally:
        await OrgCreditTransaction.prisma().delete_many(where={"orgId": {"in": orgs}})
        await Organization.prisma().delete_many(where={"id": {"in": orgs}})


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("teams", [[], ["team-0", "team-3"]], ids=["own", "teams"])
async def test_a_readers_charges_are_found_by_index_within_the_organization(
    ledgers: list[str], teams: list[str]
):
    indexes, whole_scans = await _generic_plan(_view(ledgers[0], teams))

    # Their own charges by person and their teams' by team, both within the
    # organization; never all of its charges.
    assert {READER_INDEX, TEAM_INDEX} <= indexes, indexes
    assert not whole_scans, whole_scans


@pytest.mark.asyncio(loop_scope="session")
async def test_a_plan_read_that_fails_leaves_nothing_on_its_connection(server):
    """A prepared statement outlives a rollback, on a pooled connection that
    a later read may get. A plan read whose EXPLAIN fails must still remove
    its statement and leave its transaction usable, so the next read on that
    connection starts clean."""
    query, literals = _history_read(_view("plan-check", ["team-0"]))
    unreadable = [
        "'not a time'::timestamptz" if "::timestamptz" in literal else literal
        for literal in literals
    ]
    # One connection throughout.
    async with prisma.tx(max_wait=START_WITHIN, timeout=FINISH_WITHIN) as tx:
        await tx.execute_raw("SAVEPOINT plan_check")
        try:
            with pytest.raises(RawQueryError):
                await _explain_generic(tx, query, unreadable)
            assert await _plan_statements(tx) == []

            assert list(_nodes(await _explain_generic(tx, query, literals)))
            assert await _plan_statements(tx) == []
        finally:
            # Whatever failed above, no statement this test made stays.
            await tx.execute_raw("ROLLBACK TO SAVEPOINT plan_check")
            for name in await _plan_statements(tx):
                await tx.execute_raw(f"DEALLOCATE {name}")


def _view(org: str, teams: list[str]) -> SpendView:
    """A reader's view in *org*: their own charges, and *teams*' if any."""
    return SpendView(
        user_id="person-7",
        organization_id=org,
        kind="teams" if teams else "own",
        opens_workflows=True,
        team_ids=[f"{org}-{team}" for team in teams],
        detail_team_ids=[f"{org}-{team}" for team in teams],
    )


async def _generic_plan(view: SpendView) -> tuple[set[str], list[str]]:
    """The indexes the cached plan for *view*'s history reads the ledger by,
    and the ledger scans in it that read the organization's whole ledger."""
    async with prisma.tx(max_wait=START_WITHIN, timeout=FINISH_WITHIN) as tx:
        plan = await _explain_generic(tx, *_history_read(view))
    nodes = list(_nodes(plan))
    on_ledger = [
        node for node in nodes if node.get("Relation Name") == "OrgCreditTransaction"
    ]
    return {node["Index Name"] for node in nodes if "Index Name" in node}, [
        f"{node['Node Type']} by {node.get('Index Name', 'no index')}"
        for node in on_ledger
        if node["Node Type"] == "Seq Scan"
        or node.get("Index Name") == "OrgCreditTransaction_orgId_createdAt_idx"
    ]


def _history_read(view: SpendView) -> tuple[str, list[str]]:
    """*view*'s history query, and its arguments as SQL literals."""
    query, arguments = history_query(
        view,
        owner=view.organization_id,
        snapshot=datetime.now(timezone.utc),
        limit=101,
    )
    kinds = dict(re.findall(r"\$(\d+)::([a-z]+(?:\[\])?)", query))
    return query.format(schema_prefix=_prefix(), schema=get_database_schema()), [
        _literal(value, kinds[str(number)])
        for number, value in enumerate(arguments, start=1)
    ]


async def _explain_generic(tx: Prisma, query: str, literals: list[str]) -> object:
    """The plan the database caches for *query* run with any arguments, read
    by running it with *literals*.

    A prepared statement outlives a rollback, so the read deallocates its own
    whether EXPLAIN succeeds or fails. After a failure Postgres refuses every
    command in the transaction, DEALLOCATE included, until it rolls back, so
    the read first rolls back to a savepoint taken just before EXPLAIN. Each
    statement also has a name of its own, should one stay anyway."""
    name = f"ledger_plan_{uuid4().hex}"
    await tx.execute_raw("SET LOCAL plan_cache_mode = force_generic_plan")
    await tx.execute_raw(f"PREPARE {name} AS {query}")
    await tx.execute_raw("SAVEPOINT explained")
    try:
        rows = await tx.query_raw(
            f"EXPLAIN (FORMAT JSON) EXECUTE {name}({', '.join(literals)})"
        )
    finally:
        await tx.execute_raw("ROLLBACK TO SAVEPOINT explained")
        await tx.execute_raw(f"DEALLOCATE {name}")
    plan = rows[0]["QUERY PLAN"]
    return json.loads(plan) if isinstance(plan, str) else plan


async def _plan_statements(tx: Prisma) -> list[str]:
    """The plan reads' prepared statements on *tx*'s connection."""
    rows = await tx.query_raw(
        "SELECT name FROM pg_prepared_statements"
        " WHERE from_sql AND name LIKE 'ledger_plan%'"
    )
    return [row["name"] for row in rows]


def _nodes(plan: object):
    if isinstance(plan, list):
        for item in cast(list[object], plan):
            yield from _nodes(item)
    elif isinstance(plan, dict):
        node = cast(dict[str, object], plan)
        if "Node Type" in node:
            yield node
        for value in node.values():
            yield from _nodes(value)


def _literal(value: object, kind: str) -> str:
    """*value* as an SQL literal of the type its place is cast to."""
    if kind == "boolean":
        return "TRUE" if value else "FALSE"
    if kind == "int":
        return str(cast(int, value))
    if kind == "timestamptz":
        return f"'{cast(datetime, value).isoformat()}'::timestamptz"
    if kind == "text[]":
        texts = cast(list[str], value)
        return "ARRAY[" + ", ".join(f"'{text}'" for text in texts) + "]::text[]"
    return f"'{value}'"


def _prefix() -> str:
    schema = get_database_schema()
    return f'"{schema}".' if schema != "public" else ""
