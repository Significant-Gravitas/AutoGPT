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
from datetime import datetime, timezone
from typing import cast
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.models import Organization, OrgCreditTransaction

from backend.data.credit_history.queries import history_query
from backend.data.db import get_database_schema, prisma
from backend.data.spend_view import SpendView

READER_INDEX = "OrgCreditTransaction_orgId_initiatedByUserId_createdAt_idx"
TEAM_INDEX = "OrgCreditTransaction_orgId_teamId_createdAt_idx"
# Three organizations' ledgers of 9,000 charges: under the 30,000 rows ANALYZE
# reads whole, so the statistics, and the plan, are the same every run.
CHARGES_EACH = 9000
PEOPLE = 150
TEAMS = 12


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
    org = ledgers[0]
    view = SpendView(
        user_id="person-7",
        organization_id=org,
        kind="teams" if teams else "own",
        opens_workflows=True,
        team_ids=[f"{org}-{team}" for team in teams],
        detail_team_ids=[f"{org}-{team}" for team in teams],
    )

    indexes, whole_scans = await _generic_plan(view)

    # Their own charges by person and their teams' by team, both within the
    # organization; never all of its charges.
    assert {READER_INDEX, TEAM_INDEX} <= indexes, indexes
    assert not whole_scans, whole_scans


async def _generic_plan(view: SpendView) -> tuple[set[str], list[str]]:
    """The indexes the cached plan for *view*'s history reads the ledger by,
    and the ledger scans in it that read the organization's whole ledger."""
    query, arguments = history_query(
        view,
        owner=view.organization_id,
        snapshot=datetime.now(timezone.utc),
        limit=101,
    )
    kinds = dict(re.findall(r"\$(\d+)::([a-z]+(?:\[\])?)", query))
    values = [
        _literal(value, kinds[str(number)])
        for number, value in enumerate(arguments, start=1)
    ]
    async with prisma.tx() as tx:
        await tx.execute_raw("SET LOCAL plan_cache_mode = force_generic_plan")
        await tx.execute_raw(
            "PREPARE ledger_plan AS "
            + query.format(schema_prefix=_prefix(), schema=get_database_schema())
        )
        rows = await tx.query_raw(
            f"EXPLAIN (FORMAT JSON) EXECUTE ledger_plan({', '.join(values)})"
        )
        await tx.execute_raw("DEALLOCATE ledger_plan")
    plan = rows[0]["QUERY PLAN"]
    nodes = list(_nodes(json.loads(plan) if isinstance(plan, str) else plan))
    on_ledger = [
        node for node in nodes if node.get("Relation Name") == "OrgCreditTransaction"
    ]
    return {node["Index Name"] for node in nodes if "Index Name" in node}, [
        f"{node['Node Type']} by {node.get('Index Name', 'no index')}"
        for node in on_ledger
        if node["Node Type"] == "Seq Scan"
        or node.get("Index Name") == "OrgCreditTransaction_orgId_createdAt_idx"
    ]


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
