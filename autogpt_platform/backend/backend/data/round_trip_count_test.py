import json

import pytest

from backend.data.round_trip_count import (
    TRANSACTION_START,
    RoundTrips,
    describe_engine_call,
)


def _query(text: str) -> str:
    """An engine call's body, as the Prisma client sends it."""
    return json.dumps({"variables": {}, "operation_name": "query", "query": text})


def _lock(keys: list[str]) -> str:
    """A shared advisory-lock statement on *keys*, as the client sends it."""
    sql = ", ".join(
        f"pg_advisory_xact_lock_shared(hashtextextended(${n}, 0))"
        for n in range(1, len(keys) + 1)
    )
    parameters = json.dumps(keys).replace('"', '\\"')
    return _query(
        "mutation {\n  result: executeRaw\n  (\n    query: "
        f'"SELECT {sql}"\n    parameters: "{parameters}"\n  )\n}}'
    )


@pytest.mark.parametrize(
    "path, content, described",
    [
        ("/transaction/start", '{"timeout": 5000}', TRANSACTION_START),
        ("/transaction/tx-1/commit", None, "transaction commit"),
        ("/transaction/tx-1/rollback", None, "transaction rollback"),
        (
            "/",
            _query(
                "query {\n  result: findUniqueOrgMember\n  (\n    where: {\n"
                '      id: "m-1"\n    }\n  )\n  {\n    id\n  }\n}'
            ),
            "findUniqueOrgMember",
        ),
        ("/", _lock(["tenancy:org:o-1"]), "advisory lock tenancy:org"),
        (
            "/",
            _lock(["tenancy:org-user:o-1:u-1", "tenancy:org:o-1", "tenancy:team:t-1"]),
            "advisory lock tenancy:org-user tenancy:org tenancy:team",
        ),
        ("/", _lock(["agent-graph:g-1"]), "advisory lock agent-graph"),
        (
            "/",
            _query(
                "mutation {\n  result: executeRaw\n  (\n    query: "
                '"SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))"\n'
                '    parameters: "[unreadable"\n  )\n}'
            ),
            "advisory lock unparsed",
        ),
        (
            "/",
            _query(
                "mutation {\n  result: queryRaw\n  (\n    query: "
                '"SELECT \\"id\\" FROM \\"APIKey\\" WHERE \\"id\\" = $1 FOR SHARE"\n'
                '    parameters: "[\\"k-1\\"]"\n  )\n}'
            ),
            'queryRaw SELECT "id" FROM "APIKey" WHERE "id" = $1 FOR SHARE',
        ),
        (
            "/",
            _query(
                "mutation {\n  result: queryRaw\n  (\n    query: "
                '"\\n    SELECT om.\\"isOwner\\"\\n    FROM \\"OrgMember\\" om\\n"\n'
                '    parameters: "[]"\n  )\n}'
            ),
            'queryRaw SELECT om."isOwner" FROM "OrgMember" om',
        ),
        ("/", json.dumps({"batch": [{"query": "..."}]}), "batch"),
        ("/", "not json", "unknown"),
    ],
)
def test_each_engine_call_is_named_for_what_it_was(path, content, described):
    assert describe_engine_call(path, content) == described


def test_lock_statements_are_counted_by_family():
    counted = RoundTrips(
        calls=[
            "advisory lock tenancy:org-user tenancy:org",
            "advisory lock agent-graph",
            "findUniqueOrgMember",
        ]
    )

    assert counted.lock_statements == 2
    assert counted.lock_statements_on("tenancy") == 1
    assert counted.lock_statements_on("agent-graph") == 1
    # A family is matched whole, never as the start of another's name.
    assert counted.lock_statements_on("agent") == 0
    assert counted.lock_statements_on("tenancy:org") == 1


def test_the_most_transactions_open_at_once_counts_nesting_not_turns():
    counted = RoundTrips(
        calls=[
            TRANSACTION_START,
            "findFirstAgentGraph",
            "transaction commit",
            TRANSACTION_START,
            TRANSACTION_START,
            "transaction rollback",
            TRANSACTION_START,
            "transaction commit",
            "transaction commit",
        ]
    )

    assert counted.transactions == 4
    assert counted.most_open_transactions == 2
