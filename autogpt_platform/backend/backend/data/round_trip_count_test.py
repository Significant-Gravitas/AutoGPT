import json

import pytest

from backend.data.round_trip_count import (
    ADVISORY_LOCK,
    TRANSACTION_START,
    describe_engine_call,
)


def _query(text: str) -> str:
    """An engine call's body, as the Prisma client sends it."""
    return json.dumps({"variables": {}, "operation_name": "query", "query": text})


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
        (
            "/",
            _query(
                "mutation {\n  result: executeRaw\n  (\n    query: "
                '"SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))"\n'
                '    parameters: "[\\"tenancy:org:o-1\\"]"\n  )\n}'
            ),
            ADVISORY_LOCK,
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
        ("/", json.dumps({"batch": [{"query": "..."}]}), "batch"),
        ("/", "not json", "unknown"),
    ],
)
def test_each_engine_call_is_named_for_what_it_was(path, content, described):
    assert describe_engine_call(path, content) == described
