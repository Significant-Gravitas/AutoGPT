import pytest

from backend.api.features.pages.collection_design import (
    CollectionTableSection,
    collection_problems,
)
from backend.api.features.pages.collection_resolve import _with_unit
from backend.data.collections.model import CollectionInfo


@pytest.mark.parametrize(
    "unit, shown",
    [
        ("$", "$1,200"),
        ("€", "€1,200"),
        ("%", "1,200%"),
        ("°", "1,200°"),
        ("kg", "1,200 kg"),
        (None, "1,200"),
    ],
)
def test_a_unit_sits_where_it_is_read(unit: str | None, shown: str) -> None:
    assert _with_unit("1,200", unit) == shown


@pytest.mark.parametrize(
    "condition, problem",
    [
        ({"field": "amount", "op": "contains", "value": "1"}, "'contains' does not"),
        ({"field": "amount", "op": "gt"}, "'gt' on 'amount' needs a value"),
        ({"field": "amount", "op": "gt", "value": "lots"}, "'lots' is not a number"),
        ({"field": "amount", "op": "gte", "value": 100}, None),
    ],
)
def test_a_filter_the_query_would_refuse_is_a_design_problem(
    condition: dict, problem: str | None
) -> None:
    ledger = CollectionInfo.model_validate(
        {
            "id": "c1",
            "name": "Invoices",
            "fields": [{"name": "amount", "type": "number"}],
            "revision": 1,
            "updated_at": "2026-11-22T09:00:00Z",
        }
    )
    table = CollectionTableSection.model_validate(
        {
            "kind": "collection_table",
            "source": {"type": "collection", "id": "c1"},
            "columns": ["amount"],
            "filter": [condition],
        }
    )

    problems = collection_problems(table, ledger)

    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and problem in problems[0]
