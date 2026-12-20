import pytest
from pydantic import TypeAdapter

from backend.api.features.pages.collection_design import (
    CollectionSection,
    RowButton,
    _button_fields,
    collection_problems,
)
from backend.api.features.pages.collection_resolve import _hops, _with_unit
from backend.data.collections.model import (
    CollectionField,
    CollectionInfo,
    FieldType,
    RowQuery,
)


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


_FILTERED_SECTIONS = {
    "table": lambda f: {"kind": "collection_table", "columns": ["amount"], "filter": f},
    "numbers": lambda f: {
        "kind": "collection_numbers",
        "numbers": [{"label": "Open", "op": "count", "filter": f}],
    },
    "board": lambda f: {
        "kind": "collection_board",
        "group_by": "stage",
        "card_title": "title",
        "filter": f,
    },
    "cards": lambda f: {"kind": "collection_cards", "card_title": "title", "filter": f},
    "chart": lambda f: {"kind": "collection_chart", "group_by": "stage", "filter": f},
}


@pytest.mark.parametrize("kind", list(_FILTERED_SECTIONS))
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
    kind: str, condition: dict, problem: str | None
) -> None:
    ledger = CollectionInfo.model_validate(
        {
            "id": "c1",
            "name": "Invoices",
            "fields": [
                {"name": "amount", "type": "number"},
                {"name": "title", "type": "text"},
                {"name": "stage", "type": "select", "options": ["Open", "Won"]},
            ],
            "revision": 1,
            "updated_at": "2026-11-22T09:00:00Z",
        }
    )
    section = TypeAdapter(CollectionSection).validate_python(
        {
            "source": {"type": "collection", "id": "c1"},
            **_FILTERED_SECTIONS[kind]([condition]),
        }
    )

    problems = collection_problems(section, ledger)

    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and problem in problems[0]


def test_every_field_two_row_buttons_read_through_links_fits_one_query() -> None:
    buttons = [
        RowButton(
            label=f"Run {b}",
            workflow="wf-1",
            inputs={f"input_{i}": f"company.field_{b}_{i}" for i in range(6)},
        )
        for b in range(2)
    ]
    keep = {field for button in buttons for field in button.inputs.values()}

    assert len(RowQuery(hops=_hops(keep, {})).hops) == 12


def test_own_fields_named_with_a_dot_take_no_hop() -> None:
    fields = [
        CollectionField(name=f"Company.f{i}", type=FieldType.TEXT) for i in range(7)
    ]
    by_name = {f.name.casefold(): f for f in fields}
    # Two buttons bind each field as "company.fN"; keep holds both spellings.
    keep = {f.name for f in fields} | {f.name.lower() for f in fields}

    assert RowQuery(hops=_hops(keep, by_name)).hops == []


def test_a_button_input_named_like_a_path_reads_a_field_of_that_name() -> None:
    button = RowButton(label="Run", workflow="wf-1", inputs={"site": "company.domain"})

    assert _button_fields([button], {"company.domain": FieldType.TEXT}) == []
    assert _button_fields([button], {"company": FieldType.TEXT}) == [
        "'company.domain' reads through 'company', which is not a link field"
    ]


@pytest.mark.parametrize(
    "section",
    [
        {"kind": "collection_table", "columns": ["deal"]},
        {"kind": "collection_cards", "card_title": "deal"},
    ],
    ids=["table", "cards"],
)
@pytest.mark.parametrize("field, kind", [("company", "link"), ("receipt", "file")])
def test_a_section_sorted_by_a_link_field_is_refused(
    section: dict, field: str, kind: str
) -> None:
    deals = CollectionInfo.model_validate(
        {
            "id": "c1",
            "name": "Deals",
            "fields": [
                {"name": "deal", "type": "text"},
                {"name": "company", "type": "link", "target": "c2"},
                {"name": "receipt", "type": "file"},
            ],
            "revision": 1,
            "updated_at": "2026-11-22T09:00:00Z",
        }
    )
    designed = TypeAdapter(CollectionSection).validate_python(
        {
            "source": {"type": "collection", "id": "c1"},
            "sort": {"field": field, "direction": "asc"},
            **section,
        }
    )

    assert collection_problems(designed, deals) == [
        f"a section can't be sorted by the {kind} field '{field}'"
    ]
