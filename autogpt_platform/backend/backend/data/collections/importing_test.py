"""Reading a CSV file and guessing each column's type, without a database."""

import pytest
from prisma.models import CollectionRowChange, CollectionRule
from pydantic import ValidationError

from . import importing, rule_dispatch
from .fields import FieldSet
from .import_model import MAX_IMPORT_BYTES, MAX_IMPORT_ROWS, ImportColumn, KeepTable
from .model import MAX_FIELDS, CollectionError, CollectionField, FieldType


def test_a_utf8_file_with_a_bom_reads_its_header_plainly() -> None:
    parsed = importing.parse_csv("﻿name,amount\nOko,12\n".encode())

    assert parsed.columns == ["name", "amount"]
    assert parsed.rows == [["Oko", "12"]]


def test_a_semicolon_file_is_split_on_semicolons() -> None:
    parsed = importing.parse_csv(b"name;amount\nOko;12\nLumen;9\n")

    assert parsed.columns == ["name", "amount"]
    assert parsed.rows == [["Oko", "12"], ["Lumen", "9"]]


def test_a_windows_1252_file_still_reads() -> None:
    parsed = importing.parse_csv("name\ncaf\xe9\n".encode("cp1252"))

    assert parsed.rows == [["caf\xe9"]]


def test_blank_and_repeated_headers_get_names_of_their_own() -> None:
    parsed = importing.parse_csv(b"name,,Name,name\na,b,c,d\n")

    assert parsed.columns == ["name", "column 2", "Name 2", "name 3"]
    parsed = importing.parse_csv(b"_id,id,name\na,b,c\n")
    assert parsed.columns == ["id 2", "id", "name"]


def test_short_rows_are_padded_and_blank_rows_dropped() -> None:
    parsed = importing.parse_csv(b"a,b,c\n1\n,,\n4,5,6,7\n")

    assert parsed.rows == [["1", "", ""], ["4", "5", "6"]]
    assert parsed.lines == [2, 4]


def test_the_exports_formula_guard_comes_off_again() -> None:
    parsed = importing.parse_csv(b"note,plain\n'=SUM(A1),'quoted\n")

    assert parsed.rows == [["=SUM(A1)", "'quoted"]]
    assert importing.parse_csv(b"'@handle,note\nx,y\n").columns == ["@handle", "note"]


@pytest.mark.parametrize(
    "raw, message",
    [
        (b"only,a,header\n", "no rows"),
        (b"x" * (MAX_IMPORT_BYTES + 1), "up to 5 MB"),
        (("a\n" + "1\n" * (MAX_IMPORT_ROWS + 1)).encode(), "5,000 at a time"),
        ((",".join(f"c{i}" for i in range(31)) + "\n1\n").encode(), "31 columns"),
    ],
)
def test_a_file_past_a_limit_is_refused_by_name(raw: bytes, message: str) -> None:
    with pytest.raises(CollectionError, match=message):
        importing.parse_csv(raw)


def test_reading_stops_once_a_file_passes_the_row_limit() -> None:
    text = "a\n" + "1\n" * (MAX_IMPORT_ROWS * 3)
    assert len(importing._rows(text, ",")) == MAX_IMPORT_ROWS + 2


@pytest.mark.parametrize(
    "values, kind, unit",
    [
        (["$1,200", "$340.50", ""], FieldType.NUMBER, "$"),
        (["12%", "7.5%"], FieldType.NUMBER, "%"),
        (["3", "-4", ".5"], FieldType.NUMBER, None),
        (["02134", "10001"], FieldType.TEXT, None),
        (["0.5", "0", "10"], FieldType.NUMBER, None),
        (["$3", "€4"], FieldType.NUMBER, None),
        (["yes", "No", "TRUE"], FieldType.CHECKBOX, None),
        (["2026-11-30", "2026-01-02"], FieldType.DATE, None),
        (["https://oko.example", "http://lumen.example/x"], FieldType.URL, None),
        (["ap@oko.example", "maya@lumen.example"], FieldType.EMAIL, None),
        (["ap@oko.example", "a" * 320 + "@oko.example"], FieldType.TEXT, None),
        (["ap@oko.example", "ap@oko.example lumen"], FieldType.TEXT, None),
        (["ap@oko", "ap@.example"], FieldType.TEXT, None),
        (["Kestrel Fuel Cards", "Oko Studio"], FieldType.TEXT, None),
        (["30/11/2026", "2026-11-30"], FieldType.TEXT, None),
        (["", " "], FieldType.TEXT, None),
    ],
)
def test_a_column_is_guessed_from_every_value_it_has(
    values: list[str], kind: FieldType, unit: str | None
) -> None:
    guessed = importing.guess("c", values)

    assert (guessed.type, guessed.unit) == (kind, unit)


def test_few_repeated_values_make_a_choice_and_many_make_text() -> None:
    repeated = ["Booked", "Open", "Booked", "Open", "Booked"]
    assert importing.guess("status", repeated).options == ["Booked", "Open"]
    assert importing.guess("status", repeated).type is FieldType.SELECT

    every_one_once = ["Booked", "Open", "Held"]
    assert importing.guess("status", every_one_once).type is FieldType.TEXT


@pytest.mark.parametrize(
    "kind, text, value",
    [
        (FieldType.NUMBER, "$1,200", 1200),
        (FieldType.NUMBER, "7.5%", 7.5),
        (FieldType.NUMBER, "9007199254740993", 9007199254740993),
        pytest.param(FieldType.NUMBER, "1" * 4301, "1" * 4301, id="past-digit-limit"),
        (FieldType.NUMBER, "-12.0", -12),
        (FieldType.CHECKBOX, "Yes", True),
        (FieldType.CHECKBOX, "no", False),
        (FieldType.TEXT, "  Oko  ", "Oko"),
        (FieldType.NUMBER, "   ", None),
    ],
)
def test_a_cell_becomes_the_value_its_field_takes(
    kind: FieldType, text: str, value: object
) -> None:
    assert importing.typed(ImportColumn(name="c", type=kind), text) == value


def test_a_key_that_cleans_to_nothing_skips_its_row() -> None:
    fields = FieldSet([CollectionField(name="code", type=FieldType.TEXT)])
    assert importing._refusal(fields, {"code": "\x00"}, "code") == "It has no code"


@pytest.mark.parametrize("writer, fires", [("import", False), ("user", True)])
def test_an_imported_row_starts_no_rule(writer: str, fires: bool) -> None:
    rule = CollectionRule.model_construct(id="rule-1", event="row_added")
    change = CollectionRowChange.model_construct(
        rowId="row-1", causeRuleId=None, kind="created", writer=writer
    )

    assert rule_dispatch.matches(rule, change) is fires


def test_a_kept_table_row_is_no_wider_than_a_collection() -> None:
    assert KeepTable(name="Leads", columns=["a"], rows=[["x"] * MAX_FIELDS])
    with pytest.raises(ValidationError):
        KeepTable(name="Leads", columns=["a"], rows=[["x"] * (MAX_FIELDS + 1)])
