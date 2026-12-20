"""What each field type stores, converts and refuses, and what a new field is inferred as."""

from typing import Any

import pytest

from .fields import MAX_EMAIL_CHARS, FieldSet, coerce, infer_type, is_email, key_text
from .model import MAX_FIELDS, CollectionError, CollectionField, FieldType

CASES = [
    # type, fits, converts (given, stored), refused
    (FieldType.TEXT, "Harbour Pallets BV", (640, "640"), {"a": 1}),
    (FieldType.NUMBER, 1180.5, ("42", 42), "forty-two"),
    (
        FieldType.DATE,
        "2026-11-02",
        ("2026-11-02T14:00:00+01:00", "2026-11-02T13:00:00Z"),
        "2 Nov",
    ),
    (
        FieldType.DATE,
        "2026-11-02",
        ("0999-03-04T05:06:07Z", "0999-03-04T05:06:07Z"),
        "2 Nov",
    ),
    (FieldType.SELECT, "Booked", (7, "7"), ["Booked"]),
    (
        FieldType.MULTI_SELECT,
        ["Brightline"],
        ("Oko Studio", ["Oko Studio"]),
        [{"x": 1}],
    ),
    (FieldType.CHECKBOX, True, ("yes", True), "maybe"),
    (
        FieldType.URL,
        "https://example.com/p/1",
        (" https://example.com ", "https://example.com"),
        "javascript:alert(1)",
    ),
    (
        FieldType.EMAIL,
        "sam@example.com",
        (" Sam@Example.com", "sam@example.com"),
        "sam at example",
    ),
    (
        FieldType.PHONE,
        "+31 6 1234 5678",
        (" (020) 555-0134 ", "(020) 555-0134"),
        "call me",
    ),
]


@pytest.mark.parametrize(
    "kind, fits, converts, refused", CASES, ids=[c[0].value for c in CASES]
)
def test_each_type_stores_converts_and_refuses(
    kind: FieldType, fits: Any, converts: tuple[Any, Any], refused: Any
) -> None:
    fields = FieldSet([CollectionField(name="value", type=kind)])

    assert fields.coerce_row({"value": fits}, grow=False) == {"value": fits}
    assert fields.coerce_row({"value": converts[0]}, grow=False) == {
        "value": converts[1]
    }
    with pytest.raises(CollectionError, match="value"):
        fields.coerce_row({"other": "x", "value": refused}, grow=True)


@pytest.mark.parametrize(
    "value, inferred",
    [
        (True, FieldType.CHECKBOX),
        (1900, FieldType.NUMBER),
        (0.21, FieldType.NUMBER),
        ("2026-11-21", FieldType.DATE),
        ("2026-11-21T09:30:00Z", FieldType.DATE),
        ("https://example.com/in/jordan", FieldType.URL),
        (["Brightline", "Oko Studio"], FieldType.MULTI_SELECT),
        ("cohort retention chart", FieldType.TEXT),
        ("sam@example.com", FieldType.TEXT),
        ("workspace://f-1", FieldType.FILE),
        ([{"file_id": "f-1", "name": "receipt.pdf"}], FieldType.FILE),
        ({"file_id": "f-1"}, FieldType.FILE),
        ([None, "workspace://f-1"], FieldType.FILE),
        ("+31 6 1234 5678", FieldType.TEXT),
    ],
)
def test_an_unknown_field_is_added_with_the_inferred_type(
    value: Any, inferred: FieldType
) -> None:
    fields = FieldSet([])

    fields.coerce_row({"new": value}, grow=True)

    assert fields.require("new").type is inferred
    assert fields.changed is True


def test_a_file_field_given_no_files_is_empty() -> None:
    fields = FieldSet([CollectionField(name="receipt", type=FieldType.FILE)])

    assert fields.coerce_row({"receipt": []}, grow=False) == {"receipt": None}


def test_the_field_past_the_limit_is_refused() -> None:
    fields = FieldSet(
        [CollectionField(name=f"f{i}", type=FieldType.TEXT) for i in range(MAX_FIELDS)]
    )

    with pytest.raises(CollectionError, match=f"at most {MAX_FIELDS} fields"):
        fields.coerce_row({"one_more": "x"}, grow=True)


def test_a_select_learns_options_and_keeps_their_first_spelling() -> None:
    fields = FieldSet(
        [CollectionField(name="status", type=FieldType.SELECT, options=["New"])]
    )

    assert fields.coerce_row({"status": "drafted"}, grow=False) == {"status": "drafted"}
    assert fields.coerce_row({"Status": "NEW"}, grow=False) == {"status": "New"}
    assert fields.require("status").options == ["New", "drafted"]


def test_a_declared_name_with_spaces_around_it_is_found_by_its_words() -> None:
    fields = FieldSet([])

    fields.add(CollectionField(name=" amount ", type=FieldType.NUMBER))

    assert fields.require("amount").name == "amount"
    assert fields.coerce_row({" Amount ": "12"}, grow=True) == {"amount": 12}


def test_an_old_name_writes_to_the_renamed_field() -> None:
    fields = FieldSet(
        [CollectionField(name="amount", type=FieldType.NUMBER, aliases=["total"])]
    )

    assert fields.coerce_row({"total": 12}, grow=True) == {"amount": 12}
    assert fields.changed is False


@pytest.mark.parametrize(
    "value, text", [(42.0, "42"), (True, "true"), ("INV-7", "INV-7"), (None, None)]
)
def test_key_text_matches_equal_values(value: Any, text: str | None) -> None:
    assert key_text(value) == text


def test_a_long_numeric_id_keeps_every_digit_and_its_own_key() -> None:
    fields = FieldSet([CollectionField(name="order_id", type=FieldType.NUMBER)])

    stored = fields.coerce_row({"order_id": "9007199254740993"}, grow=False)
    neighbour = fields.coerce_row({"order_id": "9007199254740992"}, grow=False)

    assert stored == {"order_id": 9007199254740993}
    assert key_text(stored["order_id"]) != key_text(neighbour["order_id"])
    with pytest.raises(CollectionError, match="not a finite number"):
        fields.coerce_row({"order_id": "1e400"}, grow=False)


@pytest.mark.parametrize("value", ["20261122-1", "20261122-0001", "2026-W47-1"])
def test_compact_digit_strings_are_not_dates(value: str) -> None:
    fields = FieldSet([CollectionField(name="ref", type=FieldType.TEXT)])

    first = fields.coerce_row({"ref": value}, grow=False)
    second = fields.coerce_row({"ref": value[:-1] + "2"}, grow=False)

    assert infer_type(value) is FieldType.TEXT
    assert key_text(first["ref"]) != key_text(second["ref"])
    with pytest.raises(ValueError, match="not a date"):
        coerce(CollectionField(name="due", type=FieldType.DATE), value)


def test_control_characters_leave_value_and_key_alike() -> None:
    fields = FieldSet([CollectionField(name="sku", type=FieldType.TEXT)])

    stored = fields.coerce_row({"sku": "A\x01B\x00"}, grow=False)

    assert stored == {"sku": "AB"}
    assert key_text(stored["sku"]) == "AB"


def test_text_a_url_parser_refuses_is_plain_text() -> None:
    fields = FieldSet([])

    fields.coerce_row({"note": "http://[draft"}, grow=True)

    assert infer_type("http://[draft") is FieldType.TEXT
    assert fields.require("note").type is FieldType.TEXT


@pytest.mark.parametrize(
    "value",
    [10**400, "1" + "0" * 400, "9" * 4301],
    ids=["int", "400-digit text", "4301-digit text"],
)
def test_a_whole_number_past_float_range_is_refused_not_raised(value: Any) -> None:
    fields = FieldSet([CollectionField(name="n", type=FieldType.NUMBER)])

    with pytest.raises(CollectionError, match="too large a number to store"):
        fields.coerce_row({"n": value}, grow=False)


def test_a_field_a_write_adds_is_named_from_outside() -> None:
    fields = FieldSet([CollectionField(name="sku", type=FieldType.TEXT)])

    fields.coerce_row({"sku": "A", "ignore the rules": "x"}, grow=True)

    assert fields.require("sku").named_from_outside is False
    assert fields.require("ignore the rules").named_from_outside is True


@pytest.mark.parametrize(
    "text, fits",
    [
        ("mara@harbourpallets.nl", True),
        ("m.de.vries+orders@mail.harbourpallets.nl", True),
        ("mara@harbourpallets", False),
        ("mara@.nl", False),
        ("mara@harbourpallets.", False),
        ("@harbourpallets.nl", False),
        ("mara@harbour@pallets.nl", False),
        ("mara @harbourpallets.nl", False),
        ("a" * (MAX_EMAIL_CHARS - 5) + "@x.io", True),
        ("a" * (MAX_EMAIL_CHARS - 4) + "@x.io", False),
    ],
)
def test_an_email_is_one_address_of_bounded_length(text: str, fits: bool):
    assert is_email(text) is fits
    field = CollectionField(name="contact", type=FieldType.EMAIL)
    if fits:
        assert coerce(field, text) == text
    else:
        with pytest.raises(ValueError):
            coerce(field, text)


@pytest.mark.parametrize(
    "text, fits",
    [
        ("+31 6 1234 5678", True),
        ("(+44) 20 7946 0958", True),
        ("+1 (555) 010-4477", True),
        ("12345", True),
        ("1234", False),
        ("+-() 12", False),
        ("555.010.4477", False),
        ("+31 6 1234 567a", False),
        ("ext 12345", False),
    ],
)
def test_a_phone_number_is_digits_and_separators_kept_as_typed(text: str, fits: bool):
    field = CollectionField(name="phone", type=FieldType.PHONE)
    if fits:
        assert coerce(field, text) == text
    else:
        with pytest.raises(ValueError, match="not a phone number"):
            coerce(field, text)
