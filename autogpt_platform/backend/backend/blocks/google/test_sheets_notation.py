"""Unit tests for A1 notation helpers that do not require Google credentials."""

from unittest.mock import MagicMock

import pytest

from backend.blocks.google.sheets import (
    GoogleSheetsFormatBlock,
    GoogleSheetsReadBlock,
    format_sheet_name,
    parse_a1_notation,
)


def test_format_sheet_name_plain():
    assert format_sheet_name("Sheet1") == "Sheet1"


def test_format_sheet_name_spaces():
    assert format_sheet_name("Non-matching Leads") == "'Non-matching Leads'"


def test_format_sheet_name_apostrophe():
    assert format_sheet_name("Bob's Sheet") == "'Bob''s Sheet'"
    assert format_sheet_name("It's") == "'It''s'"


def test_format_sheet_name_starts_with_digit():
    assert format_sheet_name("2024 Report") == "'2024 Report'"


def test_parse_a1_notation_basic():
    assert parse_a1_notation("Sheet1!A1:B2") == ("Sheet1", "A1:B2")
    assert parse_a1_notation("A1:B2") == (None, "A1:B2")


def test_parse_a1_notation_quoted_with_bang():
    assert parse_a1_notation("'Q1!Plan'!A1:B2") == ("'Q1!Plan'", "A1:B2")


def test_parse_a1_notation_quoted_with_apostrophe():
    assert parse_a1_notation("'Bob''s Sheet'!A1") == ("'Bob''s Sheet'", "A1")


def test_parse_a1_notation_unquoted_apostrophe():
    assert parse_a1_notation("Bob's Sheet!A1") == ("Bob's Sheet", "A1")
    assert parse_a1_notation("Bob's Sheet!A1:B2") == ("Bob's Sheet", "A1:B2")


def test_read_sheet_preserves_escaped_apostrophe_in_api_range() -> None:
    service = MagicMock()
    get = service.spreadsheets.return_value.values.return_value.get
    get.return_value.execute.return_value = {"values": [["cell"]]}

    result = GoogleSheetsReadBlock()._read_sheet(
        service, "spreadsheet-id", "'Bob''s Sheet'!A1"
    )

    assert result == [["cell"]]
    get.assert_called_once_with(
        spreadsheetId="spreadsheet-id", range="'Bob''s Sheet'!A1"
    )


@pytest.mark.parametrize(
    ("a1_range", "sheet_name"),
    [
        ("'Bob''s Sheet'!A1:B2", "Bob's Sheet"),
        ("'Q1!Plan'!A1:B2", "Q1!Plan"),
        ("'Sheet 1'!A1:B2", "Sheet 1"),
        ("Sheet1!A1:B2", "Sheet1"),
        ("A1:B2", "Sheet1"),
    ],
)
def test_format_cells_resolves_sheet_title(a1_range: str, sheet_name: str) -> None:
    service = MagicMock()
    spreadsheets = service.spreadsheets.return_value
    spreadsheets.get.return_value.execute.return_value = {
        "sheets": [{"properties": {"sheetId": 7, "title": sheet_name}}]
    }

    result = GoogleSheetsFormatBlock()._format_cells(
        service, "spreadsheet-id", a1_range, {}, {}, False, False, 10
    )

    assert result == {"success": True}
    spreadsheets.batchUpdate.assert_called_once()
    assert spreadsheets.batchUpdate.call_args.kwargs["body"]["requests"][0][
        "repeatCell"
    ]["range"] == {
        "sheetId": 7,
        "startRowIndex": 0,
        "endRowIndex": 2,
        "startColumnIndex": 0,
        "endColumnIndex": 2,
    }


def test_format_cells_rejects_empty_quoted_sheet_title() -> None:
    service = MagicMock()
    spreadsheets = service.spreadsheets.return_value
    spreadsheets.get.return_value.execute.return_value = {
        "sheets": [{"properties": {"sheetId": 7, "title": "Sheet1"}}]
    }

    result = GoogleSheetsFormatBlock()._format_cells(
        service, "spreadsheet-id", "''!A1:B2", {}, {}, False, False, 10
    )

    assert result == {"error": "Sheet name cannot be empty"}
    service.spreadsheets.assert_not_called()
