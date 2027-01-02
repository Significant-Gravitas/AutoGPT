"""Unit tests for A1 notation helpers that do not require Google credentials."""

from unittest.mock import MagicMock

import pytest

from backend.blocks.google.sheets import (
    GoogleSheetsExportCsvBlock,
    GoogleSheetsFindBlock,
    GoogleSheetsFormatBlock,
    GoogleSheetsGetNotesBlock,
    GoogleSheetsImportCsvBlock,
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


def test_parse_a1_notation_unquoted_name_starting_with_an_apostrophe():
    assert parse_a1_notation("'90s Music!A1:B2") == ("'90s Music", "A1:B2")


@pytest.mark.parametrize(
    ("range_", "sent"),
    [
        ("'Bob''s Sheet'!A1", "'Bob''s Sheet'!A1"),
        ("Bob's Sheet!A1:B2", "'Bob''s Sheet'!A1:B2"),
        ("'90s Music!A1", "'''90s Music'!A1"),
        ("'Q1!Plan'!A1", "'Q1!Plan'!A1"),
        # Not A1 notation, but the block has always accepted these
        ('"My Sheet"!A1:B2', "'My Sheet'!A1:B2"),
        (" Sheet1 !A1", "Sheet1!A1"),
        ("Sheet1!", "Sheet1!A:Z"),
        ("A1:B2", "A1:B2"),
        ("'Bob''s Sheet' !A1", "'Bob''s Sheet'!A1"),
        # A name alone is the whole sheet, not its columns A to Z
        ("'Q1!Plan'", "'Q1!Plan'"),
        ("'Sheet 1'", "'Sheet 1'"),
    ],
)
def test_read_sheet_range_sent_to_google(range_: str, sent: str) -> None:
    service = MagicMock()
    get = service.spreadsheets.return_value.values.return_value.get
    get.return_value.execute.return_value = {"values": [["cell"]]}

    result = GoogleSheetsReadBlock()._read_sheet(service, "spreadsheet-id", range_)

    assert result == [["cell"]]
    get.assert_called_once_with(spreadsheetId="spreadsheet-id", range=sent)


def _service_with_sheet(title: str) -> MagicMock:
    service = MagicMock()
    spreadsheets = service.spreadsheets.return_value
    properties = {
        "sheetId": 7,
        "title": title,
        "gridProperties": {"rowCount": 10, "columnCount": 28},
    }
    spreadsheets.get.return_value.execute.return_value = {
        "sheets": [{"properties": properties}]
    }
    spreadsheets.values.return_value.get.return_value.execute.return_value = {
        "values": [["cell"]]
    }
    return service


# "Q1" stays quoted, because a bare Q1 is a cell on the first sheet.
@pytest.mark.parametrize(
    ("title", "quoted"), [("Bob's Sheet", "'Bob''s Sheet'"), ("Q1", "'Q1'")]
)
def test_blocks_that_take_a_sheet_name_quote_it(title: str, quoted: str) -> None:
    service = _service_with_sheet(title)
    spreadsheets = service.spreadsheets.return_value
    values = spreadsheets.values.return_value

    GoogleSheetsExportCsvBlock()._export_csv(service, "id", title, True)
    assert values.get.call_args.kwargs["range"] == quoted

    GoogleSheetsImportCsvBlock()._import_csv(service, "id", "a,b", title, "B2", False)
    values.clear.assert_not_called()
    assert values.update.call_args.kwargs["range"] == f"{quoted}!B2"
    assert values.update.call_args.kwargs["valueInputOption"] == "RAW"

    GoogleSheetsGetNotesBlock()._get_notes(service, "id", title, "A1:B2")
    assert spreadsheets.get.call_args.kwargs["ranges"] == [f"{quoted}!A1:B2"]


def test_csv_replacement_clears_and_writes_in_one_batch() -> None:
    service = _service_with_sheet("Bob's Sheet")
    spreadsheets = service.spreadsheets.return_value
    result = GoogleSheetsImportCsvBlock()._import_csv(
        service, "id", "00123,=2*3", "Bob's Sheet", "AA10", True
    )

    assert result["rows_imported"] == 1
    spreadsheets.batchUpdate.assert_called_once()
    clear, write = spreadsheets.batchUpdate.call_args.kwargs["body"]["requests"]
    assert clear["updateCells"] == {
        "range": {"sheetId": 7},
        "fields": "userEnteredValue",
    }
    cells = write["updateCells"]
    assert cells["start"] == {"sheetId": 7, "rowIndex": 9, "columnIndex": 26}
    assert cells["fields"] == "userEnteredValue"
    assert cells["rows"][0]["values"] == [
        {"userEnteredValue": {"stringValue": "00123"}},
        {"userEnteredValue": {"stringValue": "=2*3"}},
    ]


def test_csv_replacement_grows_the_target_sheet_in_the_same_batch() -> None:
    service = _service_with_sheet("First")
    spreadsheets = service.spreadsheets.return_value
    target = {
        "sheetId": 8,
        "title": "Data",
        "gridProperties": {"rowCount": 2, "columnCount": 2},
    }
    sheets = spreadsheets.get.return_value.execute.return_value["sheets"]
    sheets.append({"properties": target})

    GoogleSheetsImportCsvBlock()._import_csv(
        service, "id", "a\nb,c,d", "Data", "B2", True
    )

    spreadsheets.batchUpdate.assert_called_once()
    requests = spreadsheets.batchUpdate.call_args.kwargs["body"]["requests"]
    grow_rows, grow_columns, clear, write = requests
    assert grow_rows == {
        "appendDimension": {"sheetId": 8, "dimension": "ROWS", "length": 1}
    }
    assert grow_columns == {
        "appendDimension": {"sheetId": 8, "dimension": "COLUMNS", "length": 2}
    }
    assert clear["updateCells"]["range"] == {"sheetId": 8}
    assert write["updateCells"]["start"]["sheetId"] == 8


def test_csv_replacement_rejects_missing_sheet_before_writing() -> None:
    service = _service_with_sheet("First")
    with pytest.raises(ValueError, match="Sheet 'Data' not found"):
        GoogleSheetsImportCsvBlock()._import_csv(service, "id", "x", "Data", "A1", True)
    service.spreadsheets.return_value.batchUpdate.assert_not_called()


@pytest.mark.parametrize("start", ["B2:B2", "$b$2:B2"])
def test_csv_replacement_accepts_single_cell_ranges(start: str) -> None:
    service = _service_with_sheet("Data")
    GoogleSheetsImportCsvBlock()._import_csv(service, "id", "x", "Data", start, True)

    batch = service.spreadsheets.return_value.batchUpdate
    _, write = batch.call_args.kwargs["body"]["requests"]
    assert write["updateCells"]["start"] == {
        "sheetId": 7,
        "rowIndex": 1,
        "columnIndex": 1,
    }


def test_oversized_csv_replacement_fails_before_contacting_sheets() -> None:
    service = _service_with_sheet("Data")
    csv_data = "a,b\n" * 25_000 + "c"
    with pytest.raises(ValueError, match="50,000 cells"):
        GoogleSheetsImportCsvBlock()._import_csv(
            service, "id", csv_data, "", "A1", True
        )
    service.spreadsheets.assert_not_called()


def test_failed_csv_replacement_never_clears_separately() -> None:
    service = _service_with_sheet("Data")
    spreadsheets = service.spreadsheets.return_value
    error = RuntimeError("HTTP 429")
    spreadsheets.values.return_value.update.return_value.execute.side_effect = error
    spreadsheets.batchUpdate.return_value.execute.side_effect = error

    with pytest.raises(RuntimeError, match="HTTP 429"):
        GoogleSheetsImportCsvBlock()._import_csv(service, "id", "a,b", "", "A1", True)
    spreadsheets.values.return_value.clear.assert_not_called()


@pytest.mark.parametrize(
    ("search_range", "sent"),
    [
        ("", "'Bob''s Sheet'"),
        ("A1:B2", "'Bob''s Sheet'!A1:B2"),
        ("Bob's Sheet!A1:B2", "'Bob''s Sheet'!A1:B2"),
        ("'Bob''s Sheet'!A1:B2", "'Bob''s Sheet'!A1:B2"),
        ("'Bob''s Sheet' !A1:B2", "'Bob''s Sheet'!A1:B2"),
        ('"Bob\'s Sheet"!A1:B2', "'Bob''s Sheet'!A1:B2"),
        ("'Bob''s Sheet'", "'Bob''s Sheet'"),
    ],
)
def test_find_quotes_the_sheet_name(search_range: str, sent: str) -> None:
    service = _service_with_sheet("Bob's Sheet")

    result = GoogleSheetsFindBlock()._find_text(
        service, "id", "cell", -1, False, False, True, search_range
    )

    get = service.spreadsheets.return_value.values.return_value.get
    assert get.call_args.kwargs["range"] == sent
    assert [(found["sheet"], found["address"]) for found in result["locations"]] == [
        ("Bob's Sheet", "A1")
    ]


@pytest.mark.parametrize(
    ("search_range", "row", "expected"),
    [
        ("Orders!D7", ["paid"], (7, 4, "D7")),
        ("Orders!D7:D7", ["paid"], (7, 4, "D7")),
        ("Orders!AA7:AB7", ["", "paid"], (7, 28, "AB7")),
        ("Orders!Z7:AA7", ["", "paid"], (7, 27, "AA7")),
    ],
)
def test_find_returns_absolute_coordinates(
    search_range: str, row: list[str], expected: tuple[int, int, str]
) -> None:
    service = _service_with_sheet("Orders")
    get = service.spreadsheets.return_value.values.return_value.get
    get.return_value.execute.return_value = {"values": [row]}

    result = GoogleSheetsFindBlock()._find_text(
        service, "id", "paid", -1, False, False, True, search_range
    )

    (match,) = result["locations"]
    assert (match["row"], match["column"], match["address"]) == expected


@pytest.mark.parametrize(
    ("search_range", "read"),
    [("Orders!Statuses", "Orders!D7:E9"), ("Orders!E9:D7", "Orders!D7:E9")],
)
def test_find_counts_from_the_cells_google_says_it_read(
    search_range: str, read: str
) -> None:
    """A named range, or one typed backwards, doesn't start where it reads."""
    service = _service_with_sheet("Orders")
    get = service.spreadsheets.return_value.values.return_value.get
    get.return_value.execute.return_value = {"range": read, "values": [["", "paid"]]}

    result = GoogleSheetsFindBlock()._find_text(
        service, "id", "paid", -1, False, False, True, search_range
    )

    assert [found["address"] for found in result["locations"]] == ["E7"]


def test_find_places_a_match_on_a_sheet_whose_title_looks_like_a_range() -> None:
    service = _service_with_sheet("Q1!C5:D7")

    result = GoogleSheetsFindBlock()._find_text(
        service, "id", "cell", -1, False, False, True, ""
    )

    assert [found["address"] for found in result["locations"]] == ["A1"]


@pytest.mark.parametrize("range_", ["''!A1", "''", '""!A1', " !A1"])
def test_read_and_find_reject_an_empty_sheet_name(range_: str) -> None:
    service = _service_with_sheet("Sheet1")

    with pytest.raises(ValueError, match="Sheet name cannot be empty"):
        GoogleSheetsReadBlock()._read_sheet(service, "id", range_)
    with pytest.raises(ValueError, match="Sheet name cannot be empty"):
        GoogleSheetsFindBlock()._find_text(
            service, "id", "cell", -1, False, False, True, range_
        )
    service.spreadsheets.return_value.values.return_value.get.assert_not_called()


@pytest.mark.parametrize(
    ("a1_range", "sheet_name"),
    [
        ("'Bob''s Sheet'!A1:B2", "Bob's Sheet"),
        ("'Q1!Plan'!A1:B2", "Q1!Plan"),
        ("'Sheet 1'!A1:B2", "Sheet 1"),
        ("Bob's Sheet!A1:B2", "Bob's Sheet"),
        ("'90s Music!A1:B2", "'90s Music"),
        ("Sheet1!A1:B2", "Sheet1"),
        ("A1:B2", "Sheet1"),
    ],
)
def test_format_cells_resolves_sheet_title(a1_range: str, sheet_name: str) -> None:
    service = _service_with_sheet(sheet_name)
    spreadsheets = service.spreadsheets.return_value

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
    service = _service_with_sheet("Sheet1")

    result = GoogleSheetsFormatBlock()._format_cells(
        service, "spreadsheet-id", "''!A1:B2", {}, {}, False, False, 10
    )

    assert result == {"error": "Sheet name cannot be empty"}
    service.spreadsheets.assert_not_called()
