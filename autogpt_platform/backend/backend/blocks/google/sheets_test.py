"""Tests for Google Sheets block credential handling and row updates.

The credential tests pin the contract for the systemic auto-credential None-guard in
``Block._execute()``: any block with an auto-credential field (via
``GoogleDriveFileField`` etc.) that's called without resolved
credentials must surface a clean, user-facing ``BlockExecutionError``
— never a wrapped ``TypeError`` (missing required kwarg) or
``AttributeError`` deep in the provider SDK.
"""

import pytest

from backend.blocks.google.sheets import (
    GoogleSheetsReadBlock,
    GoogleSheetsRemoveDuplicatesBlock,
    GoogleSheetsSortBlock,
    GoogleSheetsUpdateRowBlock,
    SortOrder,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError


@pytest.mark.asyncio
async def test_sheets_read_missing_credentials_yields_clean_error():
    """Valid spreadsheet but no resolved credentials -> the systemic
    None-guard in ``Block._execute()`` yields a ``Missing credentials``
    error before ``run()`` is entered."""
    block = GoogleSheetsReadBlock()
    input_data = {
        "spreadsheet": {
            "id": "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
            "name": "Test Spreadsheet",
            "mimeType": "application/vnd.google-apps.spreadsheet",
        },
        "range": "Sheet1!A1:B2",
    }

    with pytest.raises(BlockExecutionError, match="Missing credentials"):
        async for _ in block.execute(input_data, execution_context=ExecutionContext()):
            pass


@pytest.mark.asyncio
async def test_sheets_read_no_spreadsheet_still_hits_credentials_guard():
    """When neither spreadsheet nor credentials are present, the
    credentials guard fires first (it runs before we hand off to
    ``run()``). The user-facing message should still be the clean
    ``Missing credentials`` one, not an opaque ``TypeError``."""
    block = GoogleSheetsReadBlock()
    input_data = {"range": "Sheet1!A1:B2"}  # no spreadsheet, no credentials

    with pytest.raises(BlockExecutionError, match="Missing credentials"):
        async for _ in block.execute(input_data, execution_context=ExecutionContext()):
            pass


@pytest.mark.asyncio
async def test_sheets_read_upstream_chained_value_skips_guard(mocker):
    """A spreadsheet value chained in from an upstream input block (e.g.
    ``AgentGoogleDriveFileInputBlock``) carries a resolved
    ``_credentials_id`` that ``_acquire_auto_credentials`` didn't have
    visibility into at prep time. The systemic None-guard must NOT
    preempt run() in that case — otherwise every chained Drive-picker
    pattern crashes with a bogus ``Missing credentials`` error.

    We short-circuit past the guard by patching the Google API client
    build; any error that escapes from run() is fine as long as the
    ``Missing credentials`` message never surfaces."""
    # Patch out the real Google Sheets client build so we don't hit the
    # network and can detect we reached the provider SDK.
    mocker.patch(
        "googleapiclient.discovery.build",
        side_effect=RuntimeError("api-boundary-reached"),
    )

    block = GoogleSheetsReadBlock()
    input_data = {
        "spreadsheet": {
            "_credentials_id": "upstream-chained-cred-id",
            "id": "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
            "name": "Upstream-chained sheet",
            "mimeType": "application/vnd.google-apps.spreadsheet",
        },
        "range": "Sheet1!A1:B2",
    }

    with pytest.raises(Exception) as exc_info:
        async for _ in block.execute(input_data, execution_context=ExecutionContext()):
            pass

    # The guard should skip (chained data present) and let us reach run(),
    # which then hits the patched provider-SDK boundary. A "Missing
    # credentials" error here would mean the None-guard broke the
    # documented AgentGoogleDriveFileInputBlock chaining pattern.
    assert "Missing credentials" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_sheets_read_upstream_chained_with_explicit_none_cred_id_skips_guard(
    mocker,
):
    """Sentry HIGH regression (thread PRRT_kwDOJKSTjM58sJfA): the
    documented chained-upstream pattern ships the spreadsheet dict with
    ``_credentials_id=None`` — the executor fills in the resolved id
    between prep time and ``run()``. The previous ``_base.py`` guard
    used ``field_value.get("_credentials_id")`` and treated the falsy
    ``None`` value as "missing", raising ``BlockExecutionError`` on
    every chained graph.

    Pin the contract: the presence of the ``_credentials_id`` key — not
    its truthiness — is what signals "trust the skip". A dict with
    ``_credentials_id: None`` must not preempt run()."""
    mocker.patch(
        "googleapiclient.discovery.build",
        side_effect=RuntimeError("api-boundary-reached"),
    )

    block = GoogleSheetsReadBlock()
    input_data = {
        "spreadsheet": {
            "_credentials_id": None,  # explicit None — chained-upstream shape
            "id": "1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms",
            "name": "Upstream-chained sheet (None cred_id)",
            "mimeType": "application/vnd.google-apps.spreadsheet",
        },
        "range": "Sheet1!A1:B2",
    }

    with pytest.raises(Exception) as exc_info:
        async for _ in block.execute(input_data, execution_context=ExecutionContext()):
            pass

    # The guard must not raise "Missing credentials" for this shape.
    # We expect to reach run() and hit the patched provider-SDK boundary.
    assert "Missing credentials" not in str(exc_info.value)


def test_remove_duplicates_compares_columns_beyond_the_header(mocker):
    service = mocker.Mock()
    spreadsheets = service.spreadsheets.return_value
    spreadsheets.get.return_value.execute.return_value = {
        "sheets": [{"properties": {"title": "Orders", "sheetId": 7}}]
    }
    cells = spreadsheets.values.return_value
    cells.get.return_value.execute.return_value = {
        "values": [
            ["Customer", "Product"],
            ["Lee", "Book", "A123"],
            ["Lee", "Book", "B456"],
        ]
    }

    result = GoogleSheetsRemoveDuplicatesBlock()._remove_duplicates(
        service, "spreadsheet-id", "Orders", columns=[], keep="first", match_case=False
    )

    spreadsheets.batchUpdate.assert_not_called()
    assert result["removed_count"] == 0
    assert result["remaining_rows"] == 3


@pytest.mark.parametrize(
    "first_row, has_header, secondary_column, expected_indices",
    [
        (["B", "20"], False, "", [1]),
        (["B", "A"], False, "A", [1, 0]),
        (["X"], False, "", [1]),
        (["B", "A"], True, "A", [0, 1]),
    ],
)
def test_sort_sheet_resolves_columns(
    mocker, first_row, has_header, secondary_column, expected_indices
):
    service = mocker.Mock()
    spreadsheets = service.spreadsheets.return_value
    spreadsheets.get.return_value.execute.return_value = {
        "sheets": [{"properties": {"title": "Orders", "sheetId": 7}}]
    }
    cells = spreadsheets.values.return_value
    cells.get.return_value.execute.return_value = {"values": [first_row]}

    GoogleSheetsSortBlock()._sort_sheet(
        service,
        "id",
        "Orders",
        "B",
        SortOrder.ASCENDING,
        secondary_column,
        SortOrder.DESCENDING,
        has_header,
    )

    body = spreadsheets.batchUpdate.call_args.kwargs["body"]
    sort_range = body["requests"][0]["sortRange"]
    indices = [spec["dimensionIndex"] for spec in sort_range["sortSpecs"]]
    assert indices == expected_indices
    assert sort_range["range"]["startRowIndex"] == int(has_header)


def test_update_row_by_header_preserves_formula_in_other_column(mocker):
    service = mocker.Mock()
    spreadsheets = service.spreadsheets.return_value
    spreadsheets.get.return_value.execute.return_value = {
        "sheets": [{"properties": {"title": "Orders"}}]
    }
    cells = spreadsheets.values.return_value
    cells.get.return_value.execute.side_effect = [
        {"values": [["Amount", "Status"]]},
        {"values": [["60", "Pending"]]},  # Sheets renders the Amount formula as "60".
    ]

    result = GoogleSheetsUpdateRowBlock()._update_row(
        service,
        spreadsheet_id="spreadsheet-id",
        sheet_name="Orders",
        row_index=2,
        values=[],
        dict_values={"Status": "Shipped"},
    )

    cells.update.assert_called_once_with(
        spreadsheetId="spreadsheet-id",
        range="Orders!A2",
        valueInputOption="USER_ENTERED",
        body={"values": [[None, "Shipped"]]},
    )
    cells.update.return_value.execute.assert_called_once_with()
    assert result == {"success": True, "updatedCells": 1}
