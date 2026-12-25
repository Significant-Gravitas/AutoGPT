import asyncio
import csv
import io
import logging
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._person import PersonUse
from backend.data.execution import ExecutionContext
from backend.data.model import ContributorDetails, SchemaField
from backend.util.file import get_exec_file_path, store_media_file
from backend.util.file_content_parser import (
    check_xlsx_sheet_xml,
    check_xlsx_unpacked_size,
    xlsx_sheet_shape,
)
from backend.util.type import MediaFileType

logger = logging.getLogger(__name__)

# What the rows output may hold: the UTF-8 bytes of its names and values plus
# ROWS_ITEM_SIZE per row and per cell, and the UTF-8 bytes of the names it holds.
MAX_ROWS_SIZE = 100_000_000
ROWS_ITEM_SIZE = 64
MAX_ROWS_NAMES_SIZE = 10_000_000
# Rows of an Excel sheet are converted a few at a time, up to either budget.
XLSX_CHUNK_CELLS = 50_000
XLSX_CHUNK_CHARACTERS = 1_000_000
# The padded cells one read converts: every row is padded to the sheet's
# widest and a read returns fewer cells than that, so MAX_ROWS_SIZE cannot.
MAX_XLSX_CELLS_CONVERTED = 2_000_000


class ReadSpreadsheetBlock(Block):
    # Their id goes only in the line reporting a refused read; the file it reads
    # is the run's own, through store_media_file.
    person_use = PersonUse.NOTHING_OF_THEIRS

    class Input(BlockSchemaInput):
        contents: str | None = SchemaField(
            description="The contents of the CSV/spreadsheet data to read",
            placeholder="a, b, c\n1,2,3\n4,5,6",
            default=None,
            advanced=False,
        )
        file_input: MediaFileType | None = SchemaField(
            description="CSV or Excel file to read from (URL, data URI, or local path). Excel files are automatically converted to CSV",
            default=None,
            advanced=False,
        )
        sheet_name: str | None = SchemaField(
            description="Name of the worksheet to read from an Excel file. Defaults to the first sheet.",
            default=None,
        )
        delimiter: str = SchemaField(
            description="The delimiter used in the CSV/spreadsheet data",
            default=",",
        )
        quotechar: str = SchemaField(
            description="The character used to quote fields",
            default='"',
        )
        escapechar: str = SchemaField(
            description="The character used to escape the delimiter",
            default="\\",
        )
        has_header: bool = SchemaField(
            description="Whether the CSV file has a header row",
            default=True,
        )
        skip_rows: int = SchemaField(
            description="The number of rows to skip from the start of the file",
            default=0,
        )
        strip: bool = SchemaField(
            description="Whether to strip whitespace from the values",
            default=True,
        )
        skip_columns: list[str] = SchemaField(
            description="The columns to skip from the start of the row",
            default_factory=list,
        )
        produce_singular_result: bool = SchemaField(
            description="If True, yield individual 'row' outputs only (can be slow). If False, yield both 'rows' (all data)",
            default=False,
        )
        max_rows: int | None = SchemaField(
            description="The most rows to read after skip_rows. Set it to read a large spreadsheet in pages, starting each page at next_skip_rows; empty reads every row, or fails if they are too large to output at once. An Excel sheet is measured in full for every page, so fewer, larger pages cost less.",
            default=None,
            ge=1,
        )

    class Output(BlockSchemaOutput):
        row: dict[str, str] = SchemaField(
            description="The data produced from each row in the spreadsheet"
        )
        rows: list[dict[str, str]] = SchemaField(
            description="All the data in the spreadsheet as a list of rows"
        )
        next_skip_rows: int = SchemaField(
            description="Only when rows are left after this read: the skip_rows that reads the next page"
        )

    def __init__(self):
        super().__init__(
            id="acf7625e-d2cb-4941-bfeb-2819fc6fc015",
            input_schema=ReadSpreadsheetBlock.Input,
            output_schema=ReadSpreadsheetBlock.Output,
            description="Reads CSV and Excel files and outputs the data as a list of dictionaries and individual rows. Excel files are automatically converted to CSV format.",
            contributors=[ContributorDetails(name="Nicholas Tindle")],
            categories={BlockCategory.TEXT, BlockCategory.DATA},
            test_input=[
                {
                    "contents": "a, b, c\n1,2,3\n4,5,6",
                    "produce_singular_result": False,
                },
                {
                    "contents": "a, b, c\n1,2,3\n4,5,6",
                    "produce_singular_result": True,
                },
            ],
            test_output=[
                (
                    "rows",
                    [
                        {"a": "1", "b": "2", "c": "3"},
                        {"a": "4", "b": "5", "c": "6"},
                    ],
                ),
                ("row", {"a": "1", "b": "2", "c": "3"}),
                ("row", {"a": "4", "b": "5", "c": "6"}),
            ],
            effect=BlockEffect.READ,
        )

    async def run(
        self, input_data: Input, *, execution_context: ExecutionContext, **_kwargs
    ) -> BlockOutput:
        # Determine data source - prefer file_input if provided, otherwise use contents
        file_path = None
        if input_data.file_input:
            stored_file_path = await store_media_file(
                file=input_data.file_input,
                execution_context=execution_context,
                return_format="for_local_processing",
            )

            # Get full file path
            assert execution_context.graph_exec_id  # Validated by store_media_file
            file_path = get_exec_file_path(
                execution_context.graph_exec_id, stored_file_path
            )
            if not Path(file_path).exists():
                raise ValueError(f"File does not exist: {file_path}")
        elif not input_data.contents:
            raise ValueError("Either 'contents' or 'file_input' must be provided")

        try:
            rows, next_skip_rows = await asyncio.to_thread(
                _read_rows, input_data, file_path
            )
        except RowsTooLarge as refusal:
            logger.error(
                "Read Spreadsheet refused a read over an output limit",
                extra={
                    "user_id": execution_context.user_id,
                    "limit": refusal.limit_name,
                    "counted": refusal.counted,
                    "cap": refusal.limit,
                },
            )
            raise

        if input_data.produce_singular_result:
            for processed_row in rows:
                yield "row", processed_row
        else:
            yield "rows", rows
        if next_skip_rows is not None:
            yield "next_skip_rows", next_skip_rows


def _read_rows(
    input_data: ReadSpreadsheetBlock.Input, file_path: str | None
) -> tuple[list[dict[str, str]], int | None]:
    """The rows to output, and the skip_rows of the next page when rows are left."""
    with _csv_lines(input_data, file_path) as (lines, skip_rows, sheet_rows):
        reader = csv.reader(
            lines,
            delimiter=input_data.delimiter,
            quotechar=input_data.quotechar,
            escapechar=input_data.escapechar,
        )

        # Blank lines before the header count toward skip_rows. A header whose
        # cells are all empty is still the header: skipping it would make the
        # first data row the header and lose its values.
        blank_lines = 0
        header = None
        if input_data.has_header:
            # Empty input has no header row.
            header = next(reader, None)
            while header == []:
                blank_lines += 1
                skip_rows = max(skip_rows - 1, 0)
                header = next(reader, None)
            if header is not None:
                if input_data.strip:
                    header = [h.strip() for h in header]
                header = _unique_column_names(header)

        for _ in range(skip_rows):
            if next(reader, None) is None:
                break

        header_names = set(header or [])
        extra_names: dict[int, str] = {}

        def column_key(i: int) -> str:
            if not header:
                return str(i)
            if i < len(header):
                return header[i]
            # A row with more fields than the header keeps the extra values,
            # under the same key in every row.
            if i not in extra_names:
                extra_names[i] = _claim_name(f"column_{i + 1}", header_names, {})
            return extra_names[i]

        skip_columns = set(input_data.skip_columns)

        def process_row(row):
            data = {}
            for i, value in enumerate(row):
                if str(i) not in skip_columns:
                    data[column_key(i)] = value.strip() if input_data.strip else value
            return data

        rows, read = _collect_rows(
            reader,
            process_row,
            input_data.max_rows,
            stop_at_cap=_is_excel(file_path),
        )
    if read is not None and sheet_rows[0] is not None and read >= sheet_rows[0]:
        # The page ended with the sheet, so there is no next one.
        read = None
    if read is None:
        return rows, None
    return rows, max(input_data.skip_rows, blank_lines) + read


@contextmanager
def _csv_lines(
    input_data: ReadSpreadsheetBlock.Input, file_path: str | None
) -> Iterator[tuple[Iterable[str], int, list[int | None]]]:
    """The lines to parse as CSV, how many rows after the header to skip, and the
    data rows the sheet holds once read, which only an Excel file knows."""
    sheet_rows: list[int | None] = [None]
    if file_path is None:
        contents = (input_data.contents or "").removeprefix("\ufeff")
        yield io.StringIO(contents), input_data.skip_rows, sheet_rows
    elif _is_excel(file_path):
        # Excel files are converted to CSV, skipping rows before converting them.
        with closing(_xlsx_csv_lines(file_path, input_data, sheet_rows)) as lines:
            yield lines, 0, sheet_rows
    else:
        with open(file_path, encoding="utf-8-sig") as lines:
            yield lines, input_data.skip_rows, sheet_rows


def _xlsx_csv_lines(
    file_path: str, input_data: ReadSpreadsheetBlock.Input, sheet_rows: list[int | None]
) -> Generator[str, None, None]:
    """The sheet's CSV lines, as pandas' ``read_excel`` then ``to_csv`` write them,
    from the header row on and past the rows skip_rows skips, a few rows at a time.
    """
    try:
        from openpyxl import load_workbook

        workbook_file = io.BytesIO(Path(file_path).read_bytes())
        check_xlsx_unpacked_size(workbook_file, source="spreadsheet_block")
        check_xlsx_sheet_xml(workbook_file, source="spreadsheet_block")
        workbook = load_workbook(
            workbook_file, read_only=True, data_only=True, keep_links=False
        )
        try:
            sheet = _worksheet(workbook, input_data.sheet_name)
            last_row, width = xlsx_sheet_shape(sheet, source="spreadsheet_block")
            skipped = range(
                int(input_data.has_header) + 1,
                int(input_data.has_header) + input_data.skip_rows + 1,
            )
            # How many skipped rows the sheet has, by arithmetic: a skip_rows
            # the sheet never reaches is not walked.
            skipped_here = max(0, min(skipped.stop, last_row + 1) - skipped.start)
            sheet_rows[0] = max(0, last_row - skipped_here - int(input_data.has_header))
            # The walk ends with the page, so no row past it is read or
            # converted, and a row past it cannot refuse the page.
            walk_to = last_row
            if input_data.max_rows is not None:
                walk_to = min(
                    walk_to,
                    int(input_data.has_header)
                    # skip_rows takes any int, and a negative one skips nothing.
                    + max(input_data.skip_rows, 0) + input_data.max_rows,
                )
            if walk_to < 1:
                # openpyxl reads max_row=0 as no bound, and walks the sheet.
                return
            per_chunk = max(1, XLSX_CHUNK_CELLS // max(width, 1))
            first_seen: dict[tuple[int, bool], Any] = {}
            skip_columns = set(input_data.skip_columns)
            chunk: list[list[Any]] = []
            characters = converted = 0
            chunk_holds_first_row = False
            for number, cells in enumerate(sheet.iter_rows(max_row=walk_to), 1):
                # A skipped row is read too: its values set what later ones print as.
                values = _row_values(cells, first_seen)
                if number in skipped:
                    continue
                # Padded after the skip, because the padding of a row nothing
                # returns is the sheet's width for cells no cap counts.
                values += [""] * (width - len(values))
                if input_data.has_header and number == 1:
                    # The header carries every cell, because its text is what names
                    # the columns, so the names budget bounds the header itself.
                    _refuse_a_header_over_its_budget(values)
                elif skip_columns:
                    values = _without_skipped(values, skip_columns)
                row_characters = sum(
                    _utf8_size(str(value))
                    for i, value in enumerate(values)
                    if str(i) not in skip_columns
                )
                if row_characters > MAX_ROWS_SIZE:
                    # The rows read so far are a page of their own; the caller gets
                    # them, and the row too large to return starts the next page.
                    yield from _flush(chunk, input_data, chunk_holds_first_row)
                    raise SheetReadTooLarge(
                        "A row of the sheet is too large for this block to read; "
                        "skip some of its columns.",
                        "MAX_ROWS_SIZE",
                        row_characters,
                        MAX_ROWS_SIZE,
                    )
                converted += len(values)
                if converted > MAX_XLSX_CELLS_CONVERTED:
                    yield from _flush(chunk, input_data, chunk_holds_first_row)
                    raise SheetReadTooLarge(
                        "The sheet has more cells to convert than one read takes. "
                        "Read it in pages: set max_rows, and pass each read's "
                        "next_skip_rows as the next read's skip_rows. Use fewer rows "
                        "a page if a page still refuses; skipping columns does not "
                        "help, because their place in the row is still converted.",
                        "MAX_XLSX_CELLS_CONVERTED",
                        converted,
                        MAX_XLSX_CELLS_CONVERTED,
                    )
                if not chunk:
                    chunk_holds_first_row = number == 1
                chunk.append(values)
                characters += row_characters
                if len(chunk) == per_chunk or characters >= XLSX_CHUNK_CHARACTERS:
                    yield from _flush(chunk, input_data, chunk_holds_first_row)
                    chunk, characters = [], 0
            yield from _flush(chunk, input_data, chunk_holds_first_row)
        finally:
            workbook.close()
    except RowsTooLarge:
        raise
    except Exception as e:
        raise ValueError(f"Unable to read Excel file: {e}") from e


def _flush(
    chunk: list[list[Any]],
    input_data: ReadSpreadsheetBlock.Input,
    holds_first_row: bool,
) -> Iterator[str]:
    if chunk:
        yield from _rows_as_csv(chunk, input_data, holds_first_row=holds_first_row)


def _is_excel(file_path: str | None) -> bool:
    return file_path is not None and Path(file_path).suffix.lower() in (".xlsx", ".xls")


def _worksheet(workbook: Any, sheet_name: str | None) -> Any:
    # The sheet read_excel picks, with its error for a name the workbook lacks.
    if not sheet_name:
        return workbook.worksheets[0]
    if sheet_name not in [sheet.title for sheet in workbook.worksheets]:
        raise ValueError(f"Worksheet named '{sheet_name}' not found")
    return workbook[sheet_name]


def _row_values(
    cells: tuple[Any, ...], first_seen: dict[tuple[int, bool], Any]
) -> list[Any]:
    """A row's values as read_excel trims them; the caller pads them to the width.

    pandas' parser gives each column's later values that equal an earlier one
    the earlier one, so a 0 below a False reads "False". Among cell values only
    0/False and 1/True are equal and print differently, so ``first_seen`` keeps
    those per column, for the whole sheet.
    """
    values = [_cell_value(cell) for cell in cells]
    while values and values[-1] == "":
        values.pop()
    for column, value in enumerate(values):
        if isinstance(value, int) and value in (0, 1):
            values[column] = first_seen.setdefault((column, value == 1), value)
    return values


def _refuse_a_header_over_its_budget(values: list[Any]) -> None:
    characters = sum(_utf8_size(str(value)) for value in values)
    if characters > MAX_ROWS_NAMES_SIZE:
        raise SheetReadTooLarge(
            "The sheet's header is too large to name the columns of this read. "
            "Turn off has_header to read that row as data instead.",
            "MAX_ROWS_NAMES_SIZE",
            characters,
            MAX_ROWS_NAMES_SIZE,
        )


def _without_skipped(values: list[Any], skip_columns: set[str]) -> list[Any]:
    """The row with the values skip_columns drops blanked, keeping their
    positions, so the CSV holds no more than the read returns."""
    return ["" if str(i) in skip_columns else value for i, value in enumerate(values)]


def _rows_as_csv(
    data: list[list[Any]],
    input_data: ReadSpreadsheetBlock.Input,
    *,
    holds_first_row: bool = True,
) -> io.StringIO:
    """Rows of values as read_excel parses them, written to CSV."""
    from pandas.io.parsers import TextParser

    # dtype=object and keep_default_na=False keep the sheet's own values:
    # "N/A"/"NULL"/"NaN" stay text instead of being read as missing, and a gap
    # in a numeric column doesn't upcast it to float (turning 12 into "12.0").
    # header=None hands every row, header included, to the CSV reader, so
    # pandas doesn't rename duplicate or blank headers.
    frame = TextParser(
        data,
        header=None,
        dtype=object,
        keep_default_na=False,
        skip_blank_lines=False,
    ).read()
    if not holds_first_row and frame.size and isinstance(data[0][0], str):
        # Every parser strips a BOM from its first value; read_excel parses the
        # sheet with one, so only its first cell loses one.
        frame.iat[0, 0] = data[0][0]
    # Write the CSV with the same dialect it is parsed with, otherwise a
    # non-default delimiter yields a single column.
    text = io.StringIO()
    frame.to_csv(
        text,
        index=False,
        header=False,
        sep=input_data.delimiter,
        quotechar=input_data.quotechar,
        escapechar=input_data.escapechar,
    )
    text.seek(0)
    return text


def _cell_value(cell: Any) -> Any:
    # pandas' openpyxl conversion: whole numbers as int, errors ("e") as missing.
    if cell.value is None:
        return ""
    if cell.data_type == "e":
        return float("nan")
    if cell.data_type == "n":
        whole = int(cell.value)
        return whole if whole == cell.value else float(cell.value)
    return cell.value


def _collect_rows(
    reader: Iterable[list[str]],
    process_row: Callable[[list[str]], dict[str, str]],
    max_rows: int | None,
    *,
    stop_at_cap: bool = False,
) -> tuple[list[dict[str, str]], int | None]:
    """Process up to ``max_rows`` rows within the rows limits, and how many rows
    the reader gave for them, blank ones included, when rows are left after them.

    With ``stop_at_cap`` the reader is not asked for the row after the page, so
    the caller says whether rows are left from what it knows of the source.
    """
    rows = []
    read = size = names_size = 0
    try:
        for row in reader:
            if row and max_rows is not None and len(rows) >= max_rows:
                return rows, read
            read += 1
            # csv.reader yields [] for a blank line; don't turn those into {} rows.
            if not row:
                continue
            processed = process_row(row)
            names = sum(_utf8_size(name) for name in processed)
            values = sum(_utf8_size(value) for value in processed.values())
            names_size += names
            size += ROWS_ITEM_SIZE * (1 + len(processed)) + names + values
            if size > MAX_ROWS_SIZE or names_size > MAX_ROWS_NAMES_SIZE:
                over_names = names_size > MAX_ROWS_NAMES_SIZE
                limit_name = "MAX_ROWS_NAMES_SIZE" if over_names else "MAX_ROWS_SIZE"
                counted, limit = (
                    (names_size, MAX_ROWS_NAMES_SIZE)
                    if over_names
                    else (size, MAX_ROWS_SIZE)
                )
                if not rows:
                    raise RowsTooLarge(
                        "A row of the spreadsheet is too large for this block to "
                        "output; skip some of its columns.",
                        limit_name,
                        counted,
                        limit,
                    )
                # Without max_rows a read past the limits is refused, not cut to
                # its first page: never part of a spreadsheet taken for all of it.
                if max_rows is None:
                    raise RowsTooLarge(
                        "The spreadsheet is too large for this block to output at "
                        "once. Read it in pages: set max_rows, and pass each read's "
                        "next_skip_rows as the next read's skip_rows. Or skip some "
                        "columns.",
                        limit_name,
                        counted,
                        limit,
                    )
                return rows, read - 1
            rows.append(processed)
            if stop_at_cap and max_rows is not None and len(rows) >= max_rows:
                return rows, read
    except SheetReadTooLarge:
        # What the sheet holds past the page ends the page it falls in; the
        # caller gets the rows before it, and the next page starts there.
        if not rows or max_rows is None:
            raise
        return rows, read
    return rows, None


class RowsTooLarge(ValueError):
    """A read is past one of the limits on what the rows output may hold."""

    def __init__(self, message: str, limit_name: str, counted: int, limit: int):
        super().__init__(message)
        self.limit_name, self.counted, self.limit = limit_name, counted, limit


class SheetReadTooLarge(RowsTooLarge):
    """A sheet holds more in one row, or in cells to convert, than one read
    takes, raised while reading it."""


def _utf8_size(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode())


def _unique_column_names(header: list[str]) -> list[str]:
    """Turn header cells into distinct dict keys.

    The first cell with a given text keeps it. A blank cell becomes
    ``column_<position>`` and a repeat gets ``_2``, ``_3``…, skipping every
    name a header cell has in the file, so no column overwrites another and a
    key always names the column whose header it is.
    """
    taken = {name for name in header if name}
    suffixes: dict[str, int] = {}
    seen: set[str] = set()
    names = []
    for i, name in enumerate(header):
        if name and name not in seen:
            seen.add(name)
            names.append(name)
        else:
            names.append(_claim_name(name or f"column_{i + 1}", taken, suffixes))
    return names


def _claim_name(base: str, taken: set[str], suffixes: dict[str, int]) -> str:
    """Return ``base``, or ``base_<n>`` with the lowest free n, and mark it taken.

    ``suffixes`` remembers where each base's search stopped. Names are only
    ever added to ``taken``, so every lower suffix is still taken, and a
    header of many repeats is named in linear time.
    """
    name, n = base, suffixes.get(base, 2)
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    suffixes[base] = n
    taken.add(name)
    return name
