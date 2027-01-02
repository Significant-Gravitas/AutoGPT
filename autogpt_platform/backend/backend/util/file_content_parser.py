"""Parse file content into structured Python objects based on file format.

Used by the ``@@agptfile:`` expansion system to eagerly parse well-known file
formats into native Python types *before* schema-driven coercion runs.  This
lets blocks with ``Any``-typed inputs receive structured data rather than raw
strings, while blocks expecting strings get the value coerced back via
``convert()``.

Supported formats:

- **JSON** (``.json``) — arrays and objects are promoted; scalars stay as strings
- **JSON Lines** (``.jsonl``, ``.ndjson``) — each non-empty line parsed as JSON;
  when all lines are dicts with the same keys (tabular data), output is
  ``list[list[Any]]`` with a header row, consistent with CSV/Parquet/Excel;
  otherwise returns a plain ``list`` of parsed values
- **CSV** (``.csv``) — ``csv.reader`` → ``list[list[str]]``
- **TSV** (``.tsv``) — tab-delimited → ``list[list[str]]``
- **YAML** (``.yaml``, ``.yml``) — parsed via PyYAML's safe loader within size
  limits; containers only
- **TOML** (``.toml``) — parsed via stdlib ``tomllib``
- **Parquet** (``.parquet``) — via pandas/pyarrow in a child process with cell,
  memory and time limits (``parquet_rows``) → ``list[list[Any]]`` with header row
- **Excel** (``.xlsx``) — via pandas/openpyxl → ``list[list[Any]]`` with header row
  (legacy ``.xls`` is **not** supported — only the modern OOXML format)

The **fallback contract** is enforced by :func:`parse_file_content`, not by
individual parser functions.  If a parser fails, including on content nested
too deeply to parse, ``parse_file_content`` returns the content it was given.
The one change is that bytes given for a known text format come back decoded
as UTF-8, with undecodable bytes replaced.  With
``strict=False`` the only exceptions that reach the caller are memory errors
(``MemoryError``, PyArrow's included) and process-control exceptions such as
``KeyboardInterrupt``.
"""

import csv
import io
import json
import logging
import sys
import tomllib
import zipfile
from collections.abc import Callable

# posixpath.splitext handles forward-slash URI paths correctly on all platforms,
# unlike os.path.splitext which uses platform-native separators.
from posixpath import join as posixjoin
from posixpath import normpath, splitext
from typing import IO, Any, Literal, Protocol, cast
from xml.parsers import expat

import sentry_sdk
import yaml

from backend.util.bounded_yaml import load_bounded_yaml
from backend.util.csv_delimiter import guess_delimiter
from backend.util.parquet_rows import read_parquet_rows
from backend.util.zip_member import (
    ZipMemberError,
    ZipMemberTooLarge,
    check_unpacked_size,
    iter_member,
)

logger = logging.getLogger(__name__)

# Limits on a YAML file's text and on the document it expands to. The
# expanded budget is YAML_EXPANSION_FACTOR times the text's size, kept between
# MIN_YAML_EXPANDED_BYTES and MAX_YAML_EXPANDED_BYTES.
MAX_YAML_BYTES = 10 * 1024 * 1024
MAX_YAML_EXPANDED_BYTES = 20 * 1024 * 1024
MIN_YAML_EXPANDED_BYTES = 1024 * 1024
YAML_EXPANSION_FACTOR = 8

# The .xlsx caps, per member and per workbook, checked before pandas reads it.
MAX_XLSX_MEMBER_BYTES = 50 * 1024 * 1024
MAX_XLSX_TOTAL_BYTES = 200 * 1024 * 1024
# What one sheet may read to: rows, cells the file lists, cells in one row (Excel's
# columns), cells in the table read from it, and characters of text.
MAX_XLSX_SHEET_ROWS = 1_048_576
MAX_XLSX_SHEET_CELLS_LISTED = 5_000_000
# What reading the sheet steps through: openpyxl pads each row to its own
# last listed cell, so a row's far-right cell costs every column before it.
MAX_XLSX_SHEET_CELLS_WALKED = 5_000_000
MAX_XLSX_ROW_CELLS = 16_384
MAX_XLSX_SHEET_CELLS = 500_000
MAX_XLSX_SHEET_CHARACTERS = 32 * 1024 * 1024
# How deep any member's XML may nest, whatever its root element, since openpyxl
# builds a tree per part it reads. A rich workbook's deepest is its theme, at nine.
MAX_XLSX_XML_DEPTH = 256
# The cells a sheet may list, plus a row per cell to carry them: what
# load_workbook builds an object per for a sheet with no <dimension>.
MAX_XLSX_SHEET_XML_ELEMENTS = MAX_XLSX_SHEET_CELLS_LISTED + MAX_XLSX_SHEET_ROWS
# What every member holds together: the cap above bounds one part, and a workbook
# may hold any number. Measured: an 86 MB four-sheet text workbook holds 4,960,394.
MAX_XLSX_WORKBOOK_XML_ELEMENTS = 20_000_000
_ENTITY_DECLARED = "the member declares an XML entity"

# ---------------------------------------------------------------------------
# Extension / MIME → format label mapping
# ---------------------------------------------------------------------------

_EXT_TO_FORMAT: dict[str, str] = {
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".csv": "csv",
    ".tsv": "tsv",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".parquet": "parquet",
    ".xlsx": "xlsx",
}

MIME_TO_FORMAT: dict[str, str] = {
    "application/json": "json",
    "application/x-ndjson": "jsonl",
    "application/jsonl": "jsonl",
    "text/csv": "csv",
    "text/tab-separated-values": "tsv",
    "application/x-yaml": "yaml",
    "application/yaml": "yaml",
    "text/yaml": "yaml",
    "application/toml": "toml",
    "application/vnd.apache.parquet": "parquet",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
}

# Formats that require raw bytes rather than decoded text.
BINARY_FORMATS: frozenset[str] = frozenset({"parquet", "xlsx"})


# ---------------------------------------------------------------------------
# Public API  (top-down: main functions first, helpers below)
# ---------------------------------------------------------------------------


def infer_format_from_uri(uri: str) -> str | None:
    """Return a format label based on URI extension or MIME fragment.

    Returns ``None`` when the format cannot be determined — the caller should
    fall back to returning the content as a plain string.
    """
    # 1. Check MIME fragment  (workspace://abc123#application/json)
    if "#" in uri:
        _, fragment = uri.rsplit("#", 1)
        fmt = MIME_TO_FORMAT.get(fragment.lower())
        if fmt:
            return fmt

    # 2. Check file extension from the path portion.
    #    Strip the fragment first so ".json#mime" doesn't confuse splitext.
    path = uri.split("#")[0].split("?")[0]
    _, ext = splitext(path)
    fmt = _EXT_TO_FORMAT.get(ext.lower())
    if fmt is not None:
        return fmt

    # Legacy .xls is not supported — map it so callers can produce a
    # user-friendly error instead of returning garbled binary.
    if ext.lower() == ".xls":
        return "xls"

    return None


def parse_file_content(content: str | bytes, fmt: str, *, strict: bool = False) -> Any:
    """Parse *content* according to *fmt* and return a native Python value.

    When *strict* is ``False`` (default), returns *content* if *fmt* is not
    recognised or a parse error occurs. Bytes given for a known text format
    come back decoded as UTF-8, with undecodable bytes replaced; anything else
    comes back unchanged.
    Memory errors and process-control exceptions propagate from this function in
    either mode.

    When *strict* is ``True``, parsing errors are propagated to the caller.
    A parser recursion error is reported as a ``ValueError``.
    Unrecognised formats or type mismatches (e.g. text for a binary format)
    still return *content* unchanged without raising.
    """
    if fmt == "xls":
        return (
            "[Unsupported format] Legacy .xls files are not supported. "
            "Please re-save the file as .xlsx (Excel 2007+) and upload again."
        )

    try:
        if fmt in BINARY_FORMATS:
            parser = _BINARY_PARSERS.get(fmt)
            if parser is None:
                return content
            if isinstance(content, str):
                # Caller gave us text for a binary format — can't parse.
                return content
            return parser(content)

        parser = _TEXT_PARSERS.get(fmt)
        if parser is None:
            return content
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        return parser(content)

    except RecursionError as exc:
        if strict:
            raise ValueError(f"{fmt} content is nested too deeply to parse") from exc
        # Default mode falls through to the raw-text fallback below.
    except Exception as exc:
        # PyArrow's memory error is also an ArrowException.
        if not is_parse_exception(exc) or strict or isinstance(exc, MemoryError):
            raise

    logger.debug("Structured parsing failed for format=%s, falling back", fmt)
    return content


# ---------------------------------------------------------------------------
# Exception matching helpers
# ---------------------------------------------------------------------------

# Exception types that can be raised during file content parsing.
# Shared between ``parse_file_content`` (which catches them in non-strict mode)
# and ``file_ref._expand_bare_ref`` (which re-raises them as FileRefExpansionError).
#
# Optional-dependency exception types (``pyarrow.ArrowException`` and
# ``openpyxl.utils.exceptions.InvalidFileException``) are matched via
# ``is_parse_exception`` only when those modules are already loaded in
# ``sys.modules``, avoiding eager startup imports per process.
PARSE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    json.JSONDecodeError,
    csv.Error,
    yaml.YAMLError,
    tomllib.TOMLDecodeError,
    ValueError,
    UnicodeDecodeError,
    ImportError,
    OSError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
)


class _PyArrowModule(Protocol):
    ArrowException: type[BaseException]


class _OpenPyxlExceptionsModule(Protocol):
    InvalidFileException: type[BaseException]


def is_parse_exception(exc: BaseException) -> bool:
    """Return True if *exc* is a structured-file parsing error."""
    if isinstance(exc, PARSE_EXCEPTIONS):
        return True
    pyarrow_mod = sys.modules.get("pyarrow")
    if pyarrow_mod is not None and "ArrowException" in pyarrow_mod.__dict__:
        typed_pyarrow = cast(_PyArrowModule, pyarrow_mod)
        if isinstance(exc, typed_pyarrow.ArrowException):
            return True
    openpyxl_exc_mod = sys.modules.get("openpyxl.utils.exceptions")
    if (
        openpyxl_exc_mod is not None
        and "InvalidFileException" in openpyxl_exc_mod.__dict__
    ):
        typed_openpyxl = cast(_OpenPyxlExceptionsModule, openpyxl_exc_mod)
        if isinstance(exc, typed_openpyxl.InvalidFileException):
            return True
    return False


# ---------------------------------------------------------------------------
# Text-based parsers  (content: str → Any)
# ---------------------------------------------------------------------------


def _parse_container(parser: Callable[[str], Any], content: str) -> list | dict | str:
    """Parse *content* and return the result only if it is a container (list/dict).

    Scalar values (strings, numbers, booleans, None) are discarded and the
    original *content* string is returned instead.  This prevents e.g. a JSON
    file containing just ``"42"`` from silently becoming an int.
    """
    parsed = parser(content)
    if isinstance(parsed, (list, dict)):
        return parsed
    return content


def _parse_json(content: str) -> list | dict | str:
    return _parse_container(json.loads, content)


def _parse_jsonl(content: str) -> Any:
    lines = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not lines:
        return content

    # When every line is a dict with the same keys, convert to table format
    # (header row + data rows) — consistent with CSV/TSV/Parquet/Excel output.
    # Require ≥2 dicts so a single-line JSONL stays as [dict] (not a table).
    if len(lines) >= 2 and all(isinstance(obj, dict) for obj in lines):
        keys = list(lines[0].keys())
        # Cache as tuple to avoid O(n×k) list allocations in the all() call.
        keys_tuple = tuple(keys)
        if keys and all(tuple(obj.keys()) == keys_tuple for obj in lines[1:]):
            return [keys] + [[obj[k] for k in keys] for obj in lines]

    return lines


def _parse_csv(content: str) -> Any:
    return _parse_delimited(content, delimiter=",")


def _parse_tsv(content: str) -> Any:
    return _parse_delimited(content, delimiter="\t")


def _parse_delimited(content: str, *, delimiter: str) -> Any:
    reader = csv.reader(io.StringIO(content), delimiter=delimiter)
    # csv.reader never yields [] — blank lines yield [""]. Filter out
    # rows where every cell is empty (i.e. truly blank lines).
    rows = [row for row in reader if _row_has_content(row)]
    if not rows:
        return content
    # If the declared delimiter produces only single-column rows, try the
    # other common delimiters — catches misidentified files (e.g. a
    # tab-delimited file with a .csv extension).
    if len(rows[0]) == 1:
        guessed = guess_delimiter(content, delimiter)
        if guessed is not None:
            try:
                reader = csv.reader(io.StringIO(content), delimiter=guessed)
                rows = [row for row in reader if _row_has_content(row)]
            except csv.Error:
                pass
    if rows and len(rows[0]) >= 2:
        return rows
    return content


def _row_has_content(row: list[str]) -> bool:
    """Return True when *row* contains at least one non-empty cell.

    ``csv.reader`` never yields ``[]`` — truly blank lines yield ``[""]``.
    This predicate filters those out consistently across the initial read
    and the fallback-delimiter re-read.
    """
    return any(cell for cell in row)


def _parse_yaml(content: str) -> list | dict | str:
    if "\n---" in content or content.startswith("---\n"):
        # Multi-document YAML: only the first document is parsed; the rest
        # are silently ignored by yaml.safe_load.  Warn so callers are aware.
        logger.warning(
            "Multi-document YAML detected (--- separator); "
            "only the first document will be parsed."
        )
    return _parse_container(_load_yaml, content)


def _load_yaml(content: str) -> Any:
    return load_bounded_yaml(
        content,
        subject="YAML file",
        max_bytes=MAX_YAML_BYTES,
        max_expanded_bytes=_yaml_expanded_budget(content),
        allow_anchors=True,
    )


def _yaml_expanded_budget(content: str) -> int:
    scaled = YAML_EXPANSION_FACTOR * len(content.encode("utf-8"))
    return min(MAX_YAML_EXPANDED_BYTES, max(MIN_YAML_EXPANDED_BYTES, scaled))


def _parse_toml(content: str) -> Any:
    parsed = tomllib.loads(content)
    # tomllib.loads always returns a dict — return it even if empty.
    return parsed


_TEXT_PARSERS: dict[str, Callable[[str], Any]] = {
    "json": _parse_json,
    "jsonl": _parse_jsonl,
    "csv": _parse_csv,
    "tsv": _parse_tsv,
    "yaml": _parse_yaml,
    "toml": _parse_toml,
}

# ---------------------------------------------------------------------------
# Binary-based parsers  (content: bytes → Any)
# ---------------------------------------------------------------------------


def _parse_xlsx(content: bytes) -> list[list[Any]]:
    import pandas as pd

    check_xlsx_unpacked_size(io.BytesIO(content), source="file_content_parser")
    check_xlsx_sheet_size(io.BytesIO(content), source="file_content_parser")
    # Explicitly specify openpyxl engine; the default engine varies by pandas
    # version and does not support legacy .xls (which is excluded by our format map).
    df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
    return _df_to_rows(df)


def check_xlsx_unpacked_size(
    file: str | IO[bytes],
    *,
    source: Literal["spreadsheet_block", "file_content_parser"],
) -> None:
    """Refuse a workbook past the .xlsx caps, reporting each refusal to Sentry.

    Only a zip is read; anything else is left for the Excel reader to reject.
    """
    if not zipfile.is_zipfile(file):
        return
    try:
        check_unpacked_size(
            file,
            max_member_bytes=MAX_XLSX_MEMBER_BYTES,
            max_total_bytes=MAX_XLSX_TOTAL_BYTES,
        )
    except ZipMemberTooLarge as e:
        limit_name = (
            "MAX_XLSX_MEMBER_BYTES" if e.cap == "member" else "MAX_XLSX_TOTAL_BYTES"
        )
        _report_xlsx_refusal(
            "xlsx workbook over unpack limit",
            limit_name,
            source,
            unpacked_bytes=e.counted,
            limit_bytes=e.limit,
        )
        raise


def check_xlsx_sheet_size(
    file: IO[bytes],
    sheet_name: str | None = None,
    *,
    source: Literal["spreadsheet_block", "file_content_parser"],
) -> None:
    """Refuse a sheet past the .xlsx sheet caps, reporting each refusal to Sentry.

    The workbook is opened, and the sheet picked, the way pandas does it; a
    sheet name it does not have, or no sheet at all, is left for pandas to report.
    """
    from openpyxl import load_workbook

    if not zipfile.is_zipfile(file):
        return
    check_xlsx_sheet_xml(file, source=source)
    workbook = load_workbook(file, read_only=True, data_only=True, keep_links=False)
    try:
        if not workbook.worksheets:
            return
        if sheet_name and sheet_name not in [ws.title for ws in workbook.worksheets]:
            return
        sheet = workbook[sheet_name] if sheet_name else workbook.worksheets[0]
        _walk_sheet_reporting(sheet, source, bound_memory=True)
    finally:
        workbook.close()


def xlsx_sheet_shape(
    sheet: Any, *, source: Literal["spreadsheet_block", "file_content_parser"]
) -> tuple[int, int]:
    """The number of a read-only sheet's last row with a value, and how many
    values its widest row has, as pandas trims and pads a sheet.

    Refuses a sheet past the caps on rows and walked cells, which bound how long
    reading it takes, reporting each refusal to Sentry. Memory is the caller's to
    bound: this keeps nothing of the sheet.
    """
    return _walk_sheet_reporting(sheet, source, bound_memory=False)


def _walk_sheet_reporting(
    sheet: Any, source: str, *, bound_memory: bool
) -> tuple[int, int]:
    try:
        return _walk_sheet(sheet, bound_memory=bound_memory)
    except XlsxSheetTooLarge as e:
        _report_xlsx_refusal(
            "xlsx sheet over size limit",
            e.limit_name,
            source,
            counted=e.counted,
            limit=e.limit,
        )
        raise


class XlsxXmlEntityDeclared(ValueError):
    """A member declares an XML entity; the scan reads no further into it."""


class XlsxSheetTooLarge(ValueError):
    """A sheet reads to more than one of the .xlsx sheet caps."""

    def __init__(
        self,
        limit_name: str,
        counted: int,
        limit: int,
        what: str,
        subject: str = "sheet",
        hint: str = "",
    ):
        refusal = f"The {subject} {what}, more than can be read."
        super().__init__(f"{refusal} {hint}" if hint else refusal)
        self.limit_name, self.counted, self.limit = limit_name, counted, limit


# What to do about a sheet whose shape is too large: reading it in pages cannot
# help, because every page walks the whole sheet to find its own rows.
SHEET_SHAPE_HINT = (
    "Clear unused cells to the right of or below your data, or save the sheet as CSV."
)


def _walk_sheet(sheet: Any, *, bound_memory: bool) -> tuple[int, int]:
    """The sheet's last row with a value and its widest row, raising
    ``XlsxSheetTooLarge`` at the first sheet cap passed. Without ``bound_memory``
    only the rows and walked-cells caps apply. The cells a sheet LISTS are the
    pre-load scan's to count; this counts the values openpyxl hands it.

    The caps on the sheet's XML are check_xlsx_sheet_xml's, which runs before the
    workbook is loaded; this reads the sheet openpyxl has already parsed."""
    # Read every cell, as pandas does.
    sheet.reset_dimensions()
    walked = last_row = width = characters = 0
    for number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
        if number > MAX_XLSX_SHEET_ROWS:
            raise XlsxSheetTooLarge(
                "MAX_XLSX_SHEET_ROWS",
                number,
                MAX_XLSX_SHEET_ROWS,
                f"has more than {MAX_XLSX_SHEET_ROWS:,} rows",
                hint=SHEET_SHAPE_HINT,
            )
        walked += len(row)
        used = len(row)
        while used and row[used - 1] in (None, ""):
            used -= 1
        if used:
            last_row, width = number, max(width, used)
            characters += sum(_csv_length(v) for v in row[:used] if v is not None)
        if walked > MAX_XLSX_SHEET_CELLS_WALKED:
            raise XlsxSheetTooLarge(
                "MAX_XLSX_SHEET_CELLS_WALKED",
                walked,
                MAX_XLSX_SHEET_CELLS_WALKED,
                f"reads to more than {MAX_XLSX_SHEET_CELLS_WALKED:,} cells",
                hint=SHEET_SHAPE_HINT,
            )
        if not bound_memory:
            continue
        if last_row * width > MAX_XLSX_SHEET_CELLS:
            raise XlsxSheetTooLarge(
                "MAX_XLSX_SHEET_CELLS",
                last_row * width,
                MAX_XLSX_SHEET_CELLS,
                f"spans more than {MAX_XLSX_SHEET_CELLS:,} cells",
            )
        if characters > MAX_XLSX_SHEET_CHARACTERS:
            raise XlsxSheetTooLarge(
                "MAX_XLSX_SHEET_CHARACTERS",
                characters,
                MAX_XLSX_SHEET_CHARACTERS,
                f"holds more than {MAX_XLSX_SHEET_CHARACTERS // (1024 * 1024)} MB "
                "of text",
            )
    return last_row, width


def check_xlsx_sheet_xml(
    file: str | IO[bytes],
    *,
    source: Literal["spreadsheet_block", "file_content_parser"],
) -> None:
    """Refuse a workbook whose XML holds more than the caps allow, reporting each
    refusal to Sentry.

    Runs before the workbook is opened, because ``load_workbook`` parses a sheet
    that carries no ``<dimension>`` element through to its end, and builds a tree
    for every part it reads. Every member is counted, whatever it is named or
    rooted in, since openpyxl takes a sheet's path from the workbook's
    relationships and does not look at its extension, and what they hold together
    is counted too, which is the only bound on a workbook of many parts.
    """
    if not zipfile.is_zipfile(file):
        return
    with zipfile.ZipFile(file) as archive:
        sheets = _sheet_members(archive)
        spent = 0
        for member in archive.infolist():
            spent += _scan_member_xml(archive, member, source, spent, sheets)


def _scan_member_xml(
    archive: zipfile.ZipFile, member: Any, source: str, spent: int, sheets: set[str]
) -> int:
    try:
        return _scan_xml(archive, member, spent, member.filename in sheets)
    except XlsxSheetTooLarge as e:
        _report_xlsx_refusal(
            "xlsx sheet over size limit",
            e.limit_name,
            source,
            counted=e.counted,
            limit=e.limit,
        )
        raise


def _scan_xml(archive: zipfile.ZipFile, member: Any, spent: int, is_sheet: bool) -> int:
    """Check the element, row-cells, listed-cells and depth caps on one member's
    XML and the workbook budget ``spent`` leaves, counting cells as openpyxl
    reads them, and report the elements this member holds.

    The element and depth caps apply whatever the member's root element is, since
    openpyxl takes a sheet's path from the workbook's relationships and builds a
    tree for every part it reads. Cells are a sheet's: the counters key on the
    spreadsheet namespace's own row tag.
    """
    from openpyxl.xml.constants import SHEET_MAIN_NS

    cells = _SheetCells(namespace=SHEET_MAIN_NS, spent=spent)
    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartElementHandler = cells.start
    parser.EndElementHandler = cells.end
    parser.EntityDeclHandler = _stop_at_entity_declaration
    try:
        for chunk in iter_member(archive, member, max_bytes=MAX_XLSX_MEMBER_BYTES):
            parser.Parse(chunk, False)
        parser.Parse(b"", True)
    except XlsxXmlEntityDeclared:
        # Only a sheet: openpyxl reads one with the standard library's iterparse,
        # which resolves entities, while a media file may carry them legitimately.
        if is_sheet:
            raise
    except (XlsxSheetTooLarge, ZipMemberError):
        raise  # the caps' own refusals, from a handler or from the member reader
    except (expat.ExpatError, ValueError, LookupError):
        # Not XML, malformed, or declaring an encoding expat refuses (ValueError
        # multi-byte, LookupError unknown): openpyxl's to refuse, by the part it needs.
        pass
    return cells.elements


def _sheet_members(archive: zipfile.ZipFile) -> set[str]:
    """The members openpyxl will read as sheets, by the workbook's own
    relationships rather than by their names, which the file's author chooses."""
    rels = "xl/_rels/workbook.xml.rels"
    if rels not in archive.namelist():
        return set()
    targets: set[str] = set()

    def relationship(tag: str, attributes: dict[str, str]) -> None:
        if not tag.endswith(" Relationship"):
            return
        if not attributes.get("Type", "").endswith(("/worksheet", "/chartsheet")):
            return
        target = attributes.get("Target", "")
        if target.startswith("/"):
            targets.add(target.lstrip("/"))
        else:
            targets.add(normpath(posixjoin("xl", target)))

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartElementHandler = relationship
    try:
        info = archive.getinfo(rels)
        for chunk in iter_member(archive, info, max_bytes=MAX_XLSX_MEMBER_BYTES):
            parser.Parse(chunk, False)
        parser.Parse(b"", True)
    except (expat.ExpatError, ValueError, LookupError, ZipMemberError):
        return targets  # openpyxl's to refuse, by the part it needs
    return targets


def _stop_at_entity_declaration(*_: Any) -> None:
    """End this member's scan: resolving an entity is work no cap here bounds, and
    openpyxl, which alone knows the parts it parses, refuses one with defusedxml."""
    raise XlsxXmlEntityDeclared(_ENTITY_DECLARED)


class _SheetCells:
    """Counts cells as openpyxl does: every child of a row is a cell, at the column
    its reference names or else the one after the cell before it."""

    def __init__(self, namespace: str, *, spent: int):
        from openpyxl.utils.cell import coordinate_to_tuple

        # Resolved once a member: the scan reads a reference per listed cell.
        self._coordinate_to_tuple = coordinate_to_tuple
        self.row_tag = f"{namespace} row"
        # Per open element: [cells, column] for a row, None for anything else.
        self.open: list[list[int] | None] = []
        self.listed = self.elements = 0
        self.spent = spent

    def start(self, tag: str, attributes: dict[str, str]) -> None:
        if len(self.open) >= MAX_XLSX_XML_DEPTH:
            raise XlsxSheetTooLarge(
                "MAX_XLSX_XML_DEPTH",
                len(self.open) + 1,
                MAX_XLSX_XML_DEPTH,
                f"nests its XML more than {MAX_XLSX_XML_DEPTH} deep",
                subject="workbook",
            )
        self.elements += 1
        if self.elements > MAX_XLSX_SHEET_XML_ELEMENTS:
            # An element a row does not carry is not a cell, so only this bounds
            # what loading the workbook builds for it.
            raise XlsxSheetTooLarge(
                "MAX_XLSX_SHEET_XML_ELEMENTS",
                self.elements,
                MAX_XLSX_SHEET_XML_ELEMENTS,
                f"holds more than {MAX_XLSX_SHEET_XML_ELEMENTS:,} XML elements",
                subject="workbook",
            )
        if self.spent + self.elements > MAX_XLSX_WORKBOOK_XML_ELEMENTS:
            raise XlsxSheetTooLarge(
                "MAX_XLSX_WORKBOOK_XML_ELEMENTS",
                self.spent + self.elements,
                MAX_XLSX_WORKBOOK_XML_ELEMENTS,
                f"holds more than {MAX_XLSX_WORKBOOK_XML_ELEMENTS:,} XML elements"
                " in all",
                subject="workbook",
            )
        row = self.open[-1] if self.open else None
        if row is not None:
            ref = attributes.get("r")
            row[0] += 1
            row[1] = self._ref_column(ref) if ref else row[1] + 1
            self.listed += 1
            if max(row) > MAX_XLSX_ROW_CELLS:
                raise XlsxSheetTooLarge(
                    "MAX_XLSX_ROW_CELLS",
                    max(row),
                    MAX_XLSX_ROW_CELLS,
                    f"has a row of more than {MAX_XLSX_ROW_CELLS:,} cells",
                )
            if self.listed > MAX_XLSX_SHEET_CELLS_LISTED:
                raise XlsxSheetTooLarge(
                    "MAX_XLSX_SHEET_CELLS_LISTED",
                    self.listed,
                    MAX_XLSX_SHEET_CELLS_LISTED,
                    f"lists more than {MAX_XLSX_SHEET_CELLS_LISTED:,} cells",
                )
        self.open.append([0, 0] if tag == self.row_tag else None)

    def end(self, tag: str) -> None:
        self.open.pop()

    def _ref_column(self, ref: str) -> int:
        """The column openpyxl reads from a cell reference; 0 when it can't read one."""
        try:
            return self._coordinate_to_tuple(ref)[1]
        except ValueError:
            return 0


def _csv_length(value: Any) -> int:
    # The length pandas writes it out at.
    if isinstance(value, float) and value.is_integer():
        return len(str(int(value)))
    return len(str(value))


def _report_xlsx_refusal(
    message: str, limit_name: str, source: str, **extras: int
) -> None:
    # Sizes and the call site only: never the file name or its content.
    sentry_sdk.capture_message(
        message,
        level="warning",
        tags={"xlsx_limit": limit_name, "xlsx_source": source},
        extras=extras,
    )


def _df_to_rows(df: Any) -> list[list[Any]]:
    """Convert a DataFrame to ``list[list[Any]]`` with a header row.

    NaN values are replaced with ``None`` so the result is JSON-serializable.
    Uses explicit cell-level checking because ``df.where(df.notna(), None)``
    silently converts ``None`` back to ``NaN`` in float64 columns.
    """
    header = df.columns.tolist()
    rows = [
        [None if _is_nan(cell) else cell for cell in row] for row in df.values.tolist()
    ]
    return [header] + rows


def _is_nan(cell: Any) -> bool:
    """Check if a cell value is NaN, handling non-scalar types (lists, dicts).

    ``pd.isna()`` on a list/dict returns a boolean array which raises
    ``ValueError`` in a boolean context.  Guard with a scalar check first.
    """
    import pandas as pd

    return bool(pd.api.types.is_scalar(cell) and pd.isna(cell))


_BINARY_PARSERS: dict[str, Callable[[bytes], Any]] = {
    "parquet": read_parquet_rows,
    "xlsx": _parse_xlsx,
}
