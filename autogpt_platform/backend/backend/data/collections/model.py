"""What a collection holds, the limits on it, and the errors a write can meet."""

from datetime import date, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from backend.util.exceptions import NotFoundError

MAX_COLLECTIONS_PER_USER = 50
# An unfiltered sorted page of 50 over 50,000 rows missed 150 ms at p95; 20,000 met it.
MAX_ROWS = 20_000
MAX_ROWS_PER_USER = 200_000
MAX_FIELDS = 30
MAX_ROW_BYTES = 8_192
MAX_TEXT_CHARS = 2_000
# Text sorts by its first this many characters, so a page's cursor stays small.
SORT_PREFIX_CHARS = 200
# A cursor holding the longest sort value, every character escaped, fits well inside.
MAX_CURSOR_CHARS = 4_096
MAX_OPTIONS = 20
MAX_NAME_CHARS = 80
MAX_FIELD_NAME_CHARS = 60
MAX_CONDITIONS = 3
MAX_QUERY_LIMIT = 200
# Groups a chart or a summary reads: the first in label order, or a date's newest.
MAX_GROUPS = 100
# Fields one link away a query fills in: two row buttons of six inputs each.
MAX_HOPS = 12
MAX_LINK_FIELDS = 5
MAX_FORMULA_CHARS = 300
MAX_FILES_PER_CELL = 5
MAX_FORMULAS = 10
# Targets in one cell of a link field that takes many.
MAX_LINK_TARGETS = 20
MAX_NOTE_CHARS = 4_000
# Past this a row's oldest note is dropped, and its oldest change likewise.
MAX_NOTES_PER_ROW = 200
# Four days of a workflow writing a row hourly; a record keeps whole values, so it
# is at most the old and new of one row.
MAX_CHANGES_PER_ROW = 100
# The record a deleted row leaves on its collection lasts this long.
# A deleted row is kept this long, with the rows that went with it, and so is the
# record of its deletion.
DELETED_RECORD_DAYS = 30

Option = Annotated[str, Field(min_length=1, max_length=100)]


class FieldType(str, Enum):
    TEXT = "text"
    NUMBER = "number"
    DATE = "date"
    SELECT = "select"
    MULTI_SELECT = "multi_select"
    CHECKBOX = "checkbox"
    URL = "text.url"
    EMAIL = "text.email"
    PHONE = "text.phone"
    LINK = "link"
    # Files in the owner's workspace, held by reference.
    FILE = "file"

    @property
    def is_text(self) -> bool:
        """Text, plain or with a format: searched, matched and sorted as text."""
        return self is FieldType.TEXT or self.value.startswith("text.")


# The types a key can have; a type added later is refused until it is listed here.
KEY_TYPES = frozenset(
    {
        FieldType.TEXT,
        FieldType.NUMBER,
        FieldType.URL,
        FieldType.EMAIL,
        FieldType.PHONE,
    }
)


class CollectionField(BaseModel):
    name: str
    type: FieldType
    options: list[str] = Field(default_factory=list)
    unit: str | None = None
    # Earlier names of a renamed field, so a writer using one still lands here.
    aliases: list[str] = Field(default_factory=list)
    # Named by a workflow, Otto, an expert or an import rather than the owner:
    # outside text, which Otto's read screen judges.
    named_from_outside: bool = False
    # A link field's target collection id; with owns, its rows are children of
    # the row each links to.
    target: str | None = None
    many: bool = False
    owns: bool = False
    # A formula field's expression; its type is the type the expression gives.
    formula: str | None = None
    # The collections a formula reads through a link or a roll-up.
    reads: list[str] = Field(default_factory=list)


class FileRef(BaseModel):
    """One file in a file cell: a reference to the owner's workspace file."""

    file_id: str
    name: str
    mime: str
    size: int
    # Set on read when the file has since been deleted from the owner's files.
    removed: bool = False


class FieldSpec(BaseModel):
    """A field a writer declares up front."""

    name: str = Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)
    type: FieldType
    options: list[Option] = Field(default_factory=list, max_length=MAX_OPTIONS)
    unit: str | None = Field(default=None, max_length=12)
    target: str | None = Field(
        default=None,
        max_length=MAX_NAME_CHARS,
        description="link: the collection it links to, by name or id.",
    )
    many: bool = Field(
        default=False, description=f"link: up to {MAX_LINK_TARGETS} rows."
    )
    owns: bool = Field(
        default=False,
        description="link: its rows belong to the row they link to and go with it.",
    )
    formula: str | None = Field(
        default=None,
        max_length=MAX_FORMULA_CHARS,
        description="Works the field out from others, like amount * probability; "
        "its type is the type the formula gives.",
    )


Writer = str
OWNER: Writer = "user"
OTTO: Writer = "otto"
# The owner's CSV import or kept table: automated, so it holds a value they edited.
IMPORTED: Writer = "import"


def workflow_writer(graph_id: str) -> Writer:
    return f"workflow:{graph_id}"


def expert_writer(expert_id: str) -> Writer:
    return f"expert:{expert_id}"


def expert_of(writer: Writer) -> str | None:
    """The expert an expert writer names."""
    return writer.removeprefix("expert:") if writer.startswith("expert:") else None


def rule_writer(rule_id: str) -> Writer:
    return f"rule:{rule_id}"


class CollectionInfo(BaseModel):
    id: str
    name: str
    fields: list[CollectionField]
    key_field: str | None = None
    # The field a row is shown by where it is linked: the title field, else the
    # key, else the first text field.
    title_field: str | None = None
    revision: int
    row_count: int = 0
    # Deleted rows still kept, which count toward the limit.
    deleted_rows: int = 0
    updated_at: datetime
    # A changed formula is being worked out again for every row.
    recomputing: bool = False
    # As on a field: the name came from someone other than the owner.
    named_from_outside: bool = False


class LinkRef(BaseModel):
    id: str
    title: str


class HeldFrom(BaseModel):
    """Who wrote a held value and when, with the name to show for them."""

    writer: Writer
    at: datetime
    # The run or chat that wrote it, and the library entry the run opens under.
    run_id: str | None = None
    session_id: str | None = None
    library_agent_id: str | None = None
    writer_name: str | None = None
    # A held link value by its rows' titles; the value itself holds their ids.
    titles: list[str] | None = None


class CollectionRowRecord(BaseModel):
    id: str
    key: str | None = None
    values: dict[str, Any]
    # Newer automated values held back over a person's edit, by field.
    pending: dict[str, Any] = Field(default_factory=dict)
    # Where each held value came from; absent for one held before it was recorded.
    pending_from: dict[str, HeldFrom] = Field(default_factory=dict)
    manual_fields: list[str] = Field(default_factory=list)
    # Of those, the fields no workflow, expert, Otto or import has ever written:
    # what the owner typed in the app, which the read screen leaves unjudged.
    typed_fields: list[str] = Field(default_factory=list)
    written_by: Writer
    revision: int
    created_at: datetime
    updated_at: datetime
    # Per link field, the rows it links to, with their titles.
    links: dict[str, list[LinkRef]] = Field(default_factory=dict)
    # Values one link away ("company.domain") that a page asked for.
    hops: dict[str, Any] = Field(default_factory=dict)

    def outside_values(self) -> dict[str, Any]:
        """Every value but those only the owner ever typed."""
        return {k: v for k, v in self.values.items() if k not in self.typed_fields}

    def linked_values(self) -> list[Any]:
        """What this row shows of other rows: the titles of the rows it links to
        and of those a held value would link, and its values one link away."""
        titles = [ref.title for refs in self.links.values() for ref in refs]
        held = [t for held in self.pending_from.values() for t in held.titles or []]
        return [part for part in (titles, held, list(self.hops.values())) if part]


ChangeKind = Literal[
    "created",
    "changed",
    "held",
    "accepted",
    "kept",
    "link_cleared",
    "deleted",
    "rule_ran",
    "restored",
    # A link a delete cleared, back on a restore.
    "relinked",
    "put_back",
]


class StoredChange(BaseModel):
    old: Any = None
    new: Any = None


class FieldChange(BaseModel):
    old: Any = None
    new: Any = None
    # The values as the row stores them, where old and new show them otherwise
    # (a link's titles for its row ids, a file's names for its references).
    stored: StoredChange | None = None

    def stored_or_shown(self) -> StoredChange:
        return self.stored or StoredChange(old=self.old, new=self.new)


class RuleRan(BaseModel):
    rule: str
    workflow: str
    library_agent_id: str
    run_id: str


class RowChange(BaseModel):
    id: str
    at: datetime
    row_id: str | None
    row_title: str
    writer: Writer
    kind: ChangeKind
    changes: dict[str, FieldChange] = Field(default_factory=dict)
    # On a rule_ran record: the rule, the workflow it ran and the run.
    ran: RuleRan | None = None
    # The run or chat that made the change, and the library entry the run opens under.
    run_id: str | None = None
    session_id: str | None = None
    library_agent_id: str | None = None
    # Fields whose cell still holds what this change wrote, so it can be put back.
    can_put_back: list[str] = Field(default_factory=list)
    # A deletion whose row is still kept, so it can be restored.
    restorable: bool = False
    # The row is no longer in the collection: deleted, kept or not.
    row_gone: bool = False
    # A formula's value looked up from another row changed, which runs no rule.
    looked_up: bool = False


class RowNote(BaseModel):
    id: str
    row_id: str
    author: Writer
    body: str
    created_at: datetime


class RelatedRows(BaseModel):
    """Rows of another collection whose link field points at this row."""

    collection_id: str
    collection_name: str
    field: str
    count: int
    # The field those rows are named by.
    title_field: str | None = None


class RowDetail(BaseModel):
    row: CollectionRowRecord
    related: list[RelatedRows] = Field(default_factory=list)
    notes: list[RowNote] = Field(default_factory=list)
    history: list[RowChange] = Field(default_factory=list)


ConditionOp = Literal[
    "is",
    "is_not",
    "contains",
    "gt",
    "lt",
    "gte",
    "lte",
    "empty",
    "not_empty",
    # Dates against the reader's own day; last_days and next_days take a count.
    "today",
    "before_today",
    "last_days",
    "next_days",
    "this_month",
]
# int before float: pydantic would read 1042 as 1042.0, and a long id would lose digits.
Scalar = Annotated[str, Field(max_length=500)] | int | float | bool | None


# A condition on who last wrote the row; field names can't start with "_".
WRITTEN_BY = "_written_by"
# Writers that carry an id after the kind: "expert:<id>", and so on.
WRITER_KINDS_WITH_IDS = ("expert", "workflow", "rule")


class Condition(BaseModel):
    field: str = Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)
    op: ConditionOp
    value: Scalar = None


class Sort(BaseModel):
    field: str = Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)
    direction: Literal["asc", "desc"] = "asc"


class RowQuery(BaseModel):
    # One past what a person sets: a board column adds its own condition.
    conditions: list[Condition] = Field(
        default_factory=list, max_length=MAX_CONDITIONS + 1
    )
    sort: Sort | None = None
    search: str | None = Field(default=None, max_length=200)
    # Field -> options, from the chips a person flips; ORed within a field.
    chips: dict[str, list[Option]] = Field(default_factory=dict)
    # Only rows holding a newer automated value over a person's edit.
    waiting_only: bool = False
    limit: int = Field(default=50, ge=1, le=MAX_QUERY_LIMIT)
    offset: int = Field(default=0, ge=0, le=MAX_ROWS)
    cursor: str | None = Field(
        default=None,
        max_length=MAX_CURSOR_CHARS,
        description="Where the previous page ended, from its next_cursor.",
    )
    today: date | None = Field(
        default=None, description="The reader's date; UTC's when not given."
    )
    links_to: str | None = Field(
        default=None, max_length=64, description="Only rows that link to this row id."
    )
    hops: list[str] = Field(
        default_factory=list,
        max_length=MAX_HOPS,
        description="Values one link away to fill in, as link_field.field.",
    )


class RowPage(BaseModel):
    rows: list[CollectionRowRecord]
    total: int
    next_cursor: str | None = Field(
        default=None, description="The next page's cursor; None on the last page."
    )
    # Held values across the rows the query matches, waiting_only aside.
    waiting: int = 0


AggregateOp = Literal["count", "sum", "average", "min", "max"]


class Aggregate(BaseModel):
    op: AggregateOp
    field: str | None = Field(default=None, max_length=MAX_FIELD_NAME_CHARS)


Bucket = Literal["day", "week", "month"]


class GroupValue(BaseModel):
    label: str | None
    value: float | None


class WriteResult(BaseModel):
    collection: CollectionInfo
    rows: list[CollectionRowRecord]
    added: int = 0
    updated: int = 0
    # Field -> how many cells kept a person's value over a newer automated one.
    held: dict[str, int] = Field(default_factory=dict)


class CollectionError(ValueError):
    """A write or a query the collection refuses; the message says why."""


class CollectionFullError(CollectionError):
    """A collection, or the account's collections together, has no room for a row."""


class CollectionNotFoundError(NotFoundError):
    pass


class RowNotFoundError(NotFoundError):
    pass


class OwnedRowsError(CollectionError):
    """A delete would take rows that belong to the deleted ones with it."""

    def __init__(self, message: str, children: int):
        # Both in args, so the error crosses the DatabaseManager RPC as itself.
        super().__init__(message, children)
        self.children = children

    def __str__(self) -> str:
        return str(self.args[0])


class StaleRowError(CollectionError):
    """A person's edit was based on an older version of the row."""

    def __init__(self, message: str, current: CollectionRowRecord | None = None):
        super().__init__(message)
        self.current = current
