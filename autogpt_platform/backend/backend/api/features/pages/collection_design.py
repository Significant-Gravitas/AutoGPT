"""Page sections that show a collection, and their check against its fields.

A section names its source as a typed object, so a connected source (a Notion
database, a sheet) can be another ``type`` later without a new section kind.
"""

from typing import Annotated, Any, Literal

from pydantic import Field

from backend.copilot.tools.render_ui_models import Medium, Short
from backend.data.collections.fields import FieldSet
from backend.data.collections.model import (
    MAX_CONDITIONS,
    MAX_FIELD_NAME_CHARS,
    WRITTEN_BY,
    AggregateOp,
    Bucket,
    CollectionError,
    CollectionInfo,
    Condition,
    FieldType,
    Sort,
)
from backend.data.collections.query import Params, where_conditions

from .design_base import Ref, Strict

FieldName = Annotated[str, Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)]
InputName = Annotated[str, Field(min_length=1, max_length=100)]
MAX_COLLECTIONS_PER_PAGE = 6


class CollectionSource(Strict):
    type: Literal["collection"]
    id: Ref = Field(description="A collection id.")


class _OnCollection(Strict):
    source: CollectionSource


class RowButton(Strict):
    """Runs a workflow on this page with values from the row it sits on."""

    label: Short
    workflow: Ref = Field(description="A workflow with its own section on this page.")
    inputs: dict[InputName, Annotated[str, Field(min_length=1, max_length=121)]] = (
        Field(
            min_length=1,
            max_length=6,
            description="Workflow input -> the row's field, or link_field.field "
            "for a field of the row it links to.",
        )
    )


class CollectionTableSection(_OnCollection):
    kind: Literal["collection_table"]
    title: Medium | None = None
    columns: list[FieldName] = Field(min_length=1, max_length=8)
    filter: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    sort: Sort | None = None
    editable: bool = Field(
        default=True, description="Cells, add and delete for the owner."
    )
    buttons: list[RowButton] = Field(default_factory=list, max_length=2)


class NumberSpec(Strict):
    label: Short
    op: AggregateOp
    field: FieldName | None = Field(
        default=None, description="A number field; not for count."
    )
    filter: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)


class CollectionNumbersSection(_OnCollection):
    kind: Literal["collection_numbers"]
    numbers: list[NumberSpec] = Field(min_length=1, max_length=4)


class CollectionBoardSection(_OnCollection):
    kind: Literal["collection_board"]
    title: Medium | None = None
    group_by: FieldName = Field(
        description="A select field: its options are the columns, and dragging "
        "a card between them sets it."
    )
    card_title: FieldName
    card_fields: list[FieldName] = Field(default_factory=list, max_length=2)
    image_field: FieldName | None = Field(
        default=None,
        description="A file field: its first image is the card's picture.",
    )
    filter: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    editable: bool = True
    buttons: list[RowButton] = Field(default_factory=list, max_length=2)


class CollectionCardsSection(_OnCollection):
    kind: Literal["collection_cards"]
    title: Medium | None = None
    card_title: FieldName
    card_fields: list[FieldName] = Field(default_factory=list, max_length=4)
    image_field: FieldName | None = Field(
        default=None,
        description="A file field: its first image is the card's picture.",
    )
    filter: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    sort: Sort | None = None
    limit: int = Field(default=12, ge=3, le=24)
    buttons: list[RowButton] = Field(default_factory=list, max_length=2)


class CollectionChartSection(_OnCollection):
    kind: Literal["collection_chart"]
    title: Medium | None = None
    chart: Literal["bar", "line"] = "bar"
    value: AggregateOp = "count"
    value_field: FieldName | None = Field(
        default=None, description="A number field, for any value but count."
    )
    group_by: FieldName = Field(description="A select or a date field.")
    bucket: Bucket = Field(default="week", description="For a date: day, week, month.")
    filter: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)


class CollectionActivitySection(_OnCollection):
    """The collection's newest changes, each opening its row."""

    kind: Literal["collection_activity"]
    limit: int = Field(default=10, ge=5, le=30)


CollectionSection = (
    CollectionTableSection
    | CollectionNumbersSection
    | CollectionBoardSection
    | CollectionCardsSection
    | CollectionChartSection
    | CollectionActivitySection
)
_WITH_BUTTONS = (CollectionTableSection, CollectionBoardSection, CollectionCardsSection)


def section_buttons(section: Any) -> list[RowButton]:
    return section.buttons if isinstance(section, _WITH_BUTTONS) else []


def section_collection(section: Any) -> str | None:
    if isinstance(section, _OnCollection):
        return section.source.id
    return None


def collection_problems(section: Any, collection: CollectionInfo) -> list[str]:
    """Where *section* names something *collection* lacks. A table's missing
    column is not one: the table drops it and still draws."""
    names = _names(collection)
    if isinstance(section, CollectionTableSection):
        if not any(c.casefold() in names for c in section.columns):
            return ["none of the table's columns is a field of the collection"]
        named = _filtered(section.filter)
        if section.sort:
            named.append(section.sort.field)
        return (
            _missing(named, names)
            + _sort_problems(section.sort, names)
            + _runnable(section.filter, names, collection)
            + _button_fields(section.buttons, names)
        )
    if isinstance(section, CollectionNumbersSection):
        problems = []
        for number in section.numbers:
            problems += _missing(_filtered(number.filter), names)
            problems += _runnable(number.filter, names, collection)
            if number.op != "count":
                problems += _number_field(number.label, number.field, names)
        return problems
    if isinstance(section, CollectionBoardSection):
        problems = _missing(
            [
                section.card_title,
                *section.card_fields,
                *_filtered(section.filter),
            ],
            names,
        )
        if names.get(section.group_by.casefold()) is not FieldType.SELECT:
            problems.append(
                f"a board groups by a select field; '{section.group_by}' is not one"
            )
        problems += _image_field(section.image_field, names)
        problems += _runnable(section.filter, names, collection)
        return problems + _button_fields(section.buttons, names)
    if isinstance(section, CollectionCardsSection):
        named = [
            section.card_title,
            *section.card_fields,
            *_filtered(section.filter),
        ]
        if section.sort:
            named.append(section.sort.field)
        return (
            _missing(named, names)
            + _sort_problems(section.sort, names)
            + _image_field(section.image_field, names)
            + _runnable(section.filter, names, collection)
            + _button_fields(section.buttons, names)
        )
    if isinstance(section, CollectionChartSection):
        problems = _missing(_filtered(section.filter), names)
        problems += _runnable(section.filter, names, collection)
        if names.get(section.group_by.casefold()) not in (
            FieldType.SELECT,
            FieldType.DATE,
        ):
            problems.append(
                f"a chart groups by a select or a date field; '{section.group_by}' is neither"
            )
        if section.value != "count":
            problems += _number_field("the chart", section.value_field, names)
        return problems
    return []


def _sort_problems(sort: Sort | None, names: dict[str, FieldType]) -> list[str]:
    # Every read refuses a link or file sort, so a design holding one could never draw.
    kind = names.get(sort.field.casefold()) if sort else None
    if sort and kind is not None and kind in (FieldType.LINK, FieldType.FILE):
        return [f"a section can't be sorted by the {kind.value} field '{sort.field}'"]
    return []


def _number_field(
    label: str, field: str | None, names: dict[str, FieldType]
) -> list[str]:
    kind = names.get((field or "").casefold())
    if kind is None:
        return [f"{label} names no field the collection has"]
    if kind is not FieldType.NUMBER:
        return [f"{label} needs a number field"]
    return []


def _button_fields(buttons: list[RowButton], names: dict[str, FieldType]) -> list[str]:
    named = [f for b in buttons for f in b.inputs.values()]
    # A field whose own name has a dot is that field, not a path through a link.
    paths = [f for f in named if "." in f and f.casefold() not in names]
    problems = _missing([f for f in named if f not in paths], names)
    for path in paths:
        link = path.split(".", 1)[0]
        if names.get(link.casefold()) is not FieldType.LINK:
            problems.append(
                f"'{path}' reads through '{link}', which is not a link field"
            )
    return problems


def _runnable(
    conditions: list[Condition], names: dict[str, FieldType], collection: CollectionInfo
) -> list[str]:
    # A filter naming a missing field is already reported, and can't be built.
    if _missing([c.field for c in conditions], names):
        return []
    return _filter_problems(conditions, collection)


def _filter_problems(
    conditions: list[Condition], collection: CollectionInfo
) -> list[str]:
    # Built as a read would, so an operator or value the query refuses fails the
    # design now, not every page read after it is saved.
    try:
        where_conditions(FieldSet(collection.fields), conditions, Params())
    except CollectionError as e:
        return [f"a filter can't run: {e}"]
    return []


def _names(collection: CollectionInfo) -> dict[str, FieldType]:
    names: dict[str, FieldType] = {}
    for field in collection.fields:
        for name in (field.name, *field.aliases):
            names[name.casefold()] = field.type
    return names


def _filtered(conditions: list[Condition]) -> list[str]:
    return [c.field for c in conditions if c.field != WRITTEN_BY]


def _missing(named: list[str], names: dict[str, FieldType]) -> list[str]:
    return [
        f"the collection has no field named '{n}'"
        for n in named
        if n.casefold() not in names
    ]


def _image_field(name: str | None, names: dict[str, FieldType]) -> list[str]:
    if name is None or names.get(name.casefold()) is FieldType.FILE:
        return []
    return [f"a card's picture comes from a file field; '{name}' is not one"]
