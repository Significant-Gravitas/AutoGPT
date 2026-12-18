"""A saved view drawn as the page section that shows the same rows."""

from backend.api.features.pages.collection_design import (
    CollectionBoardSection,
    CollectionCardsSection,
    CollectionChartSection,
    CollectionSection,
    CollectionSource,
    CollectionTableSection,
)
from backend.data.collections.model import CollectionError, CollectionInfo, FieldType
from backend.data.collections.views import ViewSpec

TABLE_COLUMNS = 8


def view_section(view: ViewSpec, info: CollectionInfo) -> CollectionSection:
    if not info.fields:
        # Removing every field is allowed; the title and table fallbacks need one.
        raise CollectionError(f"{info.name} has no fields to show yet")
    source = CollectionSource(type="collection", id=info.id)
    hidden = {h.casefold() for h in view.hidden}
    shown = [f for f in info.fields if f.name.casefold() not in hidden]
    title_field = view.card_title or info.title_field or info.fields[0].name
    image = next((f.name for f in shown if f.type is FieldType.FILE), None)
    details = [
        f.name
        for f in shown
        if f.type is not FieldType.FILE and f.name not in (title_field, view.group_by)
    ]
    if view.kind == "board":
        assert view.group_by
        return CollectionBoardSection(
            kind="collection_board",
            source=source,
            title=view.name,
            group_by=view.group_by,
            card_title=title_field,
            card_fields=details[:2],
            image_field=image,
            filter=view.conditions,
        )
    if view.kind == "cards":
        return CollectionCardsSection(
            kind="collection_cards",
            source=source,
            title=view.name,
            card_title=title_field,
            card_fields=details[:4],
            image_field=image,
            filter=view.conditions,
            sort=view.sort,
        )
    if view.kind == "chart":
        assert view.group_by
        return CollectionChartSection(
            kind="collection_chart",
            source=source,
            title=view.name,
            value=view.value,
            value_field=view.value_field,
            group_by=view.group_by,
            bucket=view.bucket,
            filter=view.conditions,
        )
    columns = [f.name for f in shown][:TABLE_COLUMNS] or [info.fields[0].name]
    return CollectionTableSection(
        kind="collection_table",
        source=source,
        title=view.name,
        columns=columns,
        filter=view.conditions,
        sort=view.sort,
    )
