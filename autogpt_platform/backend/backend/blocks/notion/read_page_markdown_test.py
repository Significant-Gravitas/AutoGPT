from backend.blocks.notion._api import block_to_markdown, blocks_to_markdown
from backend.blocks.notion._auth import TEST_CREDENTIALS
from backend.blocks.notion.read_page_markdown import NotionReadPageMarkdownBlock

PAGE_ID = "12345678-1234-1234-1234-123456789012"


def _rich_text(text: str) -> list[dict]:
    return [{"plain_text": text, "annotations": {}}]


def _block(
    block_type: str,
    text: str | None = None,
    *,
    children: list[dict] | None = None,
    extra: dict | None = None,
) -> dict:
    payload: dict = {}
    if text is not None:
        payload["rich_text"] = _rich_text(text)
    if extra:
        payload.update(extra)
    block: dict = {"type": block_type, block_type: payload}
    if children is not None:
        block["children"] = children
    return block


def test_nested_bulleted_list_items_are_rendered_with_indentation():
    blocks = [
        _block(
            "bulleted_list_item",
            "Parent 1",
            children=[
                _block(
                    "bulleted_list_item",
                    "Child 1a",
                    children=[_block("bulleted_list_item", "Grandchild 1a1")],
                ),
                _block("bulleted_list_item", "Child 1b"),
            ],
        ),
        _block("bulleted_list_item", "Parent 2"),
    ]

    assert blocks_to_markdown(blocks) == (
        "- Parent 1\n  - Child 1a\n    - Grandchild 1a1\n  - Child 1b\n- Parent 2"
    )


def test_nested_numbered_and_todo_children_are_rendered():
    blocks = [
        _block(
            "numbered_list_item",
            "Step 1",
            children=[
                _block("to_do", "Subtask A", extra={"checked": False}),
                _block("to_do", "Subtask B", extra={"checked": True}),
            ],
        )
    ]

    assert blocks_to_markdown(blocks) == (
        "1. Step 1\n  - [ ] Subtask A\n  - [x] Subtask B"
    )


def test_children_of_toggle_heading_quote_callout_and_paragraph_are_rendered():
    blocks = [
        _block(
            "heading_2",
            "Section",
            children=[_block("paragraph", "Section body")],
        ),
        _block(
            "quote",
            "Outer quote",
            children=[_block("paragraph", "Nested note")],
        ),
        _block(
            "callout",
            "Heads up",
            extra={"icon": {"emoji": "💡"}},
            children=[_block("bulleted_list_item", "Detail")],
        ),
        _block(
            "paragraph",
            "Lead",
            children=[_block("paragraph", "Follow-up")],
        ),
    ]

    assert blocks_to_markdown(blocks) == (
        "## Section\n"
        "  Section body\n"
        "\n"
        "> Outer quote\n"
        "  Nested note\n"
        "\n"
        "> 💡 Heads up\n"
        "  - Detail\n"
        "\n"
        "Lead\n"
        "  Follow-up"
    )


def test_unrecognized_wrapper_block_keeps_children_at_same_indent():
    synced = {
        "type": "synced_block",
        "synced_block": {},
        "children": [_block("paragraph", "Synced text")],
    }

    assert block_to_markdown(synced) == "Synced text"


def test_toggle_and_column_list_children_are_not_duplicated():
    toggle = _block(
        "toggle",
        "Details",
        children=[_block("paragraph", "Inside toggle")],
    )
    assert block_to_markdown(toggle) == (
        "<details>\n<summary>Details</summary>\n\n  Inside toggle\n</details>"
    )

    columns = {
        "type": "column_list",
        "column_list": {},
        "children": [
            {
                "type": "column",
                "column": {},
                "children": [_block("paragraph", "Col 1")],
            }
        ],
    }
    assert block_to_markdown(columns) == (
        "<div style='display: flex'>\n<div style='flex: 1'>\n  Col 1\n</div>\n</div>"
    )


def test_child_page_child_database_and_table_children_are_not_inlined():
    child_page = {
        "id": "subpage-1",
        "type": "child_page",
        "child_page": {"title": "Subpage"},
        "children": [_block("paragraph", "Subpage body")],
    }
    assert block_to_markdown(child_page) == "📄 [Subpage](notion://page/subpage-1)"

    child_database = {
        "id": "db-1",
        "type": "child_database",
        "child_database": {"title": "Tasks"},
        "children": [_block("paragraph", "Database entry")],
    }
    assert block_to_markdown(child_database) == "🗂️ [Tasks](notion://database/db-1)"

    table = {
        "type": "table",
        "table": {"table_width": 2},
        "children": [
            {
                "type": "table_row",
                "table_row": {"cells": []},
                "children": [_block("paragraph", "Cell note")],
            }
        ],
    }
    assert block_to_markdown(table) == "[Table with 2 columns]"


def test_nested_multiline_code_block_indents_every_line():
    block = _block(
        "bulleted_list_item",
        "Example",
        children=[
            _block("code", "first = 1\nsecond = 2", extra={"language": "python"})
        ],
    )

    assert block_to_markdown(block) == (
        "- Example\n  ```python\n  first = 1\n  second = 2\n  ```"
    )


async def test_read_page_markdown_includes_recursively_fetched_nested_children(
    notion_api,
):
    page = {
        "id": PAGE_ID,
        "properties": {"Name": {"type": "title", "title": _rich_text("Roadmap")}},
    }
    top_blocks = {
        "results": [
            {
                "id": "parent-1",
                "type": "bulleted_list_item",
                "has_children": True,
                "bulleted_list_item": {"rich_text": _rich_text("Milestone 1")},
            }
        ],
        "has_more": False,
    }
    child_blocks = {
        "results": [
            {
                "id": "child-1",
                "type": "to_do",
                "has_children": False,
                "to_do": {
                    "rich_text": _rich_text("Ship fix"),
                    "checked": True,
                },
            }
        ],
        "has_more": False,
    }
    notion_api(page, top_blocks, child_blocks)

    markdown, title = await NotionReadPageMarkdownBlock.get_page_markdown(
        TEST_CREDENTIALS, PAGE_ID, include_title=True
    )

    assert title == "Roadmap"
    assert markdown == "# Roadmap\n\n- Milestone 1\n  - [x] Ship fix"
