"""File Read's outputs: the whole text without a delimiter, one per row with one."""

from pathlib import Path
from typing import Any

import pytest

from backend.blocks import text
from backend.blocks.text import FileReadBlock
from backend.data.execution import ExecutionContext


@pytest.fixture
def read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Runs the block on a file holding *content*, collecting its outputs."""
    path = tmp_path / "rows.txt"

    async def stored(**_: Any) -> str:
        return path.name

    monkeypatch.setattr(text, "store_media_file", stored)
    monkeypatch.setattr(text, "get_exec_file_path", lambda *_: str(path))

    async def run(
        content: str, seen: list[str] | None = None, **inputs: Any
    ) -> list[str]:
        path.write_text(content, encoding="utf-8")
        seen = [] if seen is None else seen
        async for name, value in FileReadBlock().run(
            FileReadBlock.Input(file_input="rows.txt", **inputs),
            execution_context=ExecutionContext(user_id="u", graph_exec_id="g"),
        ):
            assert name == "content"
            seen.append(value)
        return seen

    return run


@pytest.mark.parametrize(
    "inputs, expected",
    [
        ({}, ["one", "two", "three"]),
        ({"skip_rows": 1, "row_limit": 1}, ["two"]),
        # Rows are cut on their own, never across a row's end.
        ({"size_limit": 2}, ["on", "e", "tw", "o", "th", "re", "e"]),
        ({"skip_rows": 5}, []),
    ],
)
async def test_each_row_is_an_output_of_its_own(read, inputs, expected):
    assert await read("one\ntwo\nthree", delimiter="\n", **inputs) == expected


@pytest.mark.parametrize("size_limit", [0, 5])
async def test_a_blank_row_is_an_empty_output_but_a_final_newline_is_not_a_row(
    read, size_limit
):
    rows = await read("one\n\nthree\n", delimiter="\n", size_limit=size_limit)

    assert rows == ["one", "", "three"]


@pytest.mark.parametrize(
    "content, inputs, expected",
    [
        ("one\ntwo\n", {}, ["one\ntwo\n"]),
        ("one\ntwo", {"size_limit": 4}, ["one\n", "two"]),
        ("one", {"skip_rows": 1}, [""]),
        ("", {}, []),
    ],
)
async def test_without_a_delimiter_nothing_changes(read, content, inputs, expected):
    assert await read(content, **inputs) == expected


@pytest.mark.parametrize(
    "content, inputs, expected",
    [
        ("", {}, []),
        # A header alone, as an export with no records has.
        ("name,age\n", {"skip_rows": 1}, []),
        ("name,age", {"skip_rows": 1}, []),
        ("name,age\nAda,36\n", {"skip_rows": 7}, []),
        # A blank row that is picked is still a row.
        ("name,age\n\nAda,36\n", {"skip_rows": 1, "row_limit": 1}, [""]),
        ("name,age\n\n", {"skip_rows": 1}, [""]),
    ],
)
async def test_no_rows_give_no_output(read, content, inputs, expected):
    assert await read(content, delimiter="\n", **inputs) == expected


@pytest.mark.parametrize(
    "inputs, count", [({}, 4), ({"row_limit": 2, "size_limit": 1}, 5)]
)
async def test_too_many_outputs_are_refused_before_the_first(
    read, monkeypatch, inputs, count
):
    monkeypatch.setattr(text, "MAX_ROW_OUTPUTS", 3)
    content = "aaa\nbb\nc\nd\n"
    seen: list[str] = []

    with pytest.raises(ValueError, match=f"{count} outputs, over the limit of 3"):
        await read(content, seen, delimiter="\n", **inputs)
    assert seen == []
    assert await read(content, delimiter="\n", row_limit=3) == ["aaa", "bb", "c"]


@pytest.mark.parametrize(
    "inputs, advice",
    [
        ({}, "Set a row limit to read it in parts."),
        ({"row_limit": 4}, "Lower the row limit, and use skip rows to read the rest."),
    ],
)
async def test_the_refusal_says_how_to_read_a_long_file(
    read, monkeypatch, inputs, advice
):
    monkeypatch.setattr(text, "MAX_ROW_OUTPUTS", 3)

    with pytest.raises(ValueError, match=f"{advice}$"):
        await read("a\nb\nc\nd\ne", delimiter="\n", **inputs)
    rows = await read("a\nb\nc\nd\ne", delimiter="\n", row_limit=3, skip_rows=3)
    assert rows == ["d", "e"]


async def test_the_size_limit_counts_characters(read):
    assert await read("äöüß", size_limit=2) == ["äö", "üß"]
    [size_limit] = [
        field
        for name, field in FileReadBlock.Input.model_fields.items()
        if name == "size_limit"
    ]
    assert "number of characters" in (size_limit.description or "")


async def test_the_refusal_of_one_long_row_says_what_helps(read, monkeypatch):
    monkeypatch.setattr(text, "MAX_ROW_OUTPUTS", 3)

    with pytest.raises(ValueError, match="or raise the size limit"):
        await read("aaaaaaaa", delimiter="\n", row_limit=1, size_limit=2)
    assert await read("aaaaaaaa", delimiter="\n", size_limit=3) == ["aaa", "aaa", "aa"]
