"""File Read's outputs: the whole text without a delimiter, one per row with one."""

from pathlib import Path
from typing import Any

import pytest

from backend.blocks import text
from backend.blocks.text import FileReadBlock
from backend.data.execution import ExecutionContext


@pytest.fixture
def read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Runs the block on a file holding *content* and returns its outputs."""
    path = tmp_path / "rows.txt"

    async def stored(**_: Any) -> str:
        return path.name

    monkeypatch.setattr(text, "store_media_file", stored)
    monkeypatch.setattr(text, "get_exec_file_path", lambda *_: str(path))

    async def run(content: str, **inputs: Any) -> list[str]:
        path.write_text(content, encoding="utf-8")
        outputs = [
            output
            async for output in FileReadBlock().run(
                FileReadBlock.Input(file_input="rows.txt", **inputs),
                execution_context=ExecutionContext(user_id="u", graph_exec_id="g"),
            )
        ]
        assert {name for name, _ in outputs} <= {"content"}
        return [value for _, value in outputs]

    return run


@pytest.mark.parametrize(
    "inputs, expected",
    [
        ({}, ["one", "two", "three"]),
        ({"skip_rows": 1, "row_limit": 1}, ["two"]),
        # Rows are cut on their own, never across a row's end.
        ({"size_limit": 2}, ["on", "e", "tw", "o", "th", "re", "e"]),
        ({"skip_rows": 5}, [""]),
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


async def test_too_many_rows_are_refused_until_a_row_limit_fits(read, monkeypatch):
    monkeypatch.setattr(text, "MAX_FILE_ROWS", 3)
    content = "a\nb\nc\nd\n"

    with pytest.raises(ValueError, match="4 rows to output, over the limit of 3"):
        await read(content, delimiter="\n")
    assert await read(content, delimiter="\n", row_limit=3) == ["a", "b", "c"]
