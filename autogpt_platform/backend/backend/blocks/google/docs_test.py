from typing import cast
from unittest.mock import Mock

import pytest

from backend.blocks import get_blocks
from backend.blocks.google import docs
from backend.blocks.google._auth import TEST_CREDENTIALS
from backend.data.block import BlockInput

_DOCUMENT_BLOCKS = [
    block
    for block in get_blocks().values()
    if block.__module__ == docs.__name__
    and "document" in block().input_schema.model_fields
]


@pytest.mark.parametrize("block_cls", _DOCUMENT_BLOCKS, ids=lambda b: b.__name__)
async def test_a_block_with_no_document_selected_yields_only_that_error(block_cls):
    block = block_cls()
    test_input = cast(BlockInput, block.test_input)
    inputs = {k: v for k, v in test_input.items() if k != "document"}

    outputs = [
        output
        async for output in block.run(
            block.input_schema(**inputs), credentials=TEST_CREDENTIALS
        )
    ]

    assert outputs == [("error", "No document selected")]


@pytest.mark.parametrize(
    "text, find_text, match_case, expected",
    [
        ("Total={{SUM}} USD", "{{SUM}}", False, [(7, 14)]),
        ("📊 Total={{SUM}} USD", "{{SUM}}", False, [(10, 17)]),
        ("A{{📊}}B", "{{📊}}", True, [(2, 8)]),
        ("İ={{sum}}", "{{SUM}}", False, [(3, 10)]),
        ("İ i", "i", False, [(3, 4)]),
        ("aaa", "aa", True, [(1, 3)]),
        ("aaaa", "aa", True, [(1, 3), (3, 5)]),
        ("📊{{sum}}📊{{SUM}}", "{{SUM}}", False, [(3, 10), (12, 19)]),
        ("📊{{sum}}📊{{SUM}}", "{{SUM}}", True, [(12, 19)]),
    ],
)
def test_markdown_replacement_uses_utf16_indices(text, find_text, match_case, expected):
    service = Mock()
    run = {"startIndex": 1, "textRun": {"content": text}}
    service.documents().get.return_value.execute.return_value = {
        "body": {"content": [{"paragraph": {"elements": [run]}}]}
    }
    block = docs.GoogleDocsReplaceContentWithMarkdownBlock()

    assert block._find_text_positions(service, "doc", find_text, match_case) == expected
