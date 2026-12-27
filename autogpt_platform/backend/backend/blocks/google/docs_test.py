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


@pytest.mark.parametrize(
    "block_cls",
    [
        docs.GoogleDocsReplaceAllWithMarkdownBlock,
        docs.GoogleDocsReplaceRangeWithMarkdownBlock,
    ],
)
@pytest.mark.parametrize("markdown", ["   ", "DONE"])
async def test_markdown_replacement_is_atomic(block_cls, markdown, monkeypatch):
    service = Mock()
    documents = service.documents.return_value
    documents.get.return_value.execute.return_value = {
        "body": {"content": [{"endIndex": 101}]}
    }
    monkeypatch.setattr(docs, "_build_docs_service", lambda credentials: service)
    block = block_cls()
    inputs = dict(block.test_input, markdown=markdown)
    outputs = [
        output
        async for output in block.run(
            block.input_schema(**inputs), credentials=TEST_CREDENTIALS
        )
    ]

    if not markdown.strip():
        documents.batchUpdate.assert_not_called()
        assert [key for key, _ in outputs] == ["error"]
        return

    start = inputs.get("start_index", 1)
    end = inputs.get("end_index", 100)
    requests = [
        {"deleteContentRange": {"range": {"startIndex": start, "endIndex": end}}},
        {"insertText": {"location": {"index": start}, "text": "DONE\n"}},
    ]
    documents.batchUpdate.assert_called_once_with(
        documentId=inputs["document"]["id"], body={"requests": requests}
    )
    documents.batchUpdate.return_value.execute.assert_called_once_with()
    assert outputs[0][0] == "result"
    assert outputs[0][1]["requests_count"] == 1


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
