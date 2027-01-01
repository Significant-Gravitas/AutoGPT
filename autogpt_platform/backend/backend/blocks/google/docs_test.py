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
@pytest.mark.parametrize(
    "markdown, reject_batch",
    [
        pytest.param("   ", False, id="whitespace"),
        pytest.param("DONE", False, id="plain-text"),
        pytest.param("# Done\n\n- OK", False, id="heading-and-list"),
        pytest.param("# Done\n\n- OK", True, id="rejected-batch"),
    ],
)
async def test_markdown_replacement_is_atomic(
    block_cls, markdown, reject_batch, monkeypatch
):
    service = Mock()
    documents = service.documents.return_value
    documents.get.return_value.execute.return_value = {
        "body": {"content": [{"endIndex": 101}]}
    }
    execute = documents.batchUpdate.return_value.execute
    if reject_batch:
        execute.side_effect = RuntimeError("Batch rejected")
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
    delete = {"deleteContentRange": {"range": {"startIndex": start, "endIndex": end}}}
    requests = _expected_markdown_requests(markdown, start)
    documents.batchUpdate.assert_called_once_with(
        documentId=inputs["document"]["id"], body={"requests": [delete, *requests]}
    )
    execute.assert_called_once_with()
    if reject_batch:
        assert [key for key, _ in outputs] == ["error"]
        assert "Batch rejected" in outputs[0][1]
        return

    assert outputs[0][0] == "result"
    assert outputs[0][1]["requests_count"] == len(requests)


def _expected_markdown_requests(markdown: str, start: int) -> list[dict]:
    location = {"index": start}
    if markdown == "DONE":
        return [{"insertText": {"location": location, "text": "DONE\n"}}]

    # Both inserts target the same index, so the list is inserted first.
    list_start = start + len("Done\n")
    list_end = list_start + len("OK\n")
    return [
        {"insertText": {"location": location, "text": "OK\n"}},
        {"insertText": {"location": location, "text": "Done\n"}},
        {
            "updateParagraphStyle": {
                "range": {"startIndex": start, "endIndex": list_start},
                "paragraphStyle": {"namedStyleType": "HEADING_1"},
                "fields": "namedStyleType",
            }
        },
        {
            "createParagraphBullets": {
                "range": {"startIndex": list_start, "endIndex": list_end},
                "bulletPreset": "BULLET_DISC_CIRCLE_SQUARE",
            }
        },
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
