import json

import pytest

from backend.blocks.notion._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.notion.create_page import NotionCreatePageBlock

PAGE = {"id": "new-page", "url": "https://notion.so/new-page"}


def _text(block: dict) -> str:
    return block[block["type"]]["rich_text"][0]["text"]["content"]


@pytest.mark.parametrize(
    "line",
    [
        "2024 was strong. Revenue grew 20%.",
        "3.5 stars. Would buy again.",
        "9am. Meeting",
    ],
)
def test_digit_led_sentence_stays_a_paragraph(line):
    """Regression for #15295: digit-led sentences lost their prefix."""
    blocks = NotionCreatePageBlock._markdown_to_blocks(line)
    assert [b["type"] for b in blocks] == ["paragraph"]
    assert _text(blocks[0]) == line


def test_numbered_list_items_are_detected():
    blocks = NotionCreatePageBlock._markdown_to_blocks("1. First\n2. Second\n10. Ten")
    assert [b["type"] for b in blocks] == ["numbered_list_item"] * 3
    assert [_text(b) for b in blocks] == ["First", "Second", "Ten"]


@pytest.mark.parametrize("pieces", [["a" * 2000], ["a" * 2000, "b"]])
async def test_long_paragraph_stays_in_one_block(notion_api, pieces):
    sent = notion_api(PAGE)
    await NotionCreatePageBlock.create_page(
        TEST_CREDENTIALS, "Report", parent_page_id="parent", content="".join(pieces)
    )

    [paragraph] = sent[0][2]["children"]
    segments = paragraph["paragraph"]["rich_text"]
    assert [segment["text"]["content"] for segment in segments] == pieces


@pytest.mark.parametrize("sizes", [[100], [100, 1], [100, 100, 50]])
async def test_overflow_blocks_are_appended_in_order(notion_api, sizes):
    lines = [f"line {n}" for n in range(sum(sizes))]
    sent = notion_api(PAGE, *({"results": []} for _ in sizes[1:]))

    result = await NotionCreatePageBlock.create_page(
        TEST_CREDENTIALS, "Report", parent_page_id="parent", content="\n".join(lines)
    )

    assert result == (PAGE["id"], PAGE["url"])
    assert sent[0][:2] == ("POST", "https://api.notion.com/v1/pages")
    for method, url, _ in sent[1:]:
        assert method == "PATCH"
        assert url == "https://api.notion.com/v1/blocks/new-page/children"
    batches = [body["children"] for _, _, body in sent]
    assert [len(batch) for batch in batches] == sizes
    assert [_text(block) for batch in batches for block in batch] == lines


@pytest.mark.parametrize(
    "tag, language",
    [
        ("js", "javascript"),
        ("py", "python"),
        ("sh", "shell"),
        ("TS", "typescript"),
        ("visual basic", "visual basic"),
        ("unknown", "plain text"),
    ],
)
async def test_code_language_in_second_batch(notion_api, tag, language):
    sent = notion_api(PAGE, {"results": []})
    await NotionCreatePageBlock.create_page(
        TEST_CREDENTIALS,
        "Report",
        parent_page_id="parent",
        content="note\n" * 100 + f"```{tag}\nx = 1\n```",
    )

    [block] = sent[1][2]["children"]
    assert block["code"]["language"] == language
    assert _text(block) == "x = 1"


async def test_create_and_append_fit_the_payload_limit(notion_api):
    sent = notion_api(PAGE, {"results": []}, {"results": []})
    lines = [f"{i} " + "中" * 999 for i in range(180)]

    await NotionCreatePageBlock.create_page(
        TEST_CREDENTIALS,
        "Report",
        parent_database_id="db",
        properties={"Summary": "文" * 2000},
        icon_emoji="📄",
        content="\n".join(lines),
    )

    assert all(len(json.dumps(body).encode()) <= 500_000 for _, _, body in sent)
    assert [_text(b) for _, _, body in sent for b in body["children"]] == lines


@pytest.mark.parametrize(
    "char, count, limit", [("a", 200_001, "100 rich-text"), ("中", 85_000, "500 KB")]
)
async def test_oversized_block_after_first_batch_prevents_creation(
    notion_api, char, count, limit
):
    sent = notion_api(PAGE, {"results": []})

    with pytest.raises(ValueError, match=limit):
        await NotionCreatePageBlock.create_page(
            TEST_CREDENTIALS,
            "Report",
            parent_page_id="parent",
            content="note\n" * 100 + char * count,
        )
    assert not sent


async def test_append_failure_only_reports_an_error_with_the_created_page(notion_api):
    notion_api(PAGE, {"code": "rate_limited"}, statuses=[200, 429])
    block = NotionCreatePageBlock()
    data = block.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        parent_page_id="parent",
        title="Report",
        content="note\n" * 101,
    )

    outputs = [out async for out in block.run(data, credentials=TEST_CREDENTIALS)]

    assert [name for name, _ in outputs] == ["error"]
    assert PAGE["url"] in outputs[0][1]
    assert "rate_limited" in outputs[0][1]
