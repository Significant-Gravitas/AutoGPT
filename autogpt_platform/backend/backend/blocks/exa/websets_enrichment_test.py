"""Tests for the Exa Websets enrichment blocks, and for the address every
Websets block reaches through the Exa SDK."""

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from backend.blocks.exa.websets_api import ExaWebsetsBlockBase
from backend.blocks.exa.websets_enrichment import (
    ExaCancelEnrichmentBlock,
    ExaCreateEnrichmentBlock,
    ExaDeleteEnrichmentBlock,
    ExaGetEnrichmentBlock,
    WebsetEnrichmentModel,
)
from backend.blocks.exa.websets_fixtures import (
    TIMESTAMP,
    collect_outputs,
    sample_webset,
)
from backend.blocks.exa.websets_import_export import ExaExportWebsetBlock
from backend.blocks.exa.websets_items import (
    ExaBulkWebsetItemsBlock,
    ExaDeleteWebsetItemBlock,
    ExaGetNewItemsBlock,
    ExaGetWebsetItemBlock,
    ExaListWebsetItemsBlock,
    ExaWebsetItemsSummaryBlock,
)
from backend.blocks.exa.websets_polling import ExaWaitForEnrichmentBlock
from backend.blocks.exa.websets_types import ApiWebset

WEBSET = "/websets/v0/websets/ws_floss%23readme"
ENRICHMENT = f"{WEBSET}/enrichments/enr_colors%3Ftab%3Dreadme"
ITEM = f"{WEBSET}/items/item_1%2F..%2F.."
PASTED = {
    "webset_id": "ws_floss#readme",
    "enrichment_id": "enr_colors?tab=readme",
    "item_id": "item_1/../..",
}
ENRICHMENT_ANSWER = {
    "id": "enr_colors",
    "object": "webset_enrichment",
    "status": "completed",
    "websetId": "ws_floss",
    "title": "Floss colors",
    "description": "Colors",
    "format": "options",
    "options": [{"label": "DMC"}],
    "instructions": None,
    "metadata": {},
    "createdAt": TIMESTAMP,
    "updatedAt": TIMESTAMP,
}
ITEM_ANSWER = {
    "id": "item_1",
    "object": "webset_item",
    "source": "search",
    "sourceId": "search_1",
    "websetId": "ws_floss",
    "properties": {
        "type": "company",
        "url": "https://example.com",
        "description": "A company",
        "company": {"name": "Company"},
    },
    "evaluations": [],
    "enrichments": [],
    "createdAt": TIMESTAMP,
    "updatedAt": TIMESTAMP,
}


def _sdk_enrichment(**overrides):
    # exa_py parses with use_enum_values=True, so status/format are plain
    # strings, not enums.
    fields = {
        "id": "enr_floss_colors",
        "webset_id": "ws_needlepoint_q4",
        "status": "completed",
        "title": "Floss colors",
        "description": "Colors",
        "format": "number",
        "options": None,
        "instructions": None,
        "metadata": {},
        "created_at": None,
        "updated_at": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_from_sdk_keeps_plain_string_format():
    assert WebsetEnrichmentModel.from_sdk(_sdk_enrichment()).format == "number"


def test_from_sdk_defaults_missing_format_to_text():
    model = WebsetEnrichmentModel.from_sdk(_sdk_enrichment(format=None))
    assert model.format == "text"


@pytest.fixture
def exa_requests(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the real SDK sends Exa, as "METHOD path": only Exa's host is faked,
    as the database client in the same process speaks httpx too."""
    sent: list[str] = []
    really_send = httpx.AsyncHTTPTransport.handle_async_request

    async def answer(
        transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.url.host != "api.exa.ai":
            return await really_send(transport, request)
        path = request.url.raw_path.decode().partition("?")[0]
        sent.append(f"{request.method} {path}")
        body: dict[str, Any] = ENRICHMENT_ANSWER
        if path.endswith("/items"):
            body = {"data": [], "hasMore": False, "nextCursor": None}
        elif "/items/" in path:
            body = ITEM_ANSWER
        return httpx.Response(200, content=json.dumps(body), request=request)

    async def get_webset(*_: object) -> ApiWebset:
        return ApiWebset.model_validate(sample_webset())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    # Not the SDK's: it goes through `_api`, which has tests of its own.
    monkeypatch.setattr(ExaWebsetsBlockBase, "_get_webset", get_webset)
    return sent


SDK_BLOCKS = [
    (
        ExaCreateEnrichmentBlock,
        {"description": "Colors", "wait_for_completion": True},
        # Polled by the ID Exa answered with.
        [f"POST {WEBSET}/enrichments", f"GET {WEBSET}/enrichments/enr_colors"],
    ),
    (ExaGetEnrichmentBlock, {}, [f"GET {ENRICHMENT}"]),
    (ExaDeleteEnrichmentBlock, {}, [f"DELETE {ENRICHMENT}"]),
    (
        ExaCancelEnrichmentBlock,
        {},
        [f"POST {ENRICHMENT}/cancel", f"GET {WEBSET}/items"],
    ),
    (
        ExaWaitForEnrichmentBlock,
        {"sample_results": True},
        [f"GET {ENRICHMENT}", f"GET {WEBSET}/items"],
    ),
    (ExaGetWebsetItemBlock, {}, [f"GET {ITEM}"]),
    (ExaDeleteWebsetItemBlock, {}, [f"DELETE {ITEM}"]),
    (ExaListWebsetItemsBlock, {}, [f"GET {WEBSET}/items"]),
    (ExaBulkWebsetItemsBlock, {}, [f"GET {WEBSET}/items"]),
    (ExaWebsetItemsSummaryBlock, {}, [f"GET {WEBSET}/items"]),
    (ExaGetNewItemsBlock, {}, [f"GET {WEBSET}/items"]),
    (ExaExportWebsetBlock, {}, [f"GET {WEBSET}/items"]),
]


def _inputs(block: type, ids: dict[str, str], extra: dict[str, Any]) -> dict[str, Any]:
    fields = block().input_schema.model_fields
    return {k: v for k, v in ids.items() if k in fields} | extra


@pytest.mark.asyncio
@pytest.mark.parametrize("block, extra, expected", SDK_BLOCKS)
async def test_a_pasted_id_stays_on_the_blocks_own_route(
    exa_requests, block, extra, expected
):
    """An ID pasted with "#...", "?..." or "/../.." cut the address short: Delete
    Enrichment and Delete Webset Item then asked Exa to delete the webset."""
    await collect_outputs(block(), **_inputs(block, PASTED, extra))

    assert exa_requests == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("dot_id", [".", ".."])
@pytest.mark.parametrize(
    "block, field",
    [
        (block, field)
        for block, _, _ in SDK_BLOCKS
        for field in PASTED
        if field in block().input_schema.model_fields
    ],
)
async def test_a_dot_id_is_refused_before_any_request(
    exa_requests, block, field, dot_id
):
    """Quoting leaves "." and ".." as they are, and an HTTP client folds them
    into the parent route: the webset itself, for one of its enrichments."""
    ids = {name: "plain" for name in PASTED} | {field: dot_id}
    extra = {"description": "Colors"} if block is ExaCreateEnrichmentBlock else {}

    with pytest.raises(ValueError, match="not a valid path segment"):
        await collect_outputs(block(), **_inputs(block, ids, extra))

    assert exa_requests == []


@pytest.mark.asyncio
async def test_get_enrichment_reports_its_format(exa_requests):
    outputs = dict(
        await collect_outputs(
            ExaGetEnrichmentBlock(), webset_id="ws_floss", enrichment_id="enr_colors"
        )
    )

    assert outputs["format"] == "options"
    assert exa_requests == ["GET /websets/v0/websets/ws_floss/enrichments/enr_colors"]
