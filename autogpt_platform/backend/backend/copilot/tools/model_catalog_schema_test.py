"""Check untrusted schemas and file disclosure through the expert block runner."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.blocks.model_catalog import schema

from ._model_catalog_fixtures import INPUT_SCHEMA, INPUTS, MODEL, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_resolved_media_is_checked_against_composed_pattern(service, monkeypatch):
    service.credential = TEST_CREDENTIALS
    monkeypatch.setitem(
        INPUT_SCHEMA["properties"],
        "references",
        {
            "anyOf": [
                {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "format": "data-uri",
                        "pattern": "^data:",
                    },
                },
                {"type": "null"},
            ]
        },
    )
    args = {**PREPARE, "inputs": {**INPUTS, "references": ["workspace://source"]}}
    uri = "data:image/png;base64,YQ=="
    service.stored.side_effect = ["https://example.org/not-data", uri, uri]
    assert "error" in await service.run(**args)
    token = (await service.run(**args))["request_id"]
    await service.run(action="run", request_id=token)
    assert service.submissions == [{**INPUTS, "references": [uri]}]


async def test_prepare_fails_closed_on_pattern_timeout_off_the_event_loop(
    service, monkeypatch
):
    monkeypatch.setitem(
        INPUT_SCHEMA["properties"],
        "prompt",
        {
            "anyOf": [
                {"$schema": "http://json-schema.org/draft-07/schema#", "pattern": "^a"},
                {"type": "null"},
            ]
        },
    )
    compiled = MagicMock()

    def check(value, *, timeout, concurrent):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        assert value == INPUTS["prompt"] and 0 < timeout <= 1 and concurrent
        raise TimeoutError

    compiled.search.side_effect = check
    monkeypatch.setattr(schema, "compile_user_regex", lambda expression: compiled)
    result = await service.run(**PREPARE)
    assert "cannot be checked safely" in result["error"]
    compiled.search.assert_called_once()
    assert not service.wallet.debits and not service.submissions


@pytest.mark.parametrize(
    "constraint",
    [
        {"pattern": "["},
        {"pattern": "a{50000}"},
        {"patternProperties": {"^a": {"type": "string"}}},
    ],
)
async def test_prepare_rejects_unsafe_patterns_before_pricing(
    service, monkeypatch, constraint
):
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "prompt", constraint)
    assert "error" in await service.run(**PREPARE)
    assert not service.wallet.debits and not service.submissions


async def test_changed_workspace_content_never_reaches_the_second_fal_estimate(
    service, monkeypatch
):
    monkeypatch.setitem(
        INPUT_SCHEMA["properties"], "image_url", {"type": "string", "format": "uri"}
    )
    description = await service.run(action="describe", model_id=MODEL)
    assert "contents of selected workspace files" in description["pricing_notice"]
    original = "data:image/png;base64,YQ=="
    service.stored.side_effect = [original, "data:image/png;base64,Yg=="]
    respond = service.respond
    estimates = []

    def capture(request):
        if request.url.path.endswith("/pricing/estimate"):
            estimates.append(json.loads(request.content)["items"][0]["input"])
            return {
                "pricing": "account",
                "currency": "USD",
                "confidence": "exact",
                "status": "complete",
                "items": [{"endpoint_id": MODEL, "status": "complete"}],
                "cost_total": "0.14",
            }
        return respond(request)

    monkeypatch.setattr(service, "respond", capture)
    quote = await service.run(
        **{**PREPARE, "inputs": {**INPUTS, "image_url": "workspace://source"}}
    )
    result = await service.run(action="run", request_id=quote["request_id"])
    assert "changed" in result["error"]
    assert estimates == [{**INPUTS, "image_url": original}]
    assert not service.submissions and service.wallet.paid == 0
