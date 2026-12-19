"""Check untrusted schemas and file disclosure through the native model tools."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.copilot.model_catalog import schema

from ._model_catalog_fixtures import INPUT_SCHEMA, INPUTS, MODEL, OUTPUT_SCHEMA, PREPARE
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
    monkeypatch.setattr(schema, "monotonic", lambda: 1.0)
    monkeypatch.setattr(schema, "compile_user_regex", lambda expression: compiled)
    result = await service.run(**PREPARE)
    assert "cannot be checked safely" in result["error"]
    compiled.search.assert_called_once()
    assert not service.wallet.debits and not service.submissions


async def test_dynamic_asset_keys_keep_media_schema(service, monkeypatch):
    service.credential = TEST_CREDENTIALS
    monkeypatch.setitem(
        INPUT_SCHEMA["properties"],
        "assets",
        {
            "type": "object",
            "properties": {"caption": {"type": "string"}},
            "additionalProperties": {"type": "string", "format": "uri"},
        },
    )
    inputs = {**INPUTS, "assets": {"cover": "workspace://portrait", "caption": "title"}}
    service.stored.return_value = "data:image/png;base64,YQ=="
    assert (await service.run(**{**PREPARE, "inputs": inputs}))["status"] == "prepared"
    service.stored.assert_awaited_once()
    inputs["assets"]["caption"] = "workspace://text"
    assert "error" in await service.run(**{**PREPARE, "inputs": inputs})


async def test_dynamic_output_saves_non_cdn_media_and_preserves_text(
    service, monkeypatch
):
    monkeypatch.setitem(
        OUTPUT_SCHEMA["properties"],
        "assets",
        {
            "type": "object",
            "properties": {"caption": {"type": "string"}},
            "additionalProperties": {"type": "string", "format": "uri"},
        },
    )
    clip = "https://example.org/clip"
    caption = "https://example.org/article"
    respond = service.respond

    def response(request):
        if request.url.path.endswith("/requests/abc"):
            return {"assets": {"preview": clip, "caption": caption}}
        return respond(request)

    monkeypatch.setattr(service, "respond", response)
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    result = await service.run(action="status", request_id=token)
    assert result["data"]["assets"] == {
        "preview": "workspace://movie.mp4",
        "caption": caption,
    }
    assert result["files"] == ["workspace://movie.mp4"]
    service.stored.assert_awaited_once()
    assert service.stored.await_args.kwargs["file"] == clip


@pytest.mark.parametrize("keyword", ["allOf", "anyOf", "oneOf"])
async def test_composed_inputs_keep_branch_fields_and_reject_typos(
    service, monkeypatch, keyword
):
    service.credential = TEST_CREDENTIALS
    monkeypatch.setitem(
        INPUT_SCHEMA,
        keyword,
        [{"properties": {"seed": {"type": "integer"}}, "required": ["seed"]}],
    )
    args = {**PREPARE, "inputs": {**INPUTS, "seed": 3}}
    assert (await service.run(**args))["status"] == "prepared"
    for extra in ({"seed": "3"}, {"typo": 3}):
        assert "error" in await service.run(
            **{**args, "inputs": {**args["inputs"], **extra}}
        )
    monkeypatch.setitem(INPUT_SCHEMA, "additionalProperties", False)
    assert "error" in await service.run(**args)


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


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "allOf"])
async def test_prepare_bounds_schema_alternatives(service, monkeypatch, keyword):
    field = {"items": {keyword: [{"type": "array"}] * 33}}
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "references", field)
    inputs = {**INPUTS, "references": [[]]}
    result = await service.run(**{**PREPARE, "inputs": inputs})
    assert "schema alternatives" in result["error"]
    assert not service.wallet.debits and not service.submissions


async def test_prepare_bounds_containers_before_loading_files(service, monkeypatch):
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "images", {"type": "array"})
    inputs = {**INPUTS, "images": ["workspace://portrait", *([[]] * 512)]}
    result = await service.run(**{**PREPARE, "inputs": inputs})
    assert "too complex" in result["error"]
    service.stored.assert_not_awaited()
    assert not service.wallet.debits


async def test_excessive_output_settles_without_repeating_delivery(
    service, monkeypatch
):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    respond = service.respond

    def large_output(request):
        if request.url.path.endswith("/requests/abc"):
            return {"frames": [{}] * 512}
        return respond(request)

    monkeypatch.setattr(service, "respond", large_output)
    result = await service.run(action="status", request_id=token)
    assert "too complex" in result["delivery_error"]
    assert result["credits_charged"] == 15
    await service.reconcile()
    assert await service.run(action="status", request_id=token) == result
    assert service.wallet.debits == [21, -6]


async def test_unsafe_array_constraint_is_rejected_before_pricing(service, monkeypatch):
    field = {"type": "array", "uniqueItems": True}
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "references", {"anyOf": [field]})
    result = await service.run(**{**PREPARE, "inputs": {**INPUTS, "references": [{}]}})
    assert "uniqueItems" in result["error"]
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


async def test_schema_literals_survive_description_and_submission(service, monkeypatch):
    service.credential = TEST_CREDENTIALS
    literal = {
        "$schema": "v",
        "uniqueItems": True,
        "patternProperties": [{"$ref": "literal", "examples": 1}],
    }
    field = {"type": "object", "const": literal, "enum": [literal], "default": literal}
    monkeypatch.setitem(
        INPUT_SCHEMA["properties"],
        "uniqueItems",
        {"type": "array", "uniqueItems": False},
    )
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "config", field)
    description = await service.run(action="describe", model_id=MODEL)
    assert description["inputs"]["properties"]["config"] == field
    inputs = {**INPUTS, "config": literal}
    token = (await service.run(**{**PREPARE, "inputs": inputs}))["request_id"]
    await service.run(action="run", request_id=token)
    assert service.submissions == [inputs]


@pytest.mark.parametrize("kind", ["text", "file"])
async def test_nested_discriminator_selects_only_matching_media(
    service, monkeypatch, kind
):
    monkeypatch.setitem(
        OUTPUT_SCHEMA,
        "oneOf",
        [
            {
                "properties": {"text": {"type": "string", "format": "uri"}},
                "allOf": [{"properties": {"kind": {"const": "file"}}}],
            },
            {"properties": {"kind": {"const": "text"}, "text": {"type": "string"}}},
        ],
    )
    url = "https://example.org/article"
    respond = service.respond

    def response(request):
        if request.url.path.endswith("/requests/abc"):
            return {"kind": kind, "text": url}
        return respond(request)

    monkeypatch.setattr(service, "respond", response)
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "COMPLETED"
    result = await service.run(action="status", request_id=token)
    if kind == "text":
        assert result["text"] == url and result["files"] == []
        service.stored.assert_not_awaited()
    else:
        assert result["files"] == ["workspace://movie.mp4"]
        service.stored.assert_awaited_once()


async def test_fal_quote_cannot_read_a_replacement_after_review(service, monkeypatch):
    monkeypatch.setitem(
        INPUT_SCHEMA["properties"],
        "images",
        {"type": "array", "items": {"type": "string", "format": "uri"}},
    )
    manager = AsyncMock()
    manager.get_file_info_by_path.return_value = MagicMock(id="original")
    monkeypatch.setattr(
        "backend.copilot.tools.model_catalog.get_workspace_manager",
        AsyncMock(return_value=manager),
    )
    inputs = {**INPUTS, "images": ["workspace:///portrait.png"]}
    args = {**PREPARE, "inputs": inputs}
    tool = service.tool
    bound = await tool.bind_args("user", service.session, args)
    manager.get_file_info_by_path.return_value = MagicMock(id="replacement")
    assert (await tool.bind_args("user", service.session, args)) != bound
    service.stored.side_effect = FileNotFoundError
    result = await service.run(**bound)
    assert "no longer available" in result["error"]
    assert service.stored.await_args.kwargs["file"] == "workspace://original"
    assert "by ID" in (await service.run(**args))["error"]
    service.stored.assert_awaited_once()
    assert not service.submissions and not service.wallet.debits


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf"])
@pytest.mark.parametrize("kind", ["file", "text"])
async def test_array_alternatives_preserve_media_and_text(
    service, monkeypatch, keyword, kind
):
    service.credential = TEST_CREDENTIALS
    references = {
        keyword: [
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"const": label},
                        "source": source,
                    },
                },
            }
            for label, source in (
                ("file", {"type": "string", "format": "uri"}),
                ("text", {"type": "string"}),
            )
        ]
    }
    monkeypatch.setitem(INPUT_SCHEMA["properties"], "references", references)
    monkeypatch.setitem(OUTPUT_SCHEMA["properties"], "references", references)
    url = "https://example.org/article"
    file = kind == "file"
    source = "workspace://original" if file else url
    inputs = {**INPUTS, "references": [{"kind": kind, "source": source}]}
    service.stored.side_effect = [url, url, "workspace://saved"]
    token = (await service.run(**{**PREPARE, "inputs": inputs}))["request_id"]
    await service.run(action="run", request_id=token)
    sent = [{"kind": kind, "source": url}]
    assert service.submissions == [{**INPUTS, "references": sent}]
    respond = service.respond

    def response(request):
        if request.url.path.endswith("/requests/abc"):
            return {"references": sent}
        return respond(request)

    monkeypatch.setattr(service, "respond", response)
    service.state = "COMPLETED"
    result = await service.run(action="status", request_id=token)
    assert result["data"]["references"][0]["source"] == (
        "workspace://saved" if file else url
    )
    assert result["files"] == (["workspace://saved"] if file else [])
    assert service.stored.await_count == (3 if file else 0)
