"""The files a Replicate model makes are saved to the user's workspace.

Replicate soon deletes them. Both blocks keep giving Replicate's
answer on ``result``, unchanged, and give the saved copies on ``files``.
"""

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.features.store.exceptions import VirusDetectedError, VirusScanError
from backend.blocks.replicate import _helper, flux_advanced, replicate_block
from backend.blocks.replicate._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.replicate._helper import FinishedPrediction
from backend.blocks.replicate.flux_advanced import ReplicateFluxAdvancedModelBlock
from backend.blocks.replicate.replicate_block import ReplicateModelBlock
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPServerError
from backend.util.virus_scanner import LIMITS_EXCEEDED

A = "https://replicate.delivery/xezq/a/out-0.webp"
B = "https://pbxt.replicate.delivery/b/out-1"
# Replicate runs some models through a partner, whose links are signed.
C = "https://outputs.acct.r2.example.com/out/c?X-Amz-Expires=86400&X-Amz-Signature=s"
SAVED = {
    A: "workspace://file-a#image/webp",
    B: "workspace://file-b#image/png",
    C: "workspace://file-c#image/webp",
}
FILE = {"type": "string", "format": "uri"}
TEXT = {"type": "string"}
CONTEXT = ExecutionContext(
    user_id="user-1", graph_exec_id="exec-1", workspace_id="workspace-1"
)


@pytest.fixture
def store(monkeypatch):
    mock = AsyncMock(side_effect=lambda file, **_: SAVED[file])
    monkeypatch.setattr(_helper, "store_media_file", mock)
    return mock


class FakeReplicate:
    """Answers the requests for a model's output schema: the latest version
    its listing names, and what ``/versions/<id>`` answers, which is a pinned
    version or the version an official model serves."""

    def __init__(self):
        self.schemas: dict = {"Output": TEXT}
        self.version_schemas: dict | None = None
        self.official = False
        self.status = 200
        self.paths: list[str] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.raw_path.decode())
        if "/versions/" in self.paths[-1]:
            schemas = self.version_schemas or self.schemas
            return httpx.Response(self.status, json=_version(schemas))
        model = {"is_official": self.official, "latest_version": _version(self.schemas)}
        return httpx.Response(self.status, json=model)


def _version(schemas: dict) -> dict:
    return {"id": "listed-1", "openapi_schema": {"components": {"schemas": schemas}}}


@pytest.fixture(autouse=True)
def replicate(monkeypatch):
    fake = FakeReplicate()
    monkeypatch.setattr(_helper, "_transport", lambda: httpx.MockTransport(fake.answer))
    return fake


@pytest.fixture
def run_generic(monkeypatch):
    # Which models may run is replicate_block_version_test's; this one runs as given.
    monkeypatch.setattr(
        replicate_block, "runnable_version", AsyncMock(return_value=None)
    )

    async def run(output, context=CONTEXT, **inputs) -> list[tuple]:
        _answer(monkeypatch, replicate_block, output)
        return await _outputs(
            ReplicateModelBlock(),
            ReplicateModelBlock.Input(
                credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
                **{"model_name": "owner/model", **inputs},
            ),
            context,
        )

    return run


@pytest.fixture
def run_flux(monkeypatch):
    async def run(output, context=CONTEXT) -> list[tuple]:
        _answer(monkeypatch, flux_advanced, output)
        return await _outputs(
            ReplicateFluxAdvancedModelBlock(),
            ReplicateFluxAdvancedModelBlock.Input(
                credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
                prompt="a lake",
            ),
            context,
        )

    return run


def _answer(monkeypatch, module, output) -> None:
    prediction = FinishedPrediction(id="pred-1", output=output)
    monkeypatch.setattr(module, "run_prediction", AsyncMock(return_value=prediction))


async def _outputs(block, input_data, context) -> list[tuple]:
    return [
        output
        async for output in block.run(
            input_data, credentials=TEST_CREDENTIALS, execution_context=context
        )
    ]


def _generic_outputs(result: str, files: list[str] | None = None) -> list[tuple]:
    return [
        ("result", result),
        *([("files", files)] if files else []),
        ("status", "succeeded"),
        ("model_name", "owner/model"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output, result, files",
    [
        pytest.param(A, A, [SAVED[A]], id="one file"),
        pytest.param([A], A, [SAVED[A]], id="a list of one file"),
        pytest.param([A, B], A + B, [SAVED[A], SAVED[B]], id="a list of files"),
        pytest.param([A, A], A + A, [SAVED[A]], id="the same file twice"),
        pytest.param(
            [{"image": A, "score": 1}],
            str({"image": A, "score": 1}),
            [SAVED[A]],
            id="JSON with a file in it",
        ),
        pytest.param(
            {"image": A, "score": 1},
            "No output received",
            [SAVED[A]],
            id="a JSON object with a file in it",
        ),
    ],
)
async def test_files_are_saved_and_result_is_unchanged(
    run_generic, store, replicate, output, result, files
):
    assert await run_generic(output) == _generic_outputs(result, files)
    for call in store.await_args_list:
        assert call.kwargs["execution_context"] is CONTEXT
        assert call.kwargs["return_format"] == "for_block_output"
    assert not replicate.paths


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schemas",
    [
        pytest.param({"Output": FILE}, id="a file"),
        pytest.param({"Output": {"type": "array", "items": FILE}}, id="files"),
        pytest.param(
            {"Output": {"anyOf": [FILE, {"type": "null"}]}}, id="perhaps a file"
        ),
        pytest.param(
            {
                "Output": {"properties": {"images": {"$ref": "#/a/Images"}}},
                "Images": {"items": {"$ref": "#/a/Image"}},
                "Image": {"properties": {"url": FILE, "next": {"$ref": "#/a/Image"}}},
            },
            id="files in JSON",
        ),
    ],
)
async def test_files_on_any_host_are_saved(run_generic, store, replicate, schemas):
    replicate.schemas = schemas

    assert await run_generic(C) == _generic_outputs(C, [SAVED[C]])
    assert await run_generic([A, C]) == _generic_outputs(A + C, [SAVED[A], SAVED[C]])


@pytest.mark.asyncio
async def test_each_schema_is_read_once(run_generic, store, replicate):
    refs = [{"$ref": f"#/a/S{i}"} for i in range(50)]
    replicate.schemas = {"Output": refs[0]} | {
        f"S{i}": {"anyOf": refs} for i in range(50)
    }

    assert await run_generic(C) == _generic_outputs(C)
    store.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_schema_of_the_version_that_ran_is_read(
    run_generic, store, replicate
):
    await run_generic(C)
    await run_generic(C, version="abc/1")
    await run_generic(C, model_name="owner/model:abc")

    assert replicate.paths == [
        "/v1/models/owner/model",
        "/v1/models/owner/model/versions/abc%2F1",
        "/v1/models/owner/model/versions/abc",
    ]
    # Each schema read says text, so the link is not taken for a file.
    store.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_official_model_is_read_for_the_version_it_serves(
    run_generic, store, replicate
):
    """Its listing can name an older version: here one whose output is text,
    while the version it serves makes files."""
    replicate.official = True
    replicate.version_schemas = {"Output": FILE}

    assert await run_generic(C) == _generic_outputs(C, [SAVED[C]])
    assert replicate.paths == [
        "/v1/models/owner/model",
        "/v1/models/owner/model/versions/listed-1",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, schemas",
    [(404, {}), (200, {}), (200, {"Output": None})],
    ids=["no model", "no schema", "no output schema"],
)
async def test_a_link_is_saved_if_the_schema_cannot_be_read(
    run_generic, store, replicate, status, schemas
):
    replicate.status, replicate.schemas = status, schemas

    assert await run_generic(C) == _generic_outputs(C, [SAVED[C]])


@pytest.mark.asyncio
async def test_a_link_from_a_model_without_files_is_logged(run_generic, store, caplog):
    # A link on Replicate's own host is a file, whatever the model declares.
    assert await run_generic([C, A]) == _generic_outputs(C + A, [SAVED[A]])

    [record] = [r for r in caplog.records if r.name == _helper.__name__]
    assert record.getMessage() == (
        "Not saving links on outputs.acct.r2.example.com: "
        "the Replicate model declares no files"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output, result",
    [
        pytest.param("a cat", "a cat", id="text"),
        pytest.param(["a ", "cat"], "a cat", id="text in pieces"),
        pytest.param(["See ", C], f"See {C}", id="a link in pieces of text"),
        pytest.param(f"See {A}", f"See {A}", id="text naming a file"),
        pytest.param(f"{A} is it", f"{A} is it", id="text starting with a file"),
        pytest.param(
            "https://example.com/a.webp",
            "https://example.com/a.webp",
            id="a link elsewhere",
        ),
        pytest.param(
            "https://replicate.delivery.example.com/a.webp",
            "https://replicate.delivery.example.com/a.webp",
            id="a lookalike host",
        ),
        pytest.param("https://[bad", "https://[bad", id="not a URL"),
        pytest.param([{"label": "cat"}], "{'label': 'cat'}", id="JSON"),
        pytest.param({"label": "cat"}, "No output received", id="a JSON object"),
    ],
)
async def test_text_and_json_are_left_alone(run_generic, store, output, result):
    assert await run_generic(output) == _generic_outputs(result)
    store.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [A, [A], [A, B], C])
async def test_flux_block_saves_the_image_it_gives(run_flux, store, output):
    url = output if isinstance(output, str) else output[0]
    assert await run_flux(output) == [("result", url), ("files", [SAVED[url]])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ValueError("Storage limit exceeded"),
        VirusScanError("scanner down"),
        VirusDetectedError(f"{LIMITS_EXCEEDED}MaxFileSize"),
    ],
)
async def test_a_file_that_cannot_be_saved_does_not_fail_the_run(
    run_generic, run_flux, store, error
):
    """The prediction is already paid for, and Replicate's URL still works."""
    store.side_effect = [error, SAVED[B]]
    assert await run_generic([A, B]) == _generic_outputs(A + B, [SAVED[B]])

    store.side_effect = error
    assert await run_flux([A]) == [("result", A)]


@pytest.mark.asyncio
async def test_a_signed_link_that_cannot_be_saved_is_logged_by_its_host(
    run_flux, store, caplog
):
    try:
        raise RuntimeError(f"503, url={C}")
    except RuntimeError as cause:
        error = HTTPServerError(f"HTTP 503 Error: Unavailable, url={C}", 503)
        error.__cause__ = cause
    store.side_effect = error

    assert await run_flux(C) == [("result", C)]

    [record] = [r for r in caplog.records if r.name == _helper.__name__]
    assert record.getMessage() == (
        "Could not save a Replicate file from outputs.acct.r2.example.com: "
        "HTTPServerError 503"
    )
    assert record.exc_info is None


@pytest.mark.asyncio
async def test_saving_is_given_up_after_a_while(run_generic, store, monkeypatch):
    monkeypatch.setattr(_helper, "_SAVE_TIMEOUT_SECONDS", 0.01)

    async def save(file, **_):
        if file == B:
            await asyncio.sleep(60)
        return SAVED[file]

    store.side_effect = save

    assert await run_generic([A, B]) == _generic_outputs(A + B, [SAVED[A]])


@pytest.mark.asyncio
async def test_a_file_with_a_virus_fails_the_run(run_generic, run_flux, store):
    store.side_effect = VirusDetectedError("Eicar")

    with pytest.raises(BlockExecutionError, match="Eicar"):
        await run_generic(A)
    with pytest.raises(ValueError, match="Eicar"):
        await run_flux(A)


@pytest.mark.asyncio
async def test_nothing_is_saved_without_a_workspace(run_generic, store):
    context = ExecutionContext(user_id="user-1", graph_exec_id="exec-1")

    assert await run_generic(A, context) == _generic_outputs(A)
    store.assert_not_awaited()
