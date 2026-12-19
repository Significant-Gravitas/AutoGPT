"""The files a Replicate model makes are saved to the user's workspace.

Replicate deletes them after an hour. Both blocks keep giving Replicate's
answer on ``result``, unchanged, and give the saved copies on ``files``.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.api.features.store.exceptions import VirusDetectedError, VirusScanError
from backend.blocks.replicate import _helper, flux_advanced, replicate_block
from backend.blocks.replicate._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.replicate._helper import FinishedPrediction
from backend.blocks.replicate.flux_advanced import ReplicateFluxAdvancedModelBlock
from backend.blocks.replicate.replicate_block import ReplicateModelBlock
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError
from backend.util.virus_scanner import LIMITS_EXCEEDED

A = "https://replicate.delivery/xezq/a/out-0.webp"
B = "https://pbxt.replicate.delivery/b/out-1"
SAVED = {A: "workspace://file-a#image/webp", B: "workspace://file-b#image/png"}
CONTEXT = ExecutionContext(
    user_id="user-1", graph_exec_id="exec-1", workspace_id="workspace-1"
)


@pytest.fixture
def store(monkeypatch):
    mock = AsyncMock(side_effect=lambda file, **_: SAVED[file])
    monkeypatch.setattr(_helper, "store_media_file", mock)
    return mock


@pytest.fixture
def run_generic(monkeypatch):
    # Which models may run is replicate_block_version_test's; this one runs as given.
    monkeypatch.setattr(
        replicate_block, "runnable_version", AsyncMock(return_value=None)
    )

    async def run(output, context=CONTEXT) -> list[tuple]:
        _answer(monkeypatch, replicate_block, output)
        return await _outputs(
            ReplicateModelBlock(),
            ReplicateModelBlock.Input(
                credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
                model_name="owner/model",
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
    run_generic, store, output, result, files
):
    assert await run_generic(output) == _generic_outputs(result, files)
    for call in store.await_args_list:
        assert call.kwargs["execution_context"] is CONTEXT
        assert call.kwargs["return_format"] == "for_block_output"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output, result",
    [
        pytest.param("a cat", "a cat", id="text"),
        pytest.param(["a ", "cat"], "a cat", id="text in pieces"),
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
@pytest.mark.parametrize("output", [A, [A], [A, B]])
async def test_flux_block_saves_the_image_it_gives(run_flux, store, output):
    assert await run_flux(output) == [("result", A), ("files", [SAVED[A]])]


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
