"""Nano Banana 3 in the AI Image Generator, Customizer and Editor blocks: each
block sends it to Replicate's ``google/nano-banana-3`` at the resolution its
price is set for, makes it the default, and charges 1.5x the Replicate price."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks.ai_image_customizer import AIImageCustomizerBlock, GeminiImageModel
from backend.blocks.ai_image_generator_block import AIImageGeneratorBlock, ImageGenModel
from backend.blocks.flux_kontext import AIImageEditorBlock, ImageEditorModel
from backend.executor.utils import block_usage_cost
from backend.integrations.credentials_store import replicate_credentials

_PLATFORM_CREDENTIALS = {
    "id": replicate_credentials.id,
    "provider": replicate_credentials.provider,
    "type": replicate_credentials.type,
    "title": replicate_credentials.title,
}
_OUTPUT_URL = "https://replicate.delivery/out.jpg"


def _replicate_client() -> MagicMock:
    client = MagicMock()
    client.async_run = AsyncMock(return_value=_OUTPUT_URL)
    return client


def test_nano_banana_3_is_the_default_model():
    assert (
        AIImageGeneratorBlock.Input.model_fields["model"].default
        == ImageGenModel.NANO_BANANA_3
    )
    assert (
        AIImageCustomizerBlock.Input.model_fields["model"].default
        == GeminiImageModel.NANO_BANANA_3
    )
    assert (
        AIImageEditorBlock.Input.model_fields["model"].default
        == ImageEditorModel.NANO_BANANA_3
    )


@pytest.mark.parametrize(
    "block, model, credits",
    [
        # $0.0504 per image at 2K x 1.5 = 7.56
        (AIImageGeneratorBlock(), ImageGenModel.NANO_BANANA_3, 8),
        # $0.0336 per image at 1K x 1.5 = 5.04
        (AIImageCustomizerBlock(), GeminiImageModel.NANO_BANANA_3, 6),
        (AIImageEditorBlock(), ImageEditorModel.NANO_BANANA_3, 6),
    ],
)
def test_nano_banana_3_costs_at_least_1_5x_the_replicate_price(block, model, credits):
    cost, cost_filter = block_usage_cost(
        block, {"model": model, "credentials": _PLATFORM_CREDENTIALS}
    )
    assert cost_filter["model"] == model
    assert cost == credits

    # The default (no model saved on the node) is priced as Nano Banana 3 too.
    default_cost, _ = block_usage_cost(block, {"credentials": _PLATFORM_CREDENTIALS})
    assert default_cost == credits


@pytest.mark.asyncio
async def test_generator_sends_nano_banana_3_at_2k():
    block = AIImageGeneratorBlock()
    input_data = AIImageGeneratorBlock.Input.model_validate(
        {
            "credentials": _PLATFORM_CREDENTIALS,
            "prompt": "a red panda",
            "model": ImageGenModel.NANO_BANANA_3,
        }
    )
    client = _replicate_client()
    with patch(
        "backend.blocks.ai_image_generator_block.ReplicateClient",
        return_value=client,
    ):
        url = await block.generate_image(input_data, replicate_credentials)

    assert url == _OUTPUT_URL
    model_name = client.async_run.await_args.args[0]
    sent = client.async_run.await_args.kwargs["input"]
    assert model_name == "google/nano-banana-3"
    assert sent["resolution"] == "2K"
    assert sent["aspect_ratio"] == "1:1"


@pytest.mark.asyncio
async def test_customizer_sends_nano_banana_3_at_1k():
    client = _replicate_client()
    with patch(
        "backend.blocks.ai_image_customizer.ReplicateClient", return_value=client
    ):
        url = await AIImageCustomizerBlock().run_model(
            api_key=SecretStr("key"),
            model_name=GeminiImageModel.NANO_BANANA_3.value,
            prompt="make it blue",
            images=[],
            aspect_ratio="1:1",
            output_format="jpg",
        )

    assert url == _OUTPUT_URL
    assert client.async_run.await_args.args[0] == "google/nano-banana-3"
    assert client.async_run.await_args.kwargs["input"]["resolution"] == "1K"


@pytest.mark.asyncio
async def test_customizer_leaves_other_models_at_their_replicate_default():
    client = _replicate_client()
    with patch(
        "backend.blocks.ai_image_customizer.ReplicateClient", return_value=client
    ):
        await AIImageCustomizerBlock().run_model(
            api_key=SecretStr("key"),
            model_name=GeminiImageModel.NANO_BANANA_2.value,
            prompt="make it blue",
            images=[],
            aspect_ratio="1:1",
            output_format="jpg",
        )

    assert "resolution" not in client.async_run.await_args.kwargs["input"]


@pytest.mark.asyncio
async def test_editor_sends_nano_banana_3_at_1k_with_the_input_image():
    client = _replicate_client()
    with patch("backend.blocks.flux_kontext.ReplicateClient", return_value=client):
        url = await AIImageEditorBlock().run_model(
            api_key=SecretStr("key"),
            model=ImageEditorModel.NANO_BANANA_3,
            prompt="add a hat",
            input_image_b64="data:image/png;base64,MQ==",
            aspect_ratio="match_input_image",
            seed=None,
            user_id="u1",
            graph_exec_id="g1",
        )

    assert url == _OUTPUT_URL
    assert client.async_run.await_args.args[0] == "google/nano-banana-3"
    sent = client.async_run.await_args.kwargs["input"]
    assert sent["resolution"] == "1K"
    assert sent["image_input"] == ["data:image/png;base64,MQ=="]
