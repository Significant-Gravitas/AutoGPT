from unittest.mock import AsyncMock

import pytest

from backend.blocks import ai_shortform_video_block as revid
from backend.data.execution import ExecutionContext

AI_IMAGE_BLOCKS = [revid.AIAdMakerVideoCreatorBlock, revid.AIScreenshotToVideoAdBlock]


@pytest.mark.parametrize("block_class", AI_IMAGE_BLOCKS)
async def test_revid_payload_names_no_openai_image_model(monkeypatch, block_class):
    block = block_class()
    render = AsyncMock(return_value={"pid": "test_pid"})
    monkeypatch.setattr(
        block,
        "create_webhook",
        AsyncMock(return_value=("test_uuid", "https://webhook.site/test_uuid")),
    )
    monkeypatch.setattr(block, "create_video", render)
    monkeypatch.setattr(
        block,
        "wait_for_video",
        AsyncMock(return_value="data:video/mp4;base64,AAAA"),
    )
    monkeypatch.setattr(
        revid, "store_media_file", AsyncMock(return_value="workspace://test_video")
    )

    outputs = [
        output
        async for output in block.run(
            block.Input.model_validate(block.test_input),
            credentials=revid.TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        )
    ]

    assert outputs == [("video_url", "workspace://test_video")]
    assert render.await_args is not None
    params = render.await_args.args[1]["creationParams"]
    assert "forceModelType" not in params
    assert params["imageGenerationModel"] == "ultra"
    assert not any(
        isinstance(value, str) and value.startswith("gpt-image")
        for value in params.values()
    )
