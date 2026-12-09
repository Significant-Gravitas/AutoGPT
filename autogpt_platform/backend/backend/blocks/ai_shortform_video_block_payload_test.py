import json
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
    payload = render.await_args.args[1]
    params = payload["creationParams"]
    assert "forceModelType" not in params
    assert params["imageGenerationModel"] == "ultra"
    sent = json.dumps(payload)
    assert "gpt-image" not in sent and "dall-e" not in sent


def test_callum_voice_uses_replacement_voice_id():
    assert revid.Voice.CALLUM.voice_id == "fs2OqxduwXgp9foh2xjK"
    assert "N2lVS1w4EtoT3dr4eOWO" not in {voice.voice_id for voice in revid.Voice}
