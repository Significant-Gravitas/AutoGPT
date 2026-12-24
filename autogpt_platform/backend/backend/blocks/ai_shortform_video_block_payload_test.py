import json
from unittest.mock import AsyncMock, patch

import pytest

from backend.blocks import ai_shortform_video_block as revid
from backend.blocks.elevenlabs import _voices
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
    assert revid.Voice.CALLUM.voice_id == "5OSluWlAJntR1KG2pWaB"
    assert revid.Voice.CALLUM.voice_id == serving_voice_id_after_expiry(
        "N2lVS1w4EtoT3dr4eOWO"
    )
    assert "N2lVS1w4EtoT3dr4eOWO" not in {voice.voice_id for voice in revid.Voice}


def test_default_voices_exclude_expiring_elevenlabs_ids():
    expected_ids = {
        revid.Voice.LILY: "22N9cF8z0o7y23njdyaY",
        revid.Voice.DANIEL: "fnYMz3F5gMEDGMWcH1ex",
        revid.Voice.BRIAN: "8dEUmyPMdDdK91vboYih",
        revid.Voice.JESSICA: "g7LVvkPWALzPxOQbF6OE",
        revid.Voice.CALLUM: "5OSluWlAJntR1KG2pWaB",
        revid.Voice.EVA: "WQP7cQUF5aAS6Axh5yaa",
    }
    for voice, expected_id in expected_ids.items():
        assert voice.voice_id == expected_id

    expiring_ids = {
        "N2lVS1w4EtoT3dr4eOWO",
        "pFZP5JQG7iQjIQuC4Bku",
        "onwK4e9ZLuTAKqWW03F9",
        "nPczCjzI2devNBz1zQrb",
        "cgSgspJ2msm6clMCkdW9",
        "FGY2WhTYpPnrIDTdsKH5",
    }
    assert expiring_ids.isdisjoint({voice.voice_id for voice in revid.Voice})


def test_no_voice_names_the_callum_id_elevenlabs_cannot_find():
    not_found = "fs2OqxduwXgp9foh2xjK"
    assert not_found not in {voice.voice_id for voice in revid.Voice}
    assert not_found not in _voices._REPLACEMENT_VOICES.values()


def serving_voice_id_after_expiry(voice_id: str) -> str:
    with patch.object(_voices, "_today", return_value=_voices.DEFAULT_VOICES_EXPIRE_ON):
        return _voices.serving_voice_id(voice_id)
