from unittest.mock import AsyncMock

import pytest

from backend.blocks import ai_shortform_video_block as revid
from backend.data.execution import ExecutionContext


@pytest.mark.parametrize(
    "block_type",
    [
        revid.AIShortformVideoCreatorBlock,
        revid.AIAdMakerVideoCreatorBlock,
        revid.AIScreenshotToVideoAdBlock,
    ],
)
async def test_a_video_is_made_with_requests_to_revid_alone(monkeypatch, block_type):
    """The render is polled for, so no other service has to answer."""
    block = block_type()
    ready_url = "data:video/mp4;base64,AAAA"
    store = AsyncMock(return_value="workspace://test_video")
    monkeypatch.setattr(revid, "store_media_file", store)
    sent: list[tuple[str, dict | None]] = []

    def answering(answer: dict):
        async def request(self, url: str, json: dict | None = None, **_):
            sent.append((url, json))
            if not url.startswith("https://www.revid.ai/"):
                raise ConnectionError(f"{url} is unavailable")
            return AsyncMock(json=lambda: answer, status=200, text="")

        return request

    monkeypatch.setattr(revid.Requests, "post", answering({"pid": "test_pid"}))
    monkeypatch.setattr(
        revid.Requests, "get", answering({"status": "ready", "videoUrl": ready_url})
    )
    context = ExecutionContext()

    outputs = [
        output
        async for output in block.run(
            block.Input.model_validate(block.test_input),
            credentials=revid.TEST_CREDENTIALS,
            execution_context=context,
        )
    ]

    assert outputs == [("video_url", "workspace://test_video")]
    [(_, render), (status_url, _)] = sent
    assert render is not None and render["webhook"] is None
    assert status_url.endswith("pid=test_pid")
    store.assert_awaited_once_with(
        file=ready_url, execution_context=context, return_format="for_block_output"
    )
