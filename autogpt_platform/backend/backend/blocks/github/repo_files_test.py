from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.blocks.github._auth import TEST_CREDENTIALS
from backend.blocks.github.repo_files import GithubReadFileBlock
from backend.util.request import Requests

REPO = "https://github.com/owner/repo"


@pytest.mark.parametrize("content, size", [("SGk=", 2), ("", 0)])
@patch.object(Requests, "get")
async def test_read_inline_file(get: AsyncMock, content: str, size: int):
    file = dict(type="file", encoding="base64", content=content, size=size)
    get.return_value = Mock(json=lambda: file)

    result = await GithubReadFileBlock.read_file(TEST_CREDENTIALS, REPO, "a", "main")

    assert result == (content, size)
    get.assert_awaited_once()


@pytest.mark.parametrize("content", ["SGk=", ""])
@patch.object(Requests, "get")
async def test_read_file_by_blob_sha(get: AsyncMock, content: str):
    metadata = dict(type="file", encoding="none", content="", size=2, sha="abc")
    blob = dict(encoding="base64", content=content, size=2)
    get.side_effect = [Mock(json=lambda: metadata), Mock(json=lambda: blob)]

    read = GithubReadFileBlock.read_file(TEST_CREDENTIALS, REPO, "a", "main")
    if content:
        assert await read == (content, 2)
    else:
        with pytest.raises(ValueError, match="non-empty file"):
            await read

    assert get.await_count == 2
    get.assert_awaited_with(f"{REPO}/git/blobs/abc")
