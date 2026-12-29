import asyncio
import socket
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import requests
import tiktoken
import tiktoken.load
import tiktoken.registry

from backend.api.features.search import embeddings
from backend.data.llm_registry.llm_models import LLMModel
from backend.util import prompt, tokenizer
from backend.util.tokenizer_download_guard import TokenizerDownloadGuard

# Far above what anything here takes, so a hang fails its test.
HANG_LIMIT = 60


@pytest.fixture
def cold_tokenizer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No encoding loaded yet and no file for one, as in a new process on a
    machine without the files; the folder a download goes to."""
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    embeddings._get_encoder.cache_clear()
    return tmp_path


def test_the_images_carry_every_encoding_the_backend_uses() -> None:
    used = {
        tiktoken.encoding_name_for_model(
            prompt._normalize_model_for_tokenizer(model.value)
        )
        for model in LLMModel
    }
    used.add(embeddings._get_encoder().name)

    assert used == set(tokenizer.ENCODINGS)


async def _compress() -> object:
    return await prompt.compress_context([{"role": "user", "content": "Hello"}])


async def _load_for_a_model() -> object:
    return await prompt.load_tokenizer("claude-sonnet-4-6")


async def _embed() -> object:
    return await embeddings.generate_embedding("Hello")


@pytest.mark.parametrize("first_use", [_compress, _load_for_a_model, _embed])
async def test_a_first_use_that_downloads_leaves_the_event_loop_free(
    first_use: Callable[[], Awaitable[object]],
    monkeypatch: pytest.MonkeyPatch,
    cold_tokenizer: Path,
) -> None:
    downloading, answered = threading.Event(), threading.Event()

    def download(_url: str) -> bytes:
        downloading.set()
        if not answered.wait(HANG_LIMIT):
            raise AssertionError("the event loop was held until the download ended")
        return b"not the file"

    monkeypatch.setattr(tiktoken.load, "read_file", download)
    client = MagicMock(embeddings=MagicMock(create=AsyncMock()))
    monkeypatch.setattr(embeddings, "get_embedding_client", lambda: client)

    use = asyncio.create_task(first_use())
    assert await asyncio.to_thread(downloading.wait, HANG_LIMIT)
    # Reached only if the loop runs while the download is still going.
    answered.set()

    with pytest.raises(ValueError, match="Hash mismatch"):
        await asyncio.wait_for(use, HANG_LIMIT)
    client.embeddings.create.assert_not_awaited()


def test_a_server_that_never_answers_does_not_hold_a_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tokenizer, "DOWNLOAD_TIMEOUT", (HANG_LIMIT, 0.2))
    raised: list[BaseException] = []

    def download(url: str) -> None:
        try:
            tokenizer.read_file(url)
        except requests.RequestException as error:
            raised.append(error)

    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/o200k_base.tiktoken"
        # A daemon thread, so a download that does hang can't hold the run.
        thread = threading.Thread(target=download, args=(url,), daemon=True)
        thread.start()
        thread.join(HANG_LIMIT)

    assert [type(error) for error in raised] == [requests.ReadTimeout]


def test_a_file_already_there_is_read_without_a_download(tmp_path: Path) -> None:
    file = tmp_path / "ranks"
    file.write_bytes(b"ranks")

    assert tokenizer.read_file(str(file)) == b"ranks"


def test_a_build_stops_on_a_file_that_is_not_the_released_one(
    monkeypatch: pytest.MonkeyPatch, cold_tokenizer: Path
) -> None:
    monkeypatch.setattr(tiktoken.load, "read_file", lambda _url: b"not the file")

    with pytest.raises(ValueError, match="Hash mismatch"):
        tokenizer.main()

    assert list(cold_tokenizer.iterdir()) == []


def test_a_build_stops_when_the_files_cannot_be_had(
    monkeypatch: pytest.MonkeyPatch, cold_tokenizer: Path
) -> None:
    offline = MagicMock(side_effect=requests.ConnectionError("offline"))
    monkeypatch.setattr(tiktoken.load, "read_file", offline)
    monkeypatch.setattr(tokenizer, "sleep", lambda _seconds: None)

    with pytest.raises(requests.ConnectionError):
        tokenizer.main()

    assert offline.call_count == 3


def test_a_build_has_to_say_where_the_files_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)

    with pytest.raises(SystemExit, match="TIKTOKEN_CACHE_DIR"):
        tokenizer.main()


def test_the_guard_names_a_download_the_code_under_test_handled(
    monkeypatch: pytest.MonkeyPatch, cold_tokenizer: Path
) -> None:
    guard = TokenizerDownloadGuard()
    monkeypatch.setattr(tiktoken.load, "read_file", guard.read_file)
    guard.start()

    with pytest.raises(requests.ConnectionError):
        tiktoken.get_encoding("o200k_base")

    [refused] = guard.stop()
    assert refused.endswith("/o200k_base.tiktoken")
    assert guard.stop() == []
