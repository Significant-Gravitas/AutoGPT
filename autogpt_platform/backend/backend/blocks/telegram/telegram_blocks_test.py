"""Telegram block tests that mock only HTTP and storage, so the real API helpers run."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.telegram._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.telegram.blocks import (
    DeleteTelegramMessageBlock,
    EditTelegramMessageBlock,
    SendTelegramAudioBlock,
    SendTelegramDocumentBlock,
    SendTelegramPhotoBlock,
    SendTelegramVideoBlock,
    SendTelegramVoiceBlock,
)
from backend.data.execution import ExecutionContext
from backend.util.request import Requests

_BLOCKS_MODULE = "backend.blocks.telegram.blocks"
_SENT = {"ok": True, "result": {"message_id": 42, "chat": {"id": 1}, "date": 0}}
_SET = {
    "caption": "Look",
    "title": "Song",
    "performer": "Band",
    "parse_mode": "HTML",
    "duration": 30,
    "reply_to_message_id": 7,
}
# Falsy values every optional media field must leave out of the request
_UNSET = {
    "caption": "",
    "title": "",
    "performer": "",
    "parse_mode": "none",
    "duration": 0,
    "reply_to_message_id": 0,
}
# Block, media field, Bot API method, MIME for a nameless file, status, and its
# optional fields in the order Telegram receives them
_MEDIA_BLOCKS = [
    (
        SendTelegramPhotoBlock,
        "photo",
        "sendPhoto",
        "image/jpeg",
        "Photo sent",
        ("caption", "parse_mode", "reply_to_message_id"),
    ),
    (
        SendTelegramVoiceBlock,
        "voice",
        "sendVoice",
        "audio/ogg",
        "Voice sent",
        ("caption", "duration", "reply_to_message_id"),
    ),
    (
        SendTelegramAudioBlock,
        "audio",
        "sendAudio",
        "audio/mpeg",
        "Audio sent",
        ("caption", "title", "performer", "duration", "reply_to_message_id"),
    ),
    (
        SendTelegramDocumentBlock,
        "document",
        "sendDocument",
        "application/octet-stream",
        "Document sent",
        ("caption", "parse_mode", "reply_to_message_id"),
    ),
    (
        SendTelegramVideoBlock,
        "video",
        "sendVideo",
        "video/mp4",
        "Video sent",
        ("caption", "parse_mode", "duration", "reply_to_message_id"),
    ),
]
_each_media_block = pytest.mark.parametrize(
    "block_cls, field, method, mime, status, options",
    _MEDIA_BLOCKS,
    ids=[row[1] for row in _MEDIA_BLOCKS],
)
_with_options = pytest.mark.parametrize("full", [False, True], ids=["unset", "set"])


def _http_200(payload: dict[str, Any]) -> AsyncMock:
    response = MagicMock()
    response.status = 200
    response.json.return_value = payload
    return AsyncMock(return_value=response)


async def _run(block, inputs: dict[str, Any], payload: dict[str, Any], **kwargs):
    request = _http_200(payload)
    with patch.object(Requests, "request", request):
        outputs = [
            o
            async for o in block.run(
                block.input_schema(**inputs, credentials=TEST_CREDENTIALS_INPUT),
                credentials=TEST_CREDENTIALS,
                **kwargs,
            )
        ]
    return outputs, request


async def test_delete_message_true_result_succeeds():
    outputs, request = await _run(
        DeleteTelegramMessageBlock(),
        {"chat_id": 12345678, "message_id": 42},
        {"ok": True, "result": True},
    )
    assert outputs == [("status", "Message deleted")]
    assert request.await_args.args[1].endswith("/deleteMessage")
    assert request.await_args.kwargs["json"] == {"chat_id": 12345678, "message_id": 42}


async def test_delete_message_error_reply_fails():
    with pytest.raises(ValueError, match="message to delete not found"):
        await _run(
            DeleteTelegramMessageBlock(),
            {"chat_id": 12345678, "message_id": 42},
            {
                "ok": False,
                "error_code": 400,
                "description": "message to delete not found",
            },
        )


async def test_delete_message_unconfirmed_result_fails():
    with pytest.raises(ValueError, match="did not confirm"):
        await _run(
            DeleteTelegramMessageBlock(),
            {"chat_id": 12345678, "message_id": 42},
            {"ok": True, "result": False},
        )


async def test_edit_message_parses_message_result():
    message = {"message_id": 42, "chat": {"id": 12345678}, "date": 0, "text": "new"}
    outputs, _ = await _run(
        EditTelegramMessageBlock(),
        {"chat_id": 12345678, "message_id": 42, "text": "new"},
        {"ok": True, "result": message},
    )
    assert ("message_id", 42) in outputs


@_with_options
@_each_media_block
async def test_media_block_sends_a_url_as_json(
    block_cls, field, method, mime, status, options, full
):
    url = "http://example.com/media" if full else "https://example.com/media"
    outputs, request = await _run(
        block_cls(),
        _media_inputs(block_cls, field, url, options, full),
        _SENT,
        execution_context=ExecutionContext(graph_exec_id="exec-1"),
    )

    assert outputs == [("message_id", 42), ("status", status)]
    assert request.await_args.args[1].endswith(f"/{method}")
    assert request.await_args.kwargs.keys() == {"json"}
    expected = [("chat_id", 12345678), (field, url)]
    expected += [(name, _SET[name]) for name in options] if full else []
    assert list(request.await_args.kwargs["json"].items()) == expected


@_with_options
@_each_media_block
async def test_media_block_uploads_any_other_input_as_a_form(
    block_cls, field, method, mime, status, options, full, tmp_path
):
    upload = tmp_path / ("upload.txt" if full else "upload")
    upload.write_bytes(b"media bytes")
    context = ExecutionContext(graph_exec_id="exec-1")
    store = AsyncMock(return_value="run/upload")
    exec_path = MagicMock(return_value=str(upload))
    with (
        patch(f"{_BLOCKS_MODULE}.store_media_file", store),
        patch(f"{_BLOCKS_MODULE}.get_exec_file_path", exec_path),
    ):
        outputs, request = await _run(
            block_cls(),
            _media_inputs(block_cls, field, "workspace://upload-id", options, full),
            _SENT,
            execution_context=context,
        )

    assert outputs == [("message_id", 42), ("status", status)]
    store.assert_awaited_once_with(
        file="workspace://upload-id",
        execution_context=context,
        return_format="for_local_processing",
    )
    exec_path.assert_called_once_with("exec-1", "run/upload")
    assert request.await_args.args[1].endswith(f"/{method}")
    assert request.await_args.kwargs.keys() == {"files", "data"}
    expected = [("chat_id", "12345678")]
    expected += [(name, str(_SET[name])) for name in options] if full else []
    assert list(request.await_args.kwargs["data"].items()) == expected
    [(file_field, (filename, body, content_type))] = request.await_args.kwargs["files"]
    display_name = full and block_cls is SendTelegramDocumentBlock
    assert (file_field, filename, body.getvalue(), content_type) == (
        field,
        "report.pdf" if display_name else upload.name,
        b"media bytes",
        "text/plain" if full else mime,
    )


@_each_media_block
async def test_media_block_wraps_a_telegram_error(
    block_cls, field, method, mime, status, options
):
    refused = {"ok": False, "error_code": 400, "description": "Bad Request: no file"}
    with pytest.raises(
        ValueError, match=f"^Failed to send {field}: Bad Request: no file$"
    ):
        await _run(
            block_cls(),
            {"chat_id": 12345678, field: "https://example.com/media"},
            refused,
            execution_context=ExecutionContext(graph_exec_id="exec-1"),
        )


def _media_inputs(block_cls, field: str, media: str, options: tuple, full: bool):
    inputs = {"chat_id": 12345678, field: media}
    inputs |= {name: (_SET if full else _UNSET)[name] for name in options}
    if full and block_cls is SendTelegramDocumentBlock:
        inputs["filename"] = "report.pdf"
    return inputs
