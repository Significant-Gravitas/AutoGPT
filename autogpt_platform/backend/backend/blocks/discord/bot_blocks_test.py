"""Regression tests for #15301 (send hangs when channel.send raises) and
#15302 (empty content reported as 'Message sent'), and for how much of a text
attachment ReadDiscordMessagesBlock adds to the message."""

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from aiohttp import web
from pydantic import SecretStr

from backend.api.features.store.exceptions import VirusDetectedError
from backend.blocks.discord.bot_blocks import (
    MAX_TEXT_ATTACHMENT_BYTES,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    CreateDiscordThreadBlock,
    DiscordChannelInfoBlock,
    DiscordUserInfoBlock,
    ReadDiscordMessagesBlock,
    ReplyToDiscordMessageBlock,
    SendDiscordDMBlock,
    SendDiscordEmbedBlock,
    SendDiscordFileBlock,
    SendDiscordMessageBlock,
    ThreadArchiveDuration,
)
from backend.data.execution import ExecutionContext
from backend.util.filename import MAX_FILENAME_LENGTH
from backend.util.request import Requests
from backend.util.type import MediaFileType


class _FakeClient:
    """Mimics discord.Client: start() dispatches on_ready as a task whose
    exceptions are only logged, then runs until close() is called."""

    instances: list["_FakeClient"] = []

    def __init__(self, *, channel, **kwargs):
        self._channel = channel
        self._on_ready = None
        self._closed = asyncio.Event()
        self.close = AsyncMock(side_effect=self._closed.set)
        self.user = "bot"
        self.guilds = []
        _FakeClient.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        # Like discord.py: exiting closes the client unless a handler already did.
        if not self._closed.is_set():
            await self.close()

    def event(self, fn):
        self._on_ready = fn
        return fn

    def get_channel(self, _channel_id):
        return self._channel

    async def start(self, _token):
        assert self._on_ready is not None
        task = asyncio.create_task(self._on_ready())
        await asyncio.wait([task])
        # Like discord.py: a handler exception goes to on_error, not here.
        if not task.cancelled():
            task.exception()
        # Real clients run until closed; bound it so a hang fails the test.
        await asyncio.wait_for(self._closed.wait(), timeout=2)


def _patch_client(mocker, channel):
    _FakeClient.instances.clear()
    mocker.patch(
        "backend.blocks.discord.bot_blocks.discord.Client",
        side_effect=lambda **kw: _FakeClient(channel=channel, **kw),
    )


async def _run(block, content: str):
    input_data = block.Input(
        channel_name="987654321098765432",
        message_content=content,
        credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
    )
    return [out async for out in block.run(input_data, credentials=TEST_CREDENTIALS)]


@pytest.mark.asyncio
async def test_send_returns_error_and_closes_when_send_is_forbidden(mocker):
    channel = MagicMock()
    channel.id = 987654321098765432
    channel.send = AsyncMock(
        side_effect=discord.Forbidden(
            MagicMock(status=403, reason="Forbidden"), "Missing Permissions"
        )
    )
    _patch_client(mocker, channel)

    out = await _run(SendDiscordMessageBlock(), "hello")

    status = dict(out)["status"]
    assert status.startswith("Error")
    assert "Missing Permissions" in status
    _FakeClient.instances[0].close.assert_awaited()


@pytest.mark.asyncio
async def test_send_success_reports_message_id(mocker):
    channel = MagicMock()
    channel.id = 987654321098765432
    channel.send = AsyncMock(return_value=MagicMock(id=123456789012345678))
    _patch_client(mocker, channel)

    out = await _run(SendDiscordMessageBlock(), "hello")

    assert out == [
        ("status", "Message sent"),
        ("message_id", "123456789012345678"),
        ("channel_id", "987654321098765432"),
    ]
    _FakeClient.instances[0].close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["", "   \n\t"])
async def test_send_rejects_empty_content_without_logging_in(mocker, content):
    client_cls = mocker.patch("backend.blocks.discord.bot_blocks.discord.Client")

    with pytest.raises(ValueError, match="Message content is empty"):
        await _run(SendDiscordMessageBlock(), content)

    client_cls.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,expected_chunks",
    [
        ("x" * 2000 + "\n", ["x" * 2000]),
        ("x" * 4000 + "\n\n", ["x" * 2000, "x" * 2000]),
    ],
    ids=["2000-plus-newline", "4000-plus-two-newlines"],
)
async def test_send_skips_trailing_whitespace_only_chunks(
    mocker, content: str, expected_chunks: list[str]
):
    """Regression test for #16820: whitespace-only slices past a 2000-char boundary
    must not be sent to Discord."""
    channel = MagicMock()
    channel.id = 987654321098765432
    sent_chunks: list[str] = []

    async def fake_send(chunk: str):
        sent_chunks.append(chunk)
        return MagicMock(id=100 + len(sent_chunks))

    channel.send = AsyncMock(side_effect=fake_send)
    _patch_client(mocker, channel)

    out = dict(await _run(SendDiscordMessageBlock(), content))

    assert out["status"] == "Message sent"
    assert out["message_id"] == str(100 + len(expected_chunks))
    assert out["channel_id"] == "987654321098765432"
    assert sent_chunks == expected_chunks
    _FakeClient.instances[0].close.assert_awaited_once()


@pytest.mark.asyncio
async def test_partial_send_reports_the_chunks_already_delivered(mocker):
    channel = MagicMock()
    channel.id = 987654321098765432
    channel.send = AsyncMock(
        side_effect=[
            MagicMock(id=111),
            discord.HTTPException(MagicMock(status=500, reason="Server Error"), "boom"),
        ]
    )
    _patch_client(mocker, channel)

    out = dict(await _run(SendDiscordMessageBlock(), "x" * 2500))

    assert out["status"].startswith("Error sending message")
    assert "earlier chunks were already sent" in out["status"]
    assert out["message_id"] == "111"
    assert out["channel_id"] == "987654321098765432"
    assert channel.send.await_count == 2
    _FakeClient.instances[0].close.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_later_chunk_still_closes_the_client(mocker):
    channel = MagicMock()
    channel.id = 987654321098765432
    channel.send = AsyncMock(side_effect=[MagicMock(id=111), asyncio.CancelledError()])
    _patch_client(mocker, channel)
    block = SendDiscordMessageBlock()

    result = await block.send_message(
        token="t",
        channel_name="987654321098765432",
        server_name=None,
        message_content="x" * 2500,
    )

    _FakeClient.instances[0].close.assert_awaited_once()
    assert result["message_id"] == "111"
    assert "earlier chunks were already sent" in result["status"]


class _FakeReadClient:
    """Mimics discord.Client once logged in: start() delivers one message to
    the on_message handler."""

    def __init__(self, *, message, **kwargs):
        self._message = message
        self._handlers = {}
        self.user = "bot"
        self.close = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        # Like discord.py: exiting closes the client unless a handler already did.
        if not self.close.await_count:
            await self.close()

    def event(self, fn):
        self._handlers[fn.__name__] = fn
        return fn

    async def start(self, _token):
        await self._handlers["on_message"](self._message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [b"the notes", b"a" * MAX_TEXT_ATTACHMENT_BYTES],
    ids=["short", "at-the-cap"],
)
async def test_read_adds_a_text_attachment_within_the_cap_whole(mocker, body: bytes):
    async def serve(_request: web.Request) -> web.Response:
        return web.Response(body=body, content_type="text/plain", charset="utf-8")

    content = await _read_message_with_attachment(mocker, serve)

    assert content == _with_file(body.decode())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured_limit",
    [None, MAX_TEXT_ATTACHMENT_BYTES],
    ids=["default-file-size-limit", "file-size-limit-at-the-cap"],
)
async def test_read_cuts_a_longer_text_attachment_at_the_cap(
    mocker, configured_limit: int | None
):
    async def serve_long_file(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(
            headers={"Content-Type": "text/plain; charset=utf-8"}
        )
        await response.prepare(request)
        await response.write(b"a" * MAX_TEXT_ATTACHMENT_BYTES)
        try:
            while True:
                await response.write(b"b" * 65536)
        except ConnectionResetError:
            return response

    content = await _read_message_with_attachment(
        mocker, serve_long_file, configured_limit
    )

    assert content == _with_file(
        "a" * MAX_TEXT_ATTACHMENT_BYTES
        + f"\n[File truncated to its first {MAX_TEXT_ATTACHMENT_BYTES} bytes.]"
    )


def _with_file(file_content: str) -> str:
    return f"see the file\n\nFile from user: notes.txt\nContent: {file_content}"


async def _read_message_with_attachment(
    mocker, handler, configured_limit: int | None = None
) -> str:
    """Runs the block on one message whose notes.txt is served by ``handler``,
    through the real HTTP client, and returns its message_content.

    ``configured_limit`` stands in for a ``max_file_size_mb`` setting, which a
    limit the block passes itself overrides."""
    app = web.Application()
    app.router.add_get("/notes.txt", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]

    message = SimpleNamespace(
        content="see the file",
        id=1,
        channel=SimpleNamespace(id=2, name="general"),
        author=SimpleNamespace(id=3, name="member"),
        attachments=[
            SimpleNamespace(
                filename="notes.txt", url=f"http://127.0.0.1:{port}/notes.txt"
            )
        ],
    )
    mocker.patch(
        "backend.blocks.discord.bot_blocks.discord.Client",
        side_effect=lambda **kw: _FakeReadClient(message=message, **kw),
    )
    # Only the loopback host is let through; the read itself is the real one.
    configured = (
        {} if configured_limit is None else {"max_response_bytes": configured_limit}
    )
    mocker.patch(
        "backend.blocks.discord.bot_blocks.Requests",
        side_effect=lambda **kw: Requests(
            trusted_origins=["127.0.0.1"], **(configured | kw)
        ),
    )

    block = ReadDiscordMessagesBlock()
    input_data = block.Input.model_validate({"credentials": TEST_CREDENTIALS_INPUT})
    try:
        async with asyncio.timeout(60):
            outputs = [
                output
                async for output in block.run(input_data, credentials=TEST_CREDENTIALS)
            ]
    finally:
        await runner.cleanup()
    return dict(outputs)["message_content"]


async def _attach(mocker, file: str, filename: str = "", scan=None):
    """Send *file* and return the block's result, the scan and the channel."""
    channel = MagicMock()
    channel.send = AsyncMock(return_value=SimpleNamespace(id=99))
    _patch_client(mocker, channel)
    scan = mocker.patch(
        "backend.blocks.discord.bot_blocks.scan_content_safe", scan or AsyncMock()
    )
    result = await SendDiscordFileBlock().send_file(
        token="tok",
        channel_identifier="123",
        server_name=None,
        file=MediaFileType(file),
        filename=filename,
        message_content="",
        execution_context=ExecutionContext(user_id="u1", graph_exec_id="g1"),
    )
    _FakeClient.instances[-1].close.assert_awaited()
    return result, scan, channel.send


def _patch_download(mocker, content: bytes):
    mocker.patch(
        "backend.blocks.discord.bot_blocks.Requests",
        return_value=MagicMock(
            get=AsyncMock(return_value=SimpleNamespace(content=content))
        ),
    )


_DATA_URI = "data:text/plain;charset=utf-8;base64,SGVsbG8="
_LINK = "https://example.com/report.csv"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file, filename, scanned_as",
    [
        (_DATA_URI, "", "file.txt"),
        (_LINK, "", "report.csv"),
        # The name goes into the scanner's log lines.
        (_DATA_URI, "a\nb.txt", "a_b.txt"),
    ],
)
async def test_an_attachment_is_scanned_and_sent(
    mocker, file: str, filename: str, scanned_as: str
):
    _patch_download(mocker, b"Hello")

    result, scan, send = await _attach(mocker, file, filename)

    assert result["status"] == "File sent successfully"
    scan.assert_awaited_once_with(b"Hello", filename=scanned_as)
    assert send.await_args.kwargs["file"].filename == scanned_as


@pytest.mark.asyncio
@pytest.mark.parametrize("file", [_DATA_URI, _LINK], ids=["data-uri", "link"])
async def test_an_attachment_the_scan_refuses_is_not_sent(mocker, file: str):
    _patch_download(mocker, b"Hello")
    refuses = AsyncMock(side_effect=VirusDetectedError("Eicar"))

    result, _, send = await _attach(mocker, file, scan=refuses)

    assert result["status"].startswith("Error sending file: ")
    assert "message_id" not in result
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("file", [_DATA_URI, _LINK], ids=["data-uri", "link"])
async def test_an_attachment_over_the_size_limit_is_not_sent(mocker, file: str):
    _patch_download(mocker, b"Hello")
    mocker.patch("backend.blocks.discord.bot_blocks.MAX_FILE_SIZE_BYTES", 4)

    result, scan, send = await _attach(mocker, file)

    assert "File too large" in result["status"]
    scan.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_data_uri_over_the_size_limit_is_refused_before_it_is_decoded(mocker):
    mocker.patch("backend.blocks.discord.bot_blocks.MAX_FILE_SIZE_BYTES", 100)
    decode = mocker.patch("backend.util.file.unquote_to_bytes")

    result, _, send = await _attach(mocker, "data:text/plain," + "x" * 1_000)

    assert "File too large" in result["status"]
    decode.assert_not_called()
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "link",
    [
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/secret",
        "http://10.0.0.1/secret",
    ],
)
async def test_a_link_to_an_internal_address_is_refused(mocker, link: str):
    connect = mocker.patch("backend.util.request.aiohttp.ClientSession")

    result, _, send = await _attach(mocker, link)

    # An IPv6 literal is refused as a host name, before its address is looked at.
    assert re.search("blocked or private IP|unsupported characters", result["status"])
    connect.assert_not_called()
    send.assert_not_awaited()


_TOKEN = "refused-token"

# Every discord.Client the module creates, reached through the method that starts it.
_LOGINS = [
    pytest.param(
        lambda: ReadDiscordMessagesBlock().run_bot(SecretStr(_TOKEN)), id="read"
    ),
    pytest.param(
        lambda: SendDiscordMessageBlock().send_message(_TOKEN, "1", None, "hi"),
        id="send_message",
    ),
    pytest.param(lambda: SendDiscordDMBlock().send_dm(_TOKEN, "1", "hi"), id="dm"),
    pytest.param(
        lambda: SendDiscordEmbedBlock().send_embed(_TOKEN, "1", None, {}), id="embed"
    ),
    pytest.param(
        lambda: SendDiscordFileBlock().send_file(
            _TOKEN, "1", None, MediaFileType("a.txt"), "a.txt", "", ExecutionContext()
        ),
        id="file",
    ),
    pytest.param(
        lambda: ReplyToDiscordMessageBlock().send_reply(_TOKEN, "1", "2", "hi", False),
        id="reply",
    ),
    pytest.param(
        lambda: DiscordUserInfoBlock().get_user_info(_TOKEN, "1"), id="user_info"
    ),
    pytest.param(
        lambda: DiscordChannelInfoBlock().get_channel_info(_TOKEN, "1", None),
        id="channel_info",
    ),
    pytest.param(
        lambda: CreateDiscordThreadBlock().create_thread(
            _TOKEN, "1", None, "t", False, ThreadArchiveDuration.ONE_HOUR, "hi"
        ),
        id="thread",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("login", _LOGINS)
async def test_a_refused_token_closes_the_client(mocker, login):
    # discord.py opens its aiohttp session before the login request, and
    # LoginFailure leaves it open unless the caller closes the client.
    real_client = discord.Client
    clients: list[discord.Client] = []

    def record(**kwargs):
        clients.append(real_client(**kwargs))
        return clients[-1]

    mocker.patch("backend.blocks.discord.bot_blocks.discord.Client", side_effect=record)
    request = mocker.patch.object(
        discord.http.HTTPClient,
        "request",
        side_effect=discord.HTTPException(
            MagicMock(status=401, reason="Unauthorized"), "401: Unauthorized"
        ),
    )

    try:
        with pytest.raises(discord.LoginFailure):
            await login()

        request.assert_awaited_once()
        assert len(clients) == 1
        assert clients[0].is_closed()
    finally:
        for client in clients:
            await client.close()


async def _send_file(mocker, filename: str) -> tuple[dict, str, discord.File]:
    """The block's result, the name discord.File() got and the file sent."""
    channel = MagicMock()
    channel.id = 987654321098765432
    channel.send = AsyncMock(return_value=MagicMock(id=123456789012345678))
    _patch_client(mocker, channel)
    mocker.patch("backend.blocks.discord.bot_blocks.scan_content_safe", AsyncMock())
    file_cls = mocker.patch(
        "backend.blocks.discord.bot_blocks.discord.File", wraps=discord.File
    )

    result = await SendDiscordFileBlock().send_file(
        token="t",
        channel_identifier="987654321098765432",
        server_name=None,
        file=MediaFileType("data:text/plain;base64,dGVzdA=="),
        filename=filename,
        message_content="",
        execution_context=MagicMock(),
    )

    return (
        result,
        file_cls.call_args.kwargs["filename"],
        channel.send.await_args.kwargs["file"],
    )


@pytest.mark.asyncio
async def test_send_file_bounds_the_name_it_gives_discord(mocker):
    # Discord file names are kept short.
    result, given, sent = await _send_file(mocker, "SPOILER_" * 10_000 + "report.pdf")

    assert result["status"] == "File sent successfully"
    assert len(given) <= MAX_FILENAME_LENGTH
    assert sent.filename.endswith(".pdf")
    assert sent.spoiler is True


@pytest.mark.asyncio
async def test_send_file_keeps_an_ordinary_name_and_its_spoiler_mark(mocker):
    result, given, sent = await _send_file(mocker, "SPOILER_report.pdf")

    assert result["status"] == "File sent successfully"
    assert given == sent.filename == "SPOILER_report.pdf"
    assert sent.spoiler is True
