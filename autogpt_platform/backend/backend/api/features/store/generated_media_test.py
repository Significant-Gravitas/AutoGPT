import asyncio
import io
import json
from collections import Counter
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from PIL import Image
from replicate.helpers import FileOutput

from backend.api.features.library import db as library_db
from backend.api.features.store import image_gen, local_media, media, routes
from backend.data.graph import GraphBaseMeta
from backend.util.request import ResponseTooLargeError
from backend.util.settings import Settings


def _org(user_id: str) -> str:
    return f"personal-org-{user_id}"


def _ctx(user_id: str) -> RequestContext:
    """The caller in their own personal workspace."""
    return RequestContext(
        user_id=user_id,
        org_id=_org(user_id),
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest.fixture(autouse=True)
def live_workspace(monkeypatch):
    """The caller's workspace stays live through every write these tests make."""

    @asynccontextmanager
    async def lease(user_id, organization_id, team_id, access):
        yield True

    monkeypatch.setattr(routes, "live_resource_lease", lease)
    monkeypatch.setattr(library_db, "live_resource_lease", lease)


@pytest.fixture
def generated_media_io(monkeypatch, tmp_path):
    settings = Settings()
    monkeypatch.setattr(settings.config, "use_agent_image_generation_v2", True)
    monkeypatch.setattr(settings.config, "media_gcs_bucket_name", "")
    monkeypatch.setattr(settings.config, "public_site_media_bucket", "")
    monkeypatch.setattr(settings.config, "private_user_data_bucket", "")
    monkeypatch.setattr(
        settings.config, "workspace_storage_dir", str(tmp_path / "workspaces")
    )
    monkeypatch.setattr(settings.config, "platform_base_url", "")
    monkeypatch.setattr(image_gen, "settings", settings)
    monkeypatch.setattr(settings.secrets, "replicate_api_key", "test-key")
    monkeypatch.setattr(media, "Settings", lambda: settings)
    monkeypatch.setattr(local_media, "Settings", lambda: settings)

    counters = Counter()

    async def incr_with_ttl(redis, key, ttl_seconds):
        assert ttl_seconds == 24 * 60 * 60
        counters[key] += 1
        return counters[key]

    monkeypatch.setattr(image_gen, "get_redis_async", AsyncMock())
    monkeypatch.setattr(image_gen, "incr_with_ttl", incr_with_ttl)

    objects = {}

    async def upload(bucket, path, content, *, content_type):
        objects[path] = (content, content_type)

    async def metadata(bucket, path):
        if path not in objects:
            raise FileNotFoundError(path)
        return {"contentType": objects[path][1]}

    storage = AsyncMock()
    storage.__aenter__.return_value = storage
    storage.upload.side_effect = upload
    storage.download_metadata.side_effect = metadata
    monkeypatch.setattr(media.async_storage, "Storage", Mock(return_value=storage))
    scanner = AsyncMock()
    monkeypatch.setattr(media, "scan_content_safe", scanner)
    return settings, objects, scanner


@pytest.fixture
def graph_and_library_update(monkeypatch):
    graph = GraphBaseMeta(id="graph-1", name="Agent", description="An agent")
    monkeypatch.setattr(
        routes.backend.data.graph, "get_graph", AsyncMock(return_value=graph)
    )
    update = AsyncMock(return_value=1)
    monkeypatch.setattr(
        library_db.prisma.models.LibraryAgent,
        "prisma",
        Mock(
            return_value=Mock(
                find_first=AsyncMock(return_value=Mock()), update_many=update
            )
        ),
    )
    return graph, update


def deadlines_that_never_pass_alone(monkeypatch) -> list[asyncio.Timeout]:
    """Thumbnail deadlines with no real-time limit; a test passes one by hand."""
    deadlines = []

    def deadline():
        deadlines.append(asyncio.timeout(None))
        return deadlines[-1]

    monkeypatch.setattr(image_gen, "_thumbnail_deadline", deadline)
    return deadlines


def pass_deadline(deadlines: list[asyncio.Timeout]) -> None:
    deadlines[-1].reschedule(asyncio.get_running_loop().time())


PICTURE_URL = "https://outputs.example-storage.com/p1/out.png"


class FakeReplicate:
    """Replicate's HTTP API as it answers for official models: no version."""

    def __init__(self, picture=b"", status="succeeded", output=(PICTURE_URL,)):
        self.picture = picture
        self.status = status
        self.output = list(output) if isinstance(output, tuple) else output
        self.stuck = False
        self.cancel_fails = False
        self.create_body: bytes | None = None
        self.create_status = 201
        self.poll_drops = 0
        self.cancel_errors: list[int] = []
        self.poll_errors: list[int] = []
        self.always_unavailable = False
        self.failed_polls = 0
        self.download_error: Exception | None = None
        self.creates: list[tuple[str, dict]] = []
        self.cancels = 0
        self.downloads: list[str] = []
        self.polls = 0
        self.deadlines: list[asyncio.Timeout] = []
        self.transport = httpx.MockTransport(self.answer)
        self.transport.aclose = AsyncMock()

    def prediction(self, status, **fields):
        return {"id": "p1", "version": None, "status": status, "error": None, **fields}

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        assert request.url.host == "api.replicate.com"
        assert request.headers["Authorization"] == "Bearer test-key"
        if path.startswith("/v1/models/") and path.endswith("/predictions"):
            model = path.removeprefix("/v1/models/").removesuffix("/predictions")
            self.creates.append((model, json.loads(request.content)["input"]))
            if self.create_body is not None:
                return httpx.Response(201, content=self.create_body)
            if self.create_status != 201:
                return httpx.Response(self.create_status, headers={"Retry-After": "0"})
            return httpx.Response(201, json=self.prediction("starting"))
        if path == "/v1/predictions/p1":
            if self.always_unavailable or self.poll_errors:
                self.failed_polls += 1
                status = 503 if self.always_unavailable else self.poll_errors.pop(0)
                return httpx.Response(status, headers={"Retry-After": "0"})
            if self.poll_drops:
                self.poll_drops -= 1
                raise httpx.RemoteProtocolError("Server disconnected")
            self.polls += 1
            if self.stuck and self.polls == 3:
                pass_deadline(self.deadlines)
            if self.stuck or self.polls < 2:
                return httpx.Response(200, json=self.prediction("processing"))
            error = "out of memory" if self.status == "failed" else None
            prediction = self.prediction(self.status, output=self.output, error=error)
            return httpx.Response(200, json=prediction)
        if path == "/v1/predictions/p1/cancel":
            self.cancels += 1
            if self.cancel_fails:
                raise httpx.ConnectError("Replicate is down")
            if self.cancel_errors:
                status = self.cancel_errors.pop(0)
                return httpx.Response(status, headers={"Retry-After": "0"})
            return httpx.Response(200, json=self.prediction("canceled"))
        return httpx.Response(404)

    async def download(self, url: str) -> httpx.Response:
        self.downloads.append(url)
        if self.download_error:
            raise self.download_error
        return httpx.Response(200, content=self.picture)


def use_fake_replicate(monkeypatch, *args, **kwargs) -> FakeReplicate:
    fake = FakeReplicate(*args, **kwargs)
    fake.deadlines = deadlines_that_never_pass_alone(monkeypatch)
    monkeypatch.setattr(image_gen, "_thumbnail_transport", lambda: fake.transport)
    monkeypatch.setattr(image_gen, "_POLL_SECONDS", 0)
    monkeypatch.setattr(image_gen, "_CANCEL_BACKOFF_SECONDS", 0)
    requests = Mock(get=AsyncMock(side_effect=fake.download))
    fake.requests_class = Mock(return_value=requests)
    monkeypatch.setattr(image_gen, "Requests", fake.requests_class)
    return fake


@pytest.fixture
def klein_response(monkeypatch, provider_format, mode):
    source = io.BytesIO()
    color = (255, 0, 0, 0) if mode == "RGBA" else "red"
    Image.new(mode, (16, 12), color).save(source, format=provider_format)
    source_bytes = source.getvalue()
    fake = use_fake_replicate(monkeypatch, source_bytes)
    v1_client = Mock()
    monkeypatch.setattr(image_gen, "ReplicateClient", Mock(return_value=v1_client))
    return source_bytes, fake, v1_client


@pytest.mark.parametrize("caller", ["marketplace", "library"])
@pytest.mark.parametrize("bucket", ["", "test-bucket"])
@pytest.mark.parametrize(
    "provider_format,mode", [("PNG", "RGB"), ("PNG", "RGBA"), ("JPEG", "RGB")]
)
async def test_generated_thumbnail_upload_and_reuse(
    generated_media_io,
    graph_and_library_update,
    klein_response,
    caller,
    bucket,
    provider_format,
    mode,
):
    settings, objects, scanner = generated_media_io
    settings.config.media_gcs_bucket_name = bucket
    graph, update = graph_and_library_update
    source_bytes, fake, _ = klein_response
    expected_path = "users/test-user/images/agent_graph-1.jpeg"
    expected_url = (
        f"https://storage.googleapis.com/{bucket}/{expected_path}"
        if bucket
        else "/api/store/media/test-user/images/agent_graph-1.jpeg"
    )
    for _ in range(2):
        if caller == "marketplace":
            result = await routes.generate_image(
                graph.id, user_id="test-user", ctx=_ctx("test-user")
            )
            assert result.image_url == expected_url
        else:
            result = await library_db.add_generated_agent_image(
                graph, "test-user", "library-agent-1", _org("test-user"), None
            )
            assert result is not None
            update.assert_awaited_with(
                where={
                    "id": "library-agent-1",
                    # The user's entry, or their team's for a workflow it owns.
                    "OR": [{"userId": "test-user"}, {"userId": None}],
                    "organizationId": _org("test-user"),
                    "teamId": None,
                    "agentGraphId": graph.id,
                    "agentGraphVersion": graph.version,
                    "isDeleted": False,
                },
                data={"imageUrl": expected_url},
            )

    [(model, model_input)] = fake.creates
    assert model == "black-forest-labs/flux-2-klein-9b"
    assert fake.cancels == 0
    assert fake.downloads == [PICTURE_URL]
    fake.requests_class.assert_called_once_with(
        max_response_bytes=10 * 1024 * 1024, retry_max_attempts=3
    )
    fake.transport.aclose.assert_awaited_once()
    assert model_input["aspect_ratio"] == "16:9"
    assert model_input["output_megapixels"] == "1"
    assert model_input["output_format"] == "jpg"
    prompt = model_input["prompt"]
    assert f"depicts a {graph.name} ({graph.description})" in prompt
    assert f'"{graph.name}"' not in prompt
    assert "bold typography" not in prompt
    assert "no text at all: no letters, words, numbers" in prompt
    if bucket:
        uploaded, content_type = objects[expected_path]
        assert content_type == "image/jpeg"
    else:
        uploaded = local_media.get_media_path(
            "test-user", "images", "agent_graph-1.jpeg"
        ).read_bytes()
    scanner.assert_awaited_once_with(uploaded, filename="agent_graph-1.jpeg")
    with Image.open(io.BytesIO(uploaded)) as thumbnail:
        assert thumbnail.format == "JPEG"
        assert thumbnail.size == (16, 12)
        if mode == "RGBA":
            assert thumbnail.getpixel((0, 0)) == (255, 255, 255)
    if provider_format == "JPEG":
        assert uploaded == source_bytes


@pytest.mark.parametrize("payload", [b"not an image", b"\x89PNG\r\n\x1a\n"])
async def test_invalid_generated_image_is_not_uploaded(
    generated_media_io, graph_and_library_update, monkeypatch, payload
):
    _, objects, scanner = generated_media_io
    graph, _ = graph_and_library_update
    use_fake_replicate(monkeypatch, payload)

    with pytest.raises(RuntimeError):
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )
    scanner.assert_not_awaited()
    assert not objects
    assert not local_media.media_root().exists()


async def test_flux_still_requests_and_preserves_jpeg(
    generated_media_io, graph_and_library_update, monkeypatch
):
    settings, _, _ = generated_media_io
    settings.config.use_agent_image_generation_v2 = False
    monkeypatch.setattr(image_gen.settings.secrets, "replicate_api_key", "test-key")
    graph, _ = graph_and_library_update
    source = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(source, format="JPEG")
    run = Mock(return_value="https://replicate.example/image.jpg")
    monkeypatch.setattr(image_gen, "ReplicateClient", Mock(return_value=Mock(run=run)))
    download = AsyncMock(return_value=httpx.Response(200, content=source.getvalue()))
    monkeypatch.setattr(image_gen, "Requests", Mock(return_value=Mock(get=download)))

    result = await image_gen.generate_agent_image(graph, "test-user")
    assert result.read() == source.getvalue()
    assert run.call_args.kwargs["input"]["output_format"] == "jpg"


@pytest.mark.parametrize("provider_format,mode", [("PNG", "RGB")])
async def test_generate_image_regenerates_when_the_existence_check_fails(
    generated_media_io,
    graph_and_library_update,
    klein_response,
    monkeypatch,
    provider_format,
    mode,
):
    settings, _, _ = generated_media_io
    settings.config.media_gcs_bucket_name = "test-bucket"
    graph, _ = graph_and_library_update
    _, fake, _ = klein_response
    monkeypatch.setattr(
        media, "check_media_exists", AsyncMock(side_effect=RuntimeError("GCS is down"))
    )

    result = await routes.generate_image(
        graph.id, user_id="test-user", ctx=_ctx("test-user")
    )

    assert len(fake.creates) == 1
    assert result.image_url.endswith("users/test-user/images/agent_graph-1.jpeg")


@pytest.mark.parametrize("use_v2", [True, False], ids=["klein", "flux-1.1-pro"])
@pytest.mark.parametrize("provider_format,mode", [("PNG", "RGB")])
async def test_generated_images_stop_at_each_users_daily_limit(
    generated_media_io,
    graph_and_library_update,
    klein_response,
    monkeypatch,
    provider_format,
    mode,
    use_v2,
):
    settings, _, _ = generated_media_io
    settings.config.use_agent_image_generation_v2 = use_v2
    _, update = graph_and_library_update
    source_bytes, fake, client = klein_response
    client.run = Mock(return_value="https://replicate.example/image.png")
    download = AsyncMock(return_value=httpx.Response(200, content=source_bytes))
    monkeypatch.setattr(image_gen, "Requests", Mock(return_value=Mock(get=download)))
    monkeypatch.setattr(image_gen, "DAILY_LIMIT", 3)

    def generations():
        return len(fake.creates) if use_v2 else client.run.call_count

    results = [
        await library_db.add_generated_agent_image(
            GraphBaseMeta(id=f"graph-{i}", name="Agent", description=""),
            "test-user",
            f"library-agent-{i}",
            _org("test-user"),
            None,
        )
        for i in range(5)
    ]

    assert [result is not None for result in results] == [True] * 3 + [False] * 2
    assert generations() == update.await_count == 3
    with pytest.raises(HTTPException) as exc_info:
        await routes.generate_image(
            "graph-4", user_id="test-user", ctx=_ctx("test-user")
        )
    assert exc_info.value.status_code == 429
    assert generations() == 3
    await routes.generate_image("graph-4", user_id="other-user", ctx=_ctx("other-user"))
    assert generations() == 4


@pytest.mark.parametrize("provider_format,mode", [("PNG", "RGB")])
async def test_no_image_is_generated_when_the_limit_cannot_be_checked(
    generated_media_io,
    graph_and_library_update,
    klein_response,
    monkeypatch,
    provider_format,
    mode,
):
    graph, update = graph_and_library_update
    _, fake, _ = klein_response
    monkeypatch.setattr(
        image_gen, "get_redis_async", AsyncMock(side_effect=ConnectionError)
    )

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1", _org("test-user"), None
    )

    assert result is None
    with pytest.raises(HTTPException) as exc_info:
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )
    assert exc_info.value.status_code == 503
    assert not fake.creates
    update.assert_not_awaited()


@pytest.mark.parametrize("use_v2", [True, False], ids=["v2", "v1"])
@pytest.mark.parametrize("provider_format,mode", [("PNG", "RGB")])
async def test_no_replicate_call_without_a_replicate_key(
    generated_media_io,
    graph_and_library_update,
    klein_response,
    monkeypatch,
    provider_format,
    mode,
    use_v2,
):
    settings, objects, _ = generated_media_io
    settings.config.use_agent_image_generation_v2 = use_v2
    monkeypatch.setattr(settings.secrets, "replicate_api_key", "")
    graph, update = graph_and_library_update
    source_bytes, fake, client = klein_response
    client.run.return_value = [
        Mock(spec=FileOutput, read=Mock(return_value=source_bytes))
    ]

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1", _org("test-user"), None
    )

    assert result is not None
    response = await routes.generate_image(
        graph.id, user_id="test-user", ctx=_ctx("test-user")
    )
    assert response.image_url
    assert not fake.creates
    client.run.assert_not_called()
    update.assert_awaited_once()
    assert not objects
    monkeypatch.setattr(settings.secrets, "replicate_api_key", "test-key")
    monkeypatch.setattr(image_gen, "DAILY_LIMIT", 1)
    await image_gen.generate_agent_image(graph, "test-user")
    assert (len(fake.creates), client.run.call_count) == ((1, 0) if use_v2 else (0, 1))


@pytest.mark.parametrize("cancel_fails", [False, True])
async def test_a_stuck_prediction_gives_up_and_is_cancelled(
    generated_media_io, graph_and_library_update, monkeypatch, cancel_fails
):
    graph, update = graph_and_library_update
    fake = use_fake_replicate(monkeypatch)
    fake.stuck = True
    fake.cancel_fails = cancel_fails

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1", _org("test-user"), None
    )

    sends = image_gen._CANCEL_ATTEMPTS if cancel_fails else 1
    assert result is None
    assert fake.cancels == sends
    fake.polls = 0
    with pytest.raises(TimeoutError):
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )
    assert fake.cancels == 2 * sends
    assert fake.transport.aclose.await_count == 2
    assert not fake.downloads
    update.assert_not_awaited()


@pytest.mark.parametrize(
    "status,output",
    [
        ("succeeded", "not a file"),
        ("succeeded", "http://example.com/out.png"),
        ("succeeded", "https://[::1/out.png"),
        ("succeeded", []),
        ("failed", None),
        ("aborted", None),
    ],
    ids=["not-a-file", "not-https", "invalid-url", "no-output", "failed", "unknown"],
)
async def test_a_prediction_without_a_picture_uploads_nothing(
    generated_media_io, graph_and_library_update, monkeypatch, status, output
):
    _, objects, scanner = generated_media_io
    graph, update = graph_and_library_update
    fake = use_fake_replicate(monkeypatch, status=status, output=output)

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1", _org("test-user"), None
    )

    assert result is None
    with pytest.raises(RuntimeError):
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )
    assert fake.cancels == 0
    assert not fake.downloads
    update.assert_not_awaited()
    scanner.assert_not_awaited()
    assert not objects


async def test_a_throttled_or_failing_poll_is_sent_again(
    generated_media_io, graph_and_library_update, monkeypatch
):
    graph, _ = graph_and_library_update
    fake = use_fake_replicate(monkeypatch, _png())
    fake.poll_errors = [429, 503, 500]

    result = await routes.generate_image(
        graph.id, user_id="test-user", ctx=_ctx("test-user")
    )

    assert result.image_url.endswith("agent_graph-1.jpeg")
    assert fake.failed_polls == 3
    assert fake.downloads == [PICTURE_URL]
    assert fake.cancels == 0


async def test_a_poll_that_keeps_failing_gives_up_and_is_cancelled(
    generated_media_io, graph_and_library_update, monkeypatch
):
    graph, update = graph_and_library_update
    fake = use_fake_replicate(monkeypatch)
    fake.always_unavailable = True

    with pytest.raises(httpx.HTTPStatusError):
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )

    assert fake.failed_polls == image_gen._RETRY_MAX_ATTEMPTS
    assert fake.cancels == 1
    assert not fake.downloads


@pytest.mark.parametrize(
    "problem", ["no-json", "download-too-large", "download-blocked"]
)
async def test_a_provider_failure_is_a_server_error_not_a_bad_request(
    generated_media_io, graph_and_library_update, monkeypatch, problem
):
    _, objects, _ = generated_media_io
    graph, _ = graph_and_library_update
    fake = use_fake_replicate(monkeypatch, _png())
    if problem == "no-json":
        fake.create_body = b"<html>Bad gateway</html>"
    elif problem == "download-too-large":
        fake.download_error = ResponseTooLargeError("over 10 MB")
    else:
        fake.download_error = ValueError("Access to blocked IP")

    with pytest.raises(RuntimeError) as exc_info:
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )

    assert not isinstance(exc_info.value, ValueError)
    assert not objects


async def test_a_throttled_cancel_is_sent_again(
    generated_media_io, graph_and_library_update, monkeypatch
):
    graph, _ = graph_and_library_update
    fake = use_fake_replicate(monkeypatch)
    fake.stuck = True
    fake.cancel_errors = [429, 503]

    with pytest.raises(TimeoutError):
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )

    assert fake.cancels == 3
    assert not fake.cancel_errors


async def test_a_dropped_poll_connection_is_tried_again(
    generated_media_io, graph_and_library_update, monkeypatch
):
    graph, _ = graph_and_library_update
    fake = use_fake_replicate(monkeypatch, _png())
    fake.poll_drops = image_gen._POLL_ATTEMPTS - 1

    result = await routes.generate_image(
        graph.id, user_id="test-user", ctx=_ctx("test-user")
    )

    assert result.image_url.endswith("agent_graph-1.jpeg")
    assert fake.poll_drops == 0
    assert fake.downloads == [PICTURE_URL]


async def test_a_failed_create_is_not_sent_twice(
    generated_media_io, graph_and_library_update, monkeypatch
):
    graph, _ = graph_and_library_update
    fake = use_fake_replicate(monkeypatch)
    fake.create_status = 503

    with pytest.raises(httpx.HTTPStatusError):
        await routes.generate_image(
            graph.id, user_id="test-user", ctx=_ctx("test-user")
        )

    assert len(fake.creates) == 1
    assert fake.cancels == 0
    assert fake.polls == fake.failed_polls == 0


def test_a_failed_connect_is_tried_again():
    transport = image_gen._thumbnail_transport()
    assert transport._pool._retries == 2


def _png() -> bytes:
    picture = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(picture, format="PNG")
    return picture.getvalue()
