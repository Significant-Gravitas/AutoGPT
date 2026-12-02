import asyncio
import io
from collections import Counter
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError
from replicate.helpers import FileOutput

from backend.api.features.library import db as library_db
from backend.api.features.store import image_gen, local_media, media, routes
from backend.data.graph import GraphBaseMeta
from backend.util.exceptions import MissingConfigError
from backend.util.settings import Settings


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
    update = AsyncMock(return_value=Mock())
    monkeypatch.setattr(
        library_db.prisma.models.LibraryAgent,
        "prisma",
        Mock(return_value=Mock(update=update)),
    )
    return graph, update


def replicate_file(content: bytes) -> FileOutput:
    return Mock(spec=FileOutput, aread=AsyncMock(return_value=content))


def klein_prediction(output, status="succeeded"):
    prediction = Mock(id="prediction-1", status="starting", output=None, error=None)

    async def finish():
        prediction.status = status
        prediction.output = output

    prediction.async_wait = AsyncMock(side_effect=finish)
    prediction.async_cancel = AsyncMock()
    return prediction


def use_klein(monkeypatch, prediction):
    generate = AsyncMock(return_value=prediction)
    client = Mock(predictions=Mock(async_create=generate))
    monkeypatch.setattr(image_gen, "ReplicateClient", Mock(return_value=client))
    return generate, client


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


@pytest.fixture
def klein_response(monkeypatch, provider_format, mode):
    source = io.BytesIO()
    color = (255, 0, 0, 0) if mode == "RGBA" else "red"
    Image.new(mode, (16, 12), color).save(source, format=provider_format)
    source_bytes = source.getvalue()
    prediction = klein_prediction([replicate_file(source_bytes)])
    generate, client = use_klein(monkeypatch, prediction)
    return source_bytes, generate, client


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
    source_bytes, generate, _ = klein_response
    expected_path = "users/test-user/images/agent_graph-1.jpeg"
    expected_url = (
        f"https://storage.googleapis.com/{bucket}/{expected_path}"
        if bucket
        else "/api/store/media/test-user/images/agent_graph-1.jpeg"
    )
    for _ in range(2):
        if caller == "marketplace":
            result = await routes.generate_image(graph.id, user_id="test-user")
            assert result.image_url == expected_url
        else:
            result = await library_db.add_generated_agent_image(
                graph, "test-user", "library-agent-1"
            )
            assert result is not None
            update.assert_awaited_with(
                where={"id": "library-agent-1"}, data={"imageUrl": expected_url}
            )

    generate.assert_awaited_once()
    assert generate.await_args.kwargs["model"] == "black-forest-labs/flux-2-klein-4b"
    generate.return_value.async_cancel.assert_not_awaited()
    model_input = generate.await_args.kwargs["input"]
    assert model_input["aspect_ratio"] == "16:9"
    assert model_input["output_megapixels"] == "1"
    assert model_input["output_format"] == "jpg"
    assert f'"{graph.name}"' in model_input["prompt"]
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
    use_klein(monkeypatch, klein_prediction([replicate_file(payload)]))

    with pytest.raises(UnidentifiedImageError):
        await routes.generate_image(graph.id, user_id="test-user")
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
    _, generate, _ = klein_response
    monkeypatch.setattr(
        media, "check_media_exists", AsyncMock(side_effect=RuntimeError("GCS is down"))
    )

    result = await routes.generate_image(graph.id, user_id="test-user")

    generate.assert_awaited_once()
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
    source_bytes, klein, client = klein_response
    client.run = Mock(return_value="https://replicate.example/image.png")
    download = AsyncMock(return_value=httpx.Response(200, content=source_bytes))
    monkeypatch.setattr(image_gen, "Requests", Mock(return_value=Mock(get=download)))
    generate = klein if use_v2 else client.run
    monkeypatch.setattr(image_gen, "DAILY_LIMIT", 3)

    results = [
        await library_db.add_generated_agent_image(
            GraphBaseMeta(id=f"graph-{i}", name="Agent", description=""),
            "test-user",
            f"library-agent-{i}",
        )
        for i in range(5)
    ]

    assert [result is not None for result in results] == [True] * 3 + [False] * 2
    assert generate.call_count == update.await_count == 3
    with pytest.raises(HTTPException) as exc_info:
        await routes.generate_image("graph-4", user_id="test-user")
    assert exc_info.value.status_code == 429
    assert generate.call_count == 3
    await routes.generate_image("graph-4", user_id="other-user")
    assert generate.call_count == 4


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
    _, generate, _ = klein_response
    monkeypatch.setattr(
        image_gen, "get_redis_async", AsyncMock(side_effect=ConnectionError)
    )

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1"
    )

    assert result is None
    with pytest.raises(HTTPException) as exc_info:
        await routes.generate_image(graph.id, user_id="test-user")
    assert exc_info.value.status_code == 503
    generate.assert_not_awaited()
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
    source_bytes, generate, client = klein_response
    client.run.return_value = [
        Mock(spec=FileOutput, read=Mock(return_value=source_bytes))
    ]

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1"
    )

    assert result is None
    with pytest.raises(MissingConfigError):
        await routes.generate_image(graph.id, user_id="test-user")
    generate.assert_not_awaited()
    client.run.assert_not_called()
    update.assert_not_awaited()
    assert not objects
    monkeypatch.setattr(settings.secrets, "replicate_api_key", "test-key")
    monkeypatch.setattr(image_gen, "DAILY_LIMIT", 1)
    await routes.generate_image(graph.id, user_id="test-user")
    assert (generate.await_count, client.run.call_count) == (
        (1, 0) if use_v2 else (0, 1)
    )


@pytest.mark.parametrize("cancel_fails", [False, True])
async def test_a_stuck_prediction_gives_up_and_is_cancelled(
    generated_media_io, graph_and_library_update, monkeypatch, cancel_fails
):
    graph, update = graph_and_library_update
    prediction = klein_prediction(None)

    deadlines = deadlines_that_never_pass_alone(monkeypatch)

    async def never_finishes():
        pass_deadline(deadlines)
        await asyncio.Event().wait()

    prediction.async_wait.side_effect = never_finishes
    if cancel_fails:
        prediction.async_cancel.side_effect = ConnectionError
    use_klein(monkeypatch, prediction)

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1"
    )

    assert result is None
    assert prediction.async_cancel.await_count == 1
    with pytest.raises(TimeoutError):
        await routes.generate_image(graph.id, user_id="test-user")
    assert prediction.async_cancel.await_count == 2
    update.assert_not_awaited()


@pytest.mark.parametrize(
    "status,output",
    [("succeeded", "not a file"), ("succeeded", []), ("failed", None)],
    ids=["not-a-file", "no-output", "failed"],
)
async def test_a_prediction_without_a_picture_uploads_nothing(
    generated_media_io, graph_and_library_update, monkeypatch, status, output
):
    _, objects, scanner = generated_media_io
    graph, update = graph_and_library_update
    prediction = klein_prediction(output, status=status)
    use_klein(monkeypatch, prediction)

    result = await library_db.add_generated_agent_image(
        graph, "test-user", "library-agent-1"
    )

    assert result is None
    with pytest.raises(RuntimeError):
        await routes.generate_image(graph.id, user_id="test-user")
    prediction.async_cancel.assert_not_awaited()
    update.assert_not_awaited()
    scanner.assert_not_awaited()
    assert not objects


@pytest.mark.parametrize("stuck", [False, True], ids=["finishes", "stuck"])
async def test_the_real_replicate_client_waits_downloads_and_cancels(
    generated_media_io, graph_and_library_update, monkeypatch, stuck
):
    graph, _ = graph_and_library_update
    picture = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(picture, format="JPEG")
    requests = []
    polls = 0

    def prediction(status, **fields):
        return {"id": "p1", "model": "m", "version": "v", "status": status, **fields}

    def replicate_api(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        requests.append((request.method, request.url.path))
        path = request.url.path
        if path == "/v1/models/black-forest-labs/flux-2-klein-4b/predictions":
            return httpx.Response(201, json=prediction("starting"))
        if path == "/v1/predictions/p1":
            polls += 1
            if stuck and polls == 3:
                pass_deadline(deadlines)
            if stuck or polls < 2:
                return httpx.Response(200, json=prediction("processing"))
            return httpx.Response(
                200,
                json=prediction("succeeded", output="https://replicate.delivery/a.jpg"),
            )
        if path == "/v1/predictions/p1/cancel":
            return httpx.Response(200, json=prediction("canceled"))
        if path == "/a.jpg":
            return httpx.Response(200, content=picture.getvalue())
        return httpx.Response(404)

    transport = httpx.MockTransport(replicate_api)
    transport.aclose = AsyncMock()
    monkeypatch.setattr(image_gen, "_thumbnail_transport", lambda: transport)
    monkeypatch.setenv("REPLICATE_POLL_INTERVAL", "0.01")
    deadlines = deadlines_that_never_pass_alone(monkeypatch)

    if stuck:
        with pytest.raises(TimeoutError):
            await image_gen.generate_agent_image(graph, "test-user")
        assert requests[-1] == ("POST", "/v1/predictions/p1/cancel")
    else:
        result = await image_gen.generate_agent_image(graph, "test-user")
        assert result.getvalue() == picture.getvalue()
        assert ("GET", "/a.jpg") in requests
        assert ("POST", "/v1/predictions/p1/cancel") not in requests
    transport.aclose.assert_awaited_once()
