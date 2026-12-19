import io
from pathlib import Path
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
from starlette.datastructures import Headers

from backend.api.features.store import local_media, media, routes
from backend.util.exceptions import NotFoundError
from backend.util.settings import Settings


@pytest.fixture
def local_settings(monkeypatch, tmp_path):
    settings = Settings()
    settings.config.media_gcs_bucket_name = ""
    settings.config.workspace_storage_dir = str(tmp_path / "workspaces")
    settings.config.platform_base_url = ""
    monkeypatch.setattr(local_media, "Settings", lambda: settings)
    monkeypatch.setattr(media, "Settings", lambda: settings)
    return settings


@pytest.fixture
def client():
    app = fastapi.FastAPI()
    app.add_exception_handler(NotFoundError, _handle_not_found)
    app.include_router(routes.router, prefix="/api/store")
    return fastapi.testclient.TestClient(app)


def _handle_not_found(request: fastapi.Request, exc: Exception):
    return fastapi.responses.JSONResponse({"detail": str(exc)}, status_code=404)


@pytest.mark.parametrize(
    "content_type,content,extension,media_type",
    [
        ("image/jpeg", b"\xff\xd8\xffimage", ".jpeg", "images"),
        ("image/png", b"\x89PNG\r\n\x1a\nimage", ".png", "images"),
        ("image/gif", b"GIF89aimage", ".gif", "images"),
        ("image/webp", b"RIFF\x00\x00\x00\x00WEBPimage", ".webp", "images"),
        ("video/mp4", b"\x00\x00\x00\x18ftypmp42video", ".mp4", "videos"),
        ("video/webm", b"\x1a\x45\xdf\xa3video", ".webm", "videos"),
    ],
)
@pytest.mark.parametrize("use_file_name", [False, True])
async def test_upload_then_publish_and_public_download(
    local_settings,
    client,
    monkeypatch,
    content_type,
    content,
    extension,
    media_type,
    use_file_name,
):
    scanner = AsyncMock()
    monkeypatch.setattr(media, "scan_content_safe", scanner)
    upload = fastapi.UploadFile(
        filename="picture.html",
        file=io.BytesIO(content),
        headers=Headers({"content-type": content_type}),
    )
    url = await media.upload_media("user-id", upload, use_file_name=use_file_name)
    assert url.startswith(f"/api/store/submissions/media/user-id/{media_type}/")
    assert url.endswith(extension)
    assert ".html" not in url
    scanner.assert_awaited_once_with(content, filename=url.rsplit("/", 1)[1])
    filename = url.rsplit("/", 1)[1]

    await local_media.publish_media("user-id", media_type, filename)

    response = client.get(f"/api/store/media/user-id/{media_type}/{filename}")
    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"] == content_type
    assert response.headers["x-content-type-options"] == "nosniff"


async def test_an_unpublished_upload_is_not_served_by_the_public_route(
    local_settings, client, monkeypatch
):
    monkeypatch.setattr(media, "scan_content_safe", AsyncMock())
    upload = fastapi.UploadFile(
        filename="draft.png",
        file=io.BytesIO(b"\x89PNG\r\n\x1a\ndraft"),
        headers=Headers({"content-type": "image/png"}),
    )

    url = await media.upload_media("user-id", upload, use_file_name=True)

    assert url == "/api/store/submissions/media/user-id/images/draft.png"
    response = client.get("/api/store/media/user-id/images/draft.png")
    assert response.status_code == 404
    assert b"draft" not in response.content


@pytest.mark.parametrize("workspace", ["", "/data/workspaces"])
def test_media_root_uses_persistent_location(
    local_settings, monkeypatch, tmp_path, workspace
):
    local_settings.config.workspace_storage_dir = workspace
    monkeypatch.setattr(local_media, "get_data_path", lambda: tmp_path)
    expected = Path("/data") if workspace else tmp_path
    assert local_media.media_root() == expected / "store-media"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:8006",
        "https://backend.example.test/",
        "https://autogpt.example.test/_agpt",
    ],
)
def test_media_url_uses_backend_origin(local_settings, client, base_url):
    local_settings.config.platform_base_url = base_url
    destination = local_media.get_media_path("u", "images", "image.png")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"image")
    url = local_media.media_url("u", "images", "image.png")
    assert url == f"{base_url.rstrip('/')}/api/store/media/u/images/image.png"
    if not base_url.endswith("/_agpt"):
        assert client.get(url).content == b"image"


@pytest.mark.parametrize(
    "component", [".", "..", "../secret", "a/b", "a\\b", "", "a%2fb"]
)
def test_media_path_rejects_invalid_components(local_settings, component):
    with pytest.raises(ValueError):
        local_media.get_media_path(component, "images", "file.png")
    with pytest.raises(ValueError):
        local_media.get_media_path("user", "images", component)


def test_media_path_rejects_symlink_escape(local_settings, tmp_path):
    images = local_media.media_root() / "users/user/images"
    images.mkdir(parents=True)
    secret = tmp_path / "private.png"
    secret.write_bytes(b"private")
    (images / "image.png").symlink_to(secret)
    with pytest.raises(ValueError):
        local_media.get_media_path("user", "images", "image.png")


@pytest.mark.parametrize(
    "path", ["images/missing.png", "documents/file.png", "images/file.html"]
)
def test_public_download_rejects_missing_or_unsupported_media(
    local_settings, client, path
):
    response = client.get(f"/api/store/media/user/{path}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Media not found"}
    assert not local_media.media_root().exists()


def test_public_download_rejects_symlink_escape(local_settings, client, tmp_path):
    images = local_media.media_root() / "users/user/images"
    images.mkdir(parents=True)
    secret = tmp_path / "private.png"
    secret.write_bytes(b"private")
    (images / "image.png").symlink_to(secret)
    response = client.get("/api/store/media/user/images/image.png")
    assert response.status_code == 404
    assert b"private" not in response.content


@pytest.mark.parametrize(
    "link_directory,private_relative_path",
    [("users/user", "images/image.png"), ("users/user/images", "image.png")],
)
async def test_media_rejects_symlink_to_sibling_with_shared_root_prefix(
    local_settings, client, link_directory, private_relative_path
):
    root = local_media.media_root()
    outside = root.with_name(f"{root.name}-private")
    private_file = outside / private_relative_path
    private_file.parent.mkdir(parents=True)
    private_file.write_bytes(b"private")
    link = root / link_directory
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)

    response = client.get("/api/store/media/user/images/image.png")
    assert response.status_code == 404
    assert b"private" not in response.content
    with pytest.raises(ValueError, match="Invalid media path"):
        await local_media.store_media("user", "images", "image.png", b"replacement")
    assert private_file.read_bytes() == b"private"


async def test_media_allows_symlink_to_file_within_root(local_settings, client):
    await local_media.store_media("user", "images", "original.png", b"image")
    original = local_media.get_media_path("user", "images", "original.png")
    original.with_name("alias.png").symlink_to(original)
    response = client.get("/api/store/media/user/images/alias.png")
    assert response.status_code == 200
    assert response.content == b"image"


async def test_rejected_virus_scan_never_writes_media(local_settings, monkeypatch):
    monkeypatch.setattr(
        media, "scan_content_safe", AsyncMock(side_effect=RuntimeError("virus"))
    )
    upload = fastapi.UploadFile(
        filename="image.png",
        file=io.BytesIO(b"\x89PNG\r\n\x1a\n"),
        headers=Headers({"content-type": "image/png"}),
    )
    with pytest.raises(media.store_exceptions.MediaUploadError):
        await media.upload_media("user", upload)
    assert not local_media.media_root().exists()


async def test_failed_replacement_preserves_existing_media(local_settings, monkeypatch):
    await local_media.store_media("user", "images", "image.png", b"old")
    destination = local_media.get_media_path("user", "images", "image.png")

    def failed_replace(source, target):
        assert Path(source).read_bytes() == b"new"
        assert Path(target).read_bytes() == b"old"
        raise OSError("disk error")

    monkeypatch.setattr(local_media.os, "replace", failed_replace)
    with pytest.raises(OSError, match="disk error"):
        await local_media.store_media("user", "images", "image.png", b"new")
    assert destination.read_bytes() == b"old"
    assert list(destination.parent.iterdir()) == [destination]


@pytest.mark.parametrize(
    "filename", ["image.jpg", "image.JPG", "image.JPEG", "image.jpeg"]
)
async def test_named_jpeg_aliases_reuse_upload(local_settings, filename):
    await local_media.store_media(
        "user", "images", "image.jpeg", b"image", private=True
    )
    assert await local_media.find_private_media("user", filename) == (
        "images",
        "image.jpeg",
    )


async def test_a_published_copy_is_not_reused_as_a_private_upload(local_settings):
    await local_media.store_media("user", "images", "image.jpeg", b"image")

    assert await local_media.find_private_media("user", "image.jpeg") is None


@pytest.mark.parametrize("filename", ["../image.png", "image.html", "missing.png"])
async def test_invalid_or_missing_lookup_returns_none(local_settings, filename):
    assert await local_media.find_private_media("user", filename) is None


@pytest.mark.parametrize(
    "byte_range, expected",
    [(None, b"0123456789"), ((2, 5), b"2345"), ((7, 9), b"789"), ((0, 0), b"0")],
)
async def test_stream_media_returns_exactly_the_requested_bytes(
    local_settings, byte_range, expected
):
    path = local_media.get_media_path("owner", "videos", "clip.mp4")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"0123456789")

    chunks = [
        chunk
        async for chunk in local_media.stream_media(
            "owner", "videos", "clip.mp4", byte_range
        )
    ]

    assert b"".join(chunks) == expected
