"""With a private bucket of its own configured, an organization's avatar lives
there, where other uploaded media live, so every API server serves the same
file. Beside the legacy single bucket, which also serves public media, it stays
in the local media directory."""

import io
from unittest.mock import AsyncMock

import aiohttp
import fastapi
import pytest
import starlette.datastructures
from fastapi import HTTPException

from backend.api.features.orgs import routes
from backend.util.gcs_utils_test import _URL_CONTAINING_404, _gcs_http_error
from backend.util.settings import Settings

PNG = b"\x89PNG\r\n\x1a\n" + b"avatar"


class _Stream:
    def __init__(self, data: bytes):
        self.chunks = [data[:4], data[4:], b""]

    async def read(self, size: int) -> bytes:
        return self.chunks.pop(0)


def _no_local_disk(*_args: object) -> str:
    raise AssertionError("a server's own disk is not where avatars live")


@pytest.fixture
def settings(monkeypatch):
    settings = Settings()
    monkeypatch.setattr(settings.config, "media_gcs_bucket_name", "")
    monkeypatch.setattr(settings.config, "public_site_media_bucket", "public-media")
    monkeypatch.setattr(settings.config, "private_user_data_bucket", "private-media")
    monkeypatch.setattr(routes, "Settings", lambda: settings)
    monkeypatch.setattr("backend.api.features.store.media.Settings", lambda: settings)
    return settings


@pytest.fixture
def bucket(settings, mocker):
    """The storage client fake the store media tests use, keeping what is
    uploaded so a later read finds it."""
    objects: dict[tuple[str, str], bytes] = {}

    async def upload(bucket_name, path, data, content_type=None):
        objects[(bucket_name, path)] = data

    async def download_metadata(bucket_name, path):
        if (bucket_name, path) not in objects:
            raise _gcs_http_error(404, _URL_CONTAINING_404)
        return {"size": str(len(objects[(bucket_name, path)]))}

    async def download_stream(bucket_name, path, headers=None, timeout=None):
        return _Stream(objects[(bucket_name, path)])

    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.upload = AsyncMock(side_effect=upload)
    client.download_metadata = AsyncMock(side_effect=download_metadata)
    client.download_stream = AsyncMock(side_effect=download_stream)
    mocker.patch(
        "backend.api.features.store.media.async_storage.Storage", return_value=client
    )
    mocker.patch(
        "backend.api.features.store.media.scan_content_safe", new_callable=AsyncMock
    )
    client.objects = objects
    return client


@pytest.mark.asyncio
async def test_an_avatar_uploaded_on_one_server_is_served_by_another(
    bucket, monkeypatch
):
    monkeypatch.setattr(routes.store_media, "get_local_media_path", _no_local_disk)
    monkeypatch.setattr(routes.store_media, "get_local_media_root", _no_local_disk)
    upload = fastapi.UploadFile(
        filename="logo.png",
        file=io.BytesIO(PNG),
        headers=starlette.datastructures.Headers({"content-type": "image/png"}),
    )

    avatar_url = await routes.store_media.upload_media(
        "user-1", upload, organization_id="org-1"
    )
    org_id, filename = avatar_url.removeprefix("/api/orgs/").split("/avatar/")
    response = await routes.get_org_avatar(org_id, filename)

    assert org_id == "org-1"
    assert b"".join([chunk async for chunk in response.body_iterator]) == PNG
    assert response.headers["content-length"] == str(len(PNG))
    assert response.headers["cache-control"] == "private, no-store"
    assert response.media_type == "image/png"
    assert list(bucket.objects) == [("private-media", f"orgs/org-1/images/{filename}")]


@pytest.mark.asyncio
async def test_beside_a_single_public_bucket_an_avatar_stays_behind_the_endpoint(
    settings, bucket, tmp_path, monkeypatch
):
    """The legacy single bucket also serves public media, so an avatar put
    there could be read without the avatar endpoint's membership check. It
    stays in the local media directory and is read from there."""
    monkeypatch.setattr(settings.config, "media_gcs_bucket_name", "shared-media")
    monkeypatch.setattr(settings.config, "public_site_media_bucket", "")
    monkeypatch.setattr(settings.config, "private_user_data_bucket", "")
    monkeypatch.setattr(settings.config, "media_storage_dir", str(tmp_path))
    upload = fastapi.UploadFile(
        filename="logo.png",
        file=io.BytesIO(PNG),
        headers=starlette.datastructures.Headers({"content-type": "image/png"}),
    )

    avatar_url = await routes.store_media.upload_media(
        "user-1", upload, organization_id="org-1"
    )
    org_id, filename = avatar_url.removeprefix("/api/orgs/").split("/avatar/")
    response = await routes.get_org_avatar(org_id, filename)

    assert b"".join([chunk async for chunk in response.body_iterator]) == PNG
    assert (tmp_path / "orgs" / "org-1" / "images" / filename).read_bytes() == PNG
    assert bucket.objects == {}
    bucket.download_metadata.assert_not_called()


@pytest.mark.asyncio
async def test_an_avatar_missing_from_the_bucket_is_not_found(bucket, monkeypatch):
    monkeypatch.setattr(routes.store_media, "get_local_media_root", _no_local_disk)

    with pytest.raises(HTTPException) as error:
        await routes.get_org_avatar("org-1", "avatar.png")

    assert error.value.status_code == 404
    bucket.download_metadata.assert_awaited_once_with(
        "private-media", "orgs/org-1/images/avatar.png"
    )
    bucket.download_stream.assert_not_called()


@pytest.mark.asyncio
async def test_a_bucket_outage_on_an_avatar_read_is_not_a_404(bucket, monkeypatch):
    """Only a missing object is a 404. Any other storage failure, such as a
    503, stays an error, as it does for submission media, so an outage never
    reads as an avatar that isn't there."""
    monkeypatch.setattr(routes.store_media, "get_local_media_root", _no_local_disk)
    outage = _gcs_http_error(503, _URL_CONTAINING_404)
    bucket.download_metadata.side_effect = outage

    with pytest.raises(aiohttp.ClientResponseError) as error:
        await routes.get_org_avatar("org-1", "avatar.png")

    assert error.value is outage
    bucket.download_stream.assert_not_called()
