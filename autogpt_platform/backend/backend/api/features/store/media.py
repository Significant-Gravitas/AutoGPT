import logging
import os
from pathlib import Path
from urllib.parse import quote, unquote

import aiofiles
import fastapi
from gcloud.aio import storage as async_storage

from backend.util.data import get_data_path
from backend.util.gcs_utils import is_not_found_error
from backend.util.settings import Config, Settings
from backend.util.virus_scanner import scan_content_safe

from . import exceptions as store_exceptions
from . import local_media, submission_media

logger = logging.getLogger(__name__)

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
MAX_PRIVATE_IMAGE_FILE_SIZE = submission_media.PRIVATE_MEDIA_PROXY_BUFFER_BYTES


def get_local_media_root() -> str:
    settings = Settings()
    return os.path.realpath(
        settings.config.media_storage_dir or get_data_path() / "media"
    )


def get_local_media_path(storage_path: str) -> Path:
    root = get_local_media_root()
    path = os.path.realpath(os.path.join(root, storage_path))
    if not path.startswith(os.path.join(root, "")):
        raise ValueError("Invalid media path")
    return Path(path)


def _safe_path_segment(value: str) -> str:
    normalized = value.replace("\\", "/")
    safe_value = os.path.basename(normalized)
    if not safe_value or safe_value in {".", ".."} or safe_value != normalized:
        raise ValueError("Invalid media path segment")
    return safe_value


async def check_media_exists(user_id: str, filename: str) -> str | None:
    """
    Check if a media file exists in storage for the given user.
    Tries both images and videos directories.

    Args:
        user_id (str): ID of the user who uploaded the file
        filename (str): Name of the file to check

    Returns:
        str | None: URL of the blob if it exists, None otherwise
    """
    config = Settings().config
    bucket_name = config.resolved_private_user_data_bucket
    if not bucket_name:
        found = await local_media.find_private_media(user_id, filename)
        if not found:
            return None
        media_type, stored_name = found
        return submission_media.url(user_id, media_type, stored_name)
    try:
        safe_user_id = local_media.validate_path_component(user_id)
        safe_filename = local_media.validate_path_component(filename)
    except ValueError:
        return None
    content_type = local_media.content_type_for_filename(safe_filename)
    if content_type is None:
        return None
    safe_filename = local_media.stored_filename(safe_filename, content_type, True)

    async with async_storage.Storage() as async_client:
        image_path = f"users/{safe_user_id}/images/{safe_filename}"
        try:
            await async_client.download_metadata(bucket_name, image_path)
            return _stored_media_url(
                _buckets_are_split(config),
                bucket_name,
                safe_user_id,
                "images",
                safe_filename,
            )
        except Exception as error:
            if not _is_missing_media_error(error):
                raise

        video_path = f"users/{safe_user_id}/videos/{safe_filename}"
        try:
            await async_client.download_metadata(bucket_name, video_path)
            return _stored_media_url(
                _buckets_are_split(config),
                bucket_name,
                safe_user_id,
                "videos",
                safe_filename,
            )
        except Exception as error:
            if not _is_missing_media_error(error):
                raise

        return None


async def upload_media(
    user_id: str,
    file: fastapi.UploadFile,
    use_file_name: bool = False,
    organization_id: str | None = None,
    is_avatar: bool = False,
) -> str:
    """Validate, virus-scan, and upload a media file to GCS.

    With `organization_id` it is that organization's avatar, served by the
    authenticated organization avatar endpoint from where `org_avatar_bucket`
    says. Anything else, submission media included, goes to the user's own
    storage, as upstream keeps it.
    """
    # Get file content for deeper validation
    try:
        content = await file.read(1024)  # Read first 1KB for validation
        await file.seek(0)  # Reset file pointer
    except Exception as e:
        logger.error(f"Error reading file content: {str(e)}")
        raise store_exceptions.FileReadError("Failed to read file content") from e

    detected_type = _image_type_from_signature(content)
    content_type = detected_type or file.content_type or "image/jpeg"
    if content_type in ALLOWED_IMAGE_TYPES and detected_type is None:
        raise store_exceptions.InvalidFileTypeError("Invalid image file signature")

    elif content_type in ALLOWED_VIDEO_TYPES:
        # Check video file signatures
        if content.startswith(b"\x00\x00\x00") and (content[4:8] == b"ftyp"):  # MP4
            if content_type != "video/mp4":
                raise store_exceptions.InvalidFileTypeError(
                    "File signature does not match content type"
                )
        elif content.startswith(b"\x1a\x45\xdf\xa3"):  # WebM
            if content_type != "video/webm":
                raise store_exceptions.InvalidFileTypeError(
                    "File signature does not match content type"
                )
        else:
            raise store_exceptions.InvalidFileTypeError("Invalid video file signature")

    config = Settings().config
    bucket_name = config.resolved_private_user_data_bucket
    use_local_storage = not bucket_name
    private_media_proxy_enabled = _buckets_are_split(config)

    try:
        # Validate file type
        if (
            content_type not in ALLOWED_IMAGE_TYPES
            and content_type not in ALLOWED_VIDEO_TYPES
        ):
            logger.warning(f"Invalid file type attempted: {content_type}")
            raise store_exceptions.InvalidFileTypeError(
                f"File type not supported. Must be jpeg, png, gif, webp, mp4 or webm. Content type: {content_type}"
            )

        # Validate file size
        file_size = 0
        chunk_size = 8192  # 8KB chunks
        max_file_size = (
            MAX_PRIVATE_IMAGE_FILE_SIZE
            if private_media_proxy_enabled and content_type in ALLOWED_IMAGE_TYPES
            else MAX_FILE_SIZE
        )
        max_file_size_mb = max_file_size // (1024 * 1024)

        try:
            while chunk := await file.read(chunk_size):
                file_size += len(chunk)
                if file_size > max_file_size:
                    logger.warning(f"File size too large: {file_size} bytes")
                    raise store_exceptions.FileSizeTooLargeError(
                        f"File too large. Maximum size is {max_file_size_mb}MB"
                    )
        except store_exceptions.FileSizeTooLargeError:
            raise
        except Exception as e:
            logger.error(f"Error reading file chunks: {str(e)}")
            raise store_exceptions.FileReadError("Failed to read uploaded file") from e

        if is_avatar:
            if content_type not in {"image/png", "image/jpeg", "image/webp"}:
                raise fastapi.HTTPException(
                    400, "Choose a PNG, JPEG, or WebP image for your appearance."
                )
            if file_size > 5 * 1024 * 1024:
                raise fastapi.HTTPException(
                    413, "Appearance images must be 5 MB or smaller."
                )

        # Reset file pointer
        await file.seek(0)

        media_type = "images" if content_type in ALLOWED_IMAGE_TYPES else "videos"
        try:
            unique_filename = local_media.stored_filename(
                file.filename or "", content_type, use_file_name and not is_avatar
            )
        except ValueError as e:
            raise store_exceptions.InvalidFileTypeError("Invalid file name") from e

        if organization_id:
            safe_org_id = _safe_path_segment(organization_id)
            storage_path = f"orgs/{safe_org_id}/{media_type}/{unique_filename}"
            file_bytes = await file.read()
            await scan_content_safe(file_bytes, filename=unique_filename)
            avatar_bucket = org_avatar_bucket(config)
            if avatar_bucket is None:
                local_path = get_local_media_path(storage_path)
                local_path.parent.mkdir(parents=True, exist_ok=True)
                async with aiofiles.open(local_path, "wb") as local_file:
                    await local_file.write(file_bytes)
            else:
                try:
                    async with async_storage.Storage() as async_client:
                        await async_client.upload(
                            avatar_bucket,
                            storage_path,
                            file_bytes,
                            content_type=content_type,
                        )
                except Exception as e:
                    logger.error(f"GCS storage error: {str(e)}")
                    raise store_exceptions.StorageUploadError(
                        "Failed to upload file to storage"
                    ) from e
            return org_avatar_path(safe_org_id, unique_filename)

        if use_local_storage:
            file_bytes = await file.read()
            await scan_content_safe(file_bytes, filename=unique_filename)
            await local_media.store_media(
                user_id, media_type, unique_filename, file_bytes, private=True
            )
            return submission_media.url(user_id, media_type, unique_filename)

        storage_path = submission_media.object_path(
            user_id, media_type, unique_filename
        )

        try:
            async with async_storage.Storage() as async_client:
                file_bytes = await file.read()
                await scan_content_safe(file_bytes, filename=unique_filename)

                # Upload using pure async client
                await async_client.upload(
                    bucket_name, storage_path, file_bytes, content_type=content_type
                )

                logger.info(f"Successfully uploaded file to: {storage_path}")
                return _stored_media_url(
                    _buckets_are_split(config),
                    bucket_name,
                    user_id,
                    media_type,
                    unique_filename,
                )

        except fastapi.HTTPException:
            raise
        except Exception as e:
            logger.error(f"GCS storage error: {str(e)}")
            raise store_exceptions.StorageUploadError(
                "Failed to upload file to storage"
            ) from e

    except (store_exceptions.MediaUploadError, fastapi.HTTPException):
        raise
    except Exception as e:
        logger.exception("Unexpected error in upload_media")
        raise store_exceptions.MediaUploadError(
            "Unexpected error during media upload"
        ) from e


def _image_type_from_signature(content: bytes) -> str | None:
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    return None


def org_avatar_path(org_id: str, filename: str) -> str:
    """Where an organization's uploaded avatar is served, and what its row
    keeps as its address. `is_org_avatar_path` recognizes only this."""
    return (
        f"/api/orgs/{quote(_safe_path_segment(org_id), safe='')}"
        f"/avatar/{quote(_safe_path_segment(filename), safe='')}"
    )


def is_org_avatar_path(org_id: str, address: str) -> bool:
    """Whether *address* is one `org_avatar_path` gives for *org_id*. A change
    to that format has to keep recognizing the rows written before it."""
    filename = unquote(address.rpartition("/")[2])
    try:
        return address == org_avatar_path(org_id, filename)
    except ValueError:
        return False


def org_avatar_bucket(config: Config) -> str | None:
    """Where organization avatars are kept: the private bucket other uploaded
    media use, when it is a bucket of its own, which every server reads alike.
    None means the local media directory: with no bucket, and with the legacy
    single bucket, which also serves public media, so an avatar there could be
    read without the avatar endpoint's membership check."""
    if not _buckets_are_split(config):
        return None
    return config.resolved_private_user_data_bucket


def _buckets_are_split(config: Config) -> bool:
    """Whether private uploads have a bucket of their own, apart from the
    public site media one. Only then is private media served through the
    signed-in routes; the legacy single bucket still hands out direct GCS
    URLs."""
    private_bucket = config.resolved_private_user_data_bucket
    return bool(
        private_bucket and private_bucket != config.resolved_public_site_media_bucket
    )


def _stored_media_url(
    buckets_are_split: bool,
    bucket_name: str,
    user_id: str,
    media_type: str,
    filename: str,
) -> str:
    if buckets_are_split:
        return submission_media.url(user_id, media_type, filename)
    object_path = submission_media.object_path(user_id, media_type, filename)
    return f"https://storage.googleapis.com/{bucket_name}/{object_path}"


def _is_missing_media_error(error: Exception) -> bool:
    return isinstance(error, FileNotFoundError) or is_not_found_error(error)
