from collections.abc import AsyncIterator, Mapping

import aiohttp
import prisma.enums
import prisma.models
from autogpt_libs.auth import OrgAction, RequestContext, User, check_org_permission
from gcloud.aio import storage as async_storage
from google.cloud import storage as gcs_storage

from backend.util.gcs_utils import generate_iam_signed_url, is_not_found_error
from backend.util.settings import Settings

from . import local_media

PRIVATE_MEDIA_PREFIX = "/api/store/submissions/media/"
PRIVATE_MEDIA_PROXY_BUFFER_BYTES = 4 * 1024 * 1024
PRIVATE_MEDIA_SIGNED_URL_TTL_SECONDS = 60

# The library's default is a 10-second total timeout, which covers the whole
# body and so cuts off any video a client can't download in 10 seconds.
_STREAM_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=60)


async def can_read(
    user: User, owner_user_id: str, media_type: str, filename: str
) -> bool:
    """
    Whether `user` may read this file of `owner_user_id`'s: their own, an admin,
    or a member of an organization that both owns a submission showing the file
    and counts the file's owner among its active members, whose role there
    covers that organization's workflows, as listing its submissions requires.
    Leaving the organization ends access.
    """
    if user.user_id == owner_user_id or user.role == "admin":
        return True
    try:
        media_url = url(owner_user_id, media_type, filename)
    except ValueError:
        return False
    org_ids = await _orgs_whose_resources_user_may_view(user.user_id)
    if not org_ids:
        return False
    return await _submission_shows_media(media_url, owner_user_id, org_ids)


async def _orgs_whose_resources_user_may_view(user_id: str) -> list[str]:
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={
            "userId": user_id,
            "status": prisma.enums.OrgMemberStatus.ACTIVE,
            "Org": {"is": {"deletedAt": None}},
        }
    )
    return [
        member.orgId
        for member in memberships
        if check_org_permission(_org_home_context(member), OrgAction.VIEW_RESOURCES)
    ]


async def _submission_shows_media(
    media_url: str, owner_user_id: str, viewer_org_ids: list[str]
) -> bool:
    """The owner's membership is what keeps a listing from granting its own
    organization a file belonging to someone outside it."""
    listing = await prisma.models.StoreListing.prisma().find_first(
        where={
            "isDeleted": False,
            "owningOrgId": {"in": viewer_org_ids},
            "OwningOrg": {
                "is": {
                    "Members": {
                        "some": {
                            "userId": owner_user_id,
                            "status": prisma.enums.OrgMemberStatus.ACTIVE,
                        }
                    }
                }
            },
            "Versions": {
                "some": {
                    "isDeleted": False,
                    "OR": [
                        {"imageUrls": {"has": media_url}},
                        {"videoUrl": media_url},
                        {"agentOutputDemoUrl": media_url},
                    ],
                }
            },
        }
    )
    return listing is not None


def _org_home_context(member: prisma.models.OrgMember) -> RequestContext:
    return RequestContext(
        user_id=member.userId,
        org_id=member.orgId,
        team_id=None,
        is_org_owner=member.isOwner,
        is_org_admin=member.isAdmin,
        is_org_billing_manager=member.isBillingManager,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def url(user_id: str, media_type: str, filename: str) -> str:
    object_path(user_id, media_type, filename)
    return (
        f"{PRIVATE_MEDIA_PREFIX}{local_media.validate_path_component(user_id)}"
        f"/{media_type}/{local_media.validate_path_component(filename)}"
    )


async def metadata(
    user_id: str, media_type: str, filename: str
) -> Mapping[str, object]:
    bucket_name = Settings().config.resolved_private_user_data_bucket
    if not bucket_name:
        return await local_media.media_metadata(
            user_id, media_type, filename, private=True
        )

    return await object_metadata(
        bucket_name, object_path(user_id, media_type, filename)
    )


async def stream(
    user_id: str,
    media_type: str,
    filename: str,
    byte_range: tuple[int, int] | None = None,
) -> AsyncIterator[bytes]:
    bucket_name = Settings().config.resolved_private_user_data_bucket
    if not bucket_name:
        async for chunk in local_media.stream_media(
            user_id, media_type, filename, byte_range, private=True
        ):
            yield chunk
        return

    async for chunk in stream_object(
        bucket_name, object_path(user_id, media_type, filename), byte_range
    ):
        yield chunk


async def object_metadata(bucket_name: str, storage_path: str) -> Mapping[str, object]:
    """A private object's metadata; `FileNotFoundError` when there is none.
    Organization avatars are read through this too."""
    try:
        async with async_storage.Storage() as async_client:
            return await async_client.download_metadata(bucket_name, storage_path)
    except Exception as error:
        if is_not_found_error(error):
            raise FileNotFoundError("Private media not found") from error
        raise


async def stream_object(
    bucket_name: str,
    storage_path: str,
    byte_range: tuple[int, int] | None = None,
) -> AsyncIterator[bytes]:
    headers = None
    if byte_range is not None:
        start, end = byte_range
        headers = {"Range": f"bytes={start}-{end}"}
    async with async_storage.Storage() as async_client:
        stream = await async_client.download_stream(
            bucket_name,
            storage_path,
            headers=headers,
            timeout=_STREAM_TIMEOUT,  # type: ignore[arg-type]
        )
        while chunk := await stream.read(64 * 1024):
            yield chunk


async def signed_url(user_id: str, media_type: str, filename: str) -> str | None:
    bucket_name = Settings().config.resolved_private_user_data_bucket
    if not bucket_name:
        return None
    storage_path = object_path(user_id, media_type, filename)
    return await generate_iam_signed_url(
        gcs_storage.Client.create_anonymous_client(),
        bucket_name,
        storage_path,
        PRIVATE_MEDIA_SIGNED_URL_TTL_SECONDS,
    )


def object_path(user_id: str, media_type: str, filename: str) -> str:
    if media_type not in local_media.MEDIA_TYPES:
        raise ValueError("Invalid media type")
    safe_user_id = local_media.validate_path_component(user_id)
    safe_filename = local_media.validate_path_component(filename)
    if local_media.content_type_for_filename(safe_filename) is None:
        raise ValueError("Invalid media filename")
    return f"users/{safe_user_id}/{media_type}/{safe_filename}"
