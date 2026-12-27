from typing import Annotated

from autogpt_libs.auth import get_user_id, requires_user
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi import APIRouter, HTTPException, Security
from starlette.status import (
    HTTP_204_NO_CONTENT,
    HTTP_400_BAD_REQUEST,
    HTTP_401_UNAUTHORIZED,
)

from backend.api.features.push.model import (
    MobilePushDeviceRemoveRequest,
    MobilePushDeviceRequest,
    PushSubscribeRequest,
    PushUnsubscribeRequest,
    VapidPublicKeyResponse,
    WebPresenceReport,
)
from backend.api.session_auth import SESSION_TOKEN_RENEWAL_REQUIRED
from backend.data.mobile_push_device import (
    delete_mobile_push_device,
    register_mobile_push_device,
)
from backend.data.push_subscription import (
    delete_push_subscription,
    upsert_push_subscription,
    validate_push_endpoint,
)
from backend.notifications.push.web_presence import report_web_tab
from backend.util.settings import Settings

router = APIRouter()
_settings = Settings()


@router.get(
    "/vapid-key",
    summary="Get VAPID public key for push subscription",
)
async def get_vapid_public_key() -> VapidPublicKeyResponse:
    return VapidPublicKeyResponse(public_key=_settings.secrets.vapid_public_key)


@router.post(
    "/subscribe",
    summary="Register a push subscription for the current user",
    status_code=HTTP_204_NO_CONTENT,
    dependencies=[Security(requires_user)],
)
async def subscribe_push(
    user_id: Annotated[str, Security(get_user_id)],
    body: PushSubscribeRequest,
) -> None:
    try:
        await validate_push_endpoint(body.endpoint)
        await upsert_push_subscription(
            user_id=user_id,
            endpoint=body.endpoint,
            p256dh=body.keys.p256dh,
            auth=body.keys.auth,
            user_agent=body.user_agent,
        )
    except ValueError as e:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail=str(e))


@router.post(
    "/unsubscribe",
    summary="Remove a push subscription",
    status_code=HTTP_204_NO_CONTENT,
    dependencies=[Security(requires_user)],
)
async def unsubscribe_push(
    user_id: Annotated[str, Security(get_user_id)],
    body: PushUnsubscribeRequest,
) -> None:
    await delete_push_subscription(user_id, body.endpoint)


@router.post(
    "/devices",
    summary="Register the signed-in phone for push notifications",
    status_code=HTTP_204_NO_CONTENT,
    dependencies=[Security(requires_user)],
)
async def register_mobile_device(
    user_id: Annotated[str, Security(get_user_id)],
    jwt_payload: Annotated[dict, Security(get_jwt_payload)],
    body: MobilePushDeviceRequest,
) -> None:
    auth_session_id = jwt_payload.get("sid")
    if not isinstance(auth_session_id, str) or not auth_session_id:
        raise HTTPException(
            status_code=HTTP_401_UNAUTHORIZED,
            detail="Session token requires renewal",
            headers={"X-Error-Code": SESSION_TOKEN_RENEWAL_REQUIRED},
        )
    try:
        await register_mobile_push_device(
            user_id=user_id,
            auth_session_id=auth_session_id,
            expo_push_token=body.expo_push_token,
            platform=body.platform,
            app_version=body.app_version,
            show_previews=body.show_previews,
        )
    except ValueError as e:
        raise HTTPException(status_code=HTTP_400_BAD_REQUEST, detail=str(e))


@router.delete(
    "/devices",
    summary="Stop push notifications to a phone",
    status_code=HTTP_204_NO_CONTENT,
    dependencies=[Security(requires_user)],
)
async def unregister_mobile_device(
    user_id: Annotated[str, Security(get_user_id)],
    body: MobilePushDeviceRemoveRequest,
) -> None:
    await delete_mobile_push_device(user_id, body.expo_push_token)


@router.post(
    "/web-presence",
    summary="Report whether a web tab is in use",
    description=(
        "While one is, finished replies skip the phone and requests that "
        "wait on the user reach it only if still waiting a few minutes later."
    ),
    status_code=HTTP_204_NO_CONTENT,
    dependencies=[Security(requires_user)],
)
async def report_web_presence(
    user_id: Annotated[str, Security(get_user_id)],
    body: WebPresenceReport,
) -> None:
    await report_web_tab(user_id, body.tab_id, body.active)
