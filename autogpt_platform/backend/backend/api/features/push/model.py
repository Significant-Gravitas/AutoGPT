from typing import Annotated, Literal

import pydantic

ExpoPushToken = Annotated[
    str,
    pydantic.Field(
        max_length=256,
        pattern=r"^Expo(nent)?PushToken\[[A-Za-z0-9_-]{10,200}\]$",
    ),
]


class PushSubscriptionKeys(pydantic.BaseModel):
    p256dh: str = pydantic.Field(min_length=1, max_length=512)
    auth: str = pydantic.Field(min_length=1, max_length=512)


class PushSubscribeRequest(pydantic.BaseModel):
    endpoint: str = pydantic.Field(min_length=1, max_length=2048)
    keys: PushSubscriptionKeys
    user_agent: str | None = pydantic.Field(default=None, max_length=512)


class PushUnsubscribeRequest(pydantic.BaseModel):
    endpoint: str = pydantic.Field(min_length=1, max_length=2048)


class MobilePushDeviceRequest(pydantic.BaseModel):
    expo_push_token: ExpoPushToken
    platform: Literal["ios", "android"]
    app_version: str | None = pydantic.Field(default=None, max_length=64)
    show_previews: bool = True


class MobilePushDeviceRemoveRequest(pydantic.BaseModel):
    expo_push_token: ExpoPushToken


# ActivityKit's push token, as the app sends it: the raw bytes in hex.
ApnsPushToken = Annotated[
    str, pydantic.Field(min_length=32, max_length=512, pattern=r"^[0-9a-fA-F]+$")
]
# ActivityKit's activity id, a UUID made on the phone.
ActivityID = Annotated[
    str, pydantic.Field(max_length=64, pattern=r"^[0-9A-Fa-f-]{32,64}$")
]


class LiveActivityRequest(pydantic.BaseModel):
    activity_id: ActivityID
    session_id: str = pydantic.Field(min_length=1, max_length=64)
    push_token: ApnsPushToken
    show_previews: bool = True
    # How long ago the phone started the activity. An age, not a time, so a
    # phone whose clock runs fast or slow still lines up with the server's.
    started_seconds_ago: float | None = pydantic.Field(
        default=None, ge=0, le=24 * 60 * 60
    )


class LiveActivityRemoveRequest(pydantic.BaseModel):
    activity_id: ActivityID


class VapidPublicKeyResponse(pydantic.BaseModel):
    public_key: str


class WebPresenceReport(pydantic.BaseModel):
    """A web tab saying it is in use, or that it no longer is."""

    tab_id: str = pydantic.Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"
    )
    active: bool
