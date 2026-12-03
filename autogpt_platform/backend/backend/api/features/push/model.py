from typing import Annotated, Literal

import pydantic

ExpoPushToken = Annotated[
    str, pydantic.Field(pattern=r"^Expo(nent)?PushToken\[[A-Za-z0-9_-]{10,200}\]$")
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
    install_id: str = pydantic.Field(pattern=r"^[A-Za-z0-9_-]{32,128}$")
    platform: Literal["ios", "android"]
    app_version: str | None = pydantic.Field(default=None, max_length=64)
    show_previews: bool = True


class MobilePushDeviceRemoveRequest(pydantic.BaseModel):
    expo_push_token: ExpoPushToken


class VapidPublicKeyResponse(pydantic.BaseModel):
    public_key: str
