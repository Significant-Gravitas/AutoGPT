"""Request and response models for the admin OAuth application routes.

A registration is held to what the authorize endpoint enforces, so an app an
admin registers can always complete a sign-in.
"""

from datetime import datetime
from typing import Annotated, Literal

from prisma.enums import APIKeyPermission
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from backend.api.features.local_executor.oauth_app import RegistrationCheck
from backend.data.auth.oauth import is_safe_oauth_redirect_uri
from backend.util.models import Pagination

MAX_NAME_LENGTH = 100
MAX_DESCRIPTION_LENGTH = 1000
# The Local PC executor needs 12.
MAX_REDIRECT_URIS = 50
# `is_safe_oauth_redirect_uri` refuses anything longer.
MAX_REDIRECT_URI_LENGTH = 2048
# The rule `oauth-tool generate-app` holds a chosen client ID to.
CLIENT_ID_PATTERN = r"^[A-Za-z0-9._~-]+$"
MAX_CLIENT_ID_LENGTH = 128


def _check_redirect_uris(uris: list[str]) -> list[str]:
    unsafe = [uri for uri in uris if not is_safe_oauth_redirect_uri(uri)]
    if unsafe:
        raise ValueError(
            "each redirect URI must use HTTPS, or HTTP on localhost or a "
            "loopback IP, with no credentials or fragment; refused: "
            + ", ".join(unsafe)
        )
    repeated = sorted({uri for uri in uris if uris.count(uri) > 1})
    if repeated:
        raise ValueError("redirect URI listed more than once: " + ", ".join(repeated))
    return uris


def _check_scopes(scopes: list[APIKeyPermission]) -> list[APIKeyPermission]:
    repeated = sorted({s.value for s in scopes if scopes.count(s) > 1})
    if repeated:
        raise ValueError("scope listed more than once: " + ", ".join(repeated))
    return scopes


AppName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_NAME_LENGTH),
]
AppDescription = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_DESCRIPTION_LENGTH
    ),
]
RedirectURIs = Annotated[
    list[Annotated[str, Field(min_length=1, max_length=MAX_REDIRECT_URI_LENGTH)]],
    Field(min_length=1, max_length=MAX_REDIRECT_URIS),
    AfterValidator(_check_redirect_uris),
]
Scopes = Annotated[
    list[APIKeyPermission],
    Field(min_length=1, max_length=len(APIKeyPermission)),
    AfterValidator(_check_scopes),
]
ClientID = Annotated[
    str,
    Field(min_length=1, max_length=MAX_CLIENT_ID_LENGTH, pattern=CLIENT_ID_PATTERN),
]


class CreateOAuthAppRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: AppName
    description: AppDescription | None = None
    redirect_uris: RedirectURIs
    scopes: Scopes
    is_public: bool = Field(
        default=False,
        description="A public client (a desktop or mobile app) gets no secret.",
    )
    client_id: ClientID | None = Field(
        default=None, description="Generated when absent."
    )


class UpdateOAuthAppRequest(BaseModel):
    """Only the fields sent change; `description: null` clears it."""

    # A field this route can't change (is_public, client_id) is a 422.
    model_config = ConfigDict(extra="forbid")

    name: AppName | SkipJsonSchema[None] = None
    description: AppDescription | None = None
    redirect_uris: RedirectURIs | SkipJsonSchema[None] = None
    scopes: Scopes | SkipJsonSchema[None] = None
    is_active: bool | SkipJsonSchema[None] = None

    @model_validator(mode="after")
    def _sent_something_and_no_nulls(self) -> "UpdateOAuthAppRequest":
        if not self.model_fields_set:
            raise ValueError("send at least one field to change")
        sent = self.model_dump(include=self.model_fields_set - {"description"})
        nulls = sorted(name for name, value in sent.items() if value is None)
        if nulls:
            raise ValueError(f"these fields can't be null: {', '.join(nulls)}")
        return self


class AdminOAuthApp(BaseModel):
    id: str
    name: str
    description: str | None
    client_id: str
    redirect_uris: list[str]
    grant_types: list[str]
    scopes: list[APIKeyPermission]
    is_active: bool
    is_public: bool
    created_at: datetime
    updated_at: datetime
    # None for an app that registered itself, once apps may have no owner.
    owner_id: str | None
    owner_email: str | None


class RegisteredOAuthApp(AdminOAuthApp):
    client_secret: str | None = Field(
        description="Shown this once; null for a public client, which has none."
    )


class AdminOAuthAppList(BaseModel):
    apps: list[AdminOAuthApp]
    pagination: Pagination


class LocalExecutorRegistration(RegistrationCheck):
    outcome: Literal["created", "existing"] = Field(
        description="Whether this call registered the app or found it already there."
    )
