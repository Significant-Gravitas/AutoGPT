"""The credentials input of the Outlook blocks.

They run on the platform's one Microsoft connection, so the provider is
``microsoft`` and its sign-in, refresh and recovery live in
``backend/integrations/oauth/microsoft*.py``.
"""

from typing import Literal

from pydantic import SecretStr

from backend.data.model import CredentialsField, CredentialsMetaInput, OAuth2Credentials
from backend.integrations.oauth.microsoft_services import (
    MICROSOFT_SERVICE_SCOPES,
    MicrosoftService,
)
from backend.integrations.providers import ProviderName

MicrosoftCredentials = OAuth2Credentials
# A sign-in code produces an ordinary oauth2 credential, so a block accepts
# `oauth2` and lists `device_code` for the connect screens to offer.
MicrosoftCredentialsInput = CredentialsMetaInput[
    Literal[ProviderName.MICROSOFT], Literal["oauth2", "device_code"]
]


def microsoft_credentials_field(service: MicrosoftService) -> MicrosoftCredentialsInput:
    """A Microsoft connection that allows `service`.

    It asks for all of the service's permissions, the unit people approve on
    the Microsoft connection, so adding a second block for the same service
    never needs another sign-in."""
    return CredentialsField(
        required_scopes=set(MICROSOFT_SERVICE_SCOPES[service]),
        description=(
            "Your Microsoft account: Microsoft 365 for work or school, or a "
            "personal Outlook.com account"
        ),
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="5d1f0a86-3c0b-4d0f-9a53-0f6a1f0c7e11",
    provider="microsoft",
    title="Mock Microsoft account",
    username="owner@example.com",
    access_token=SecretStr("mock-microsoft-access-token"),
    refresh_token=SecretStr("mock-microsoft-refresh-token"),
    access_token_expires_at=None,
    scopes=[*MICROSOFT_SERVICE_SCOPES["mail"], *MICROSOFT_SERVICE_SCOPES["calendar"]],
    metadata={
        "microsoft_identity": {
            "tenant_id": "11111111-1111-1111-1111-111111111111",
            "account_id": "22222222-2222-2222-2222-222222222222",
            "account_type": "work",
        }
    },
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}
