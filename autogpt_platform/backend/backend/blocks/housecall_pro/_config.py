"""Shared provider and credential configuration for the Housecall Pro blocks.

A business pastes an API key of its own. The provider reads no server
environment variable: a platform key would open one company's records to
everybody.
"""

from backend.sdk import (
    APIKeyCredentials,
    CredentialsMetaInput,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

housecall_pro = (
    ProviderBuilder("housecall_pro")
    .with_description("Jobs, customers, estimates and invoices for home services")
    .with_supported_auth_types("api_key")
    .build()
)

HousecallProCredentials = APIKeyCredentials
HousecallProCredentialsInput = CredentialsMetaInput


def housecall_pro_credentials_field() -> HousecallProCredentialsInput:
    """Every Housecall Pro block's credentials input: one key covers them all."""
    return housecall_pro.credentials_field(
        title="Housecall Pro API key",
        description=(
            "An API key that an admin makes in Housecall Pro under My Apps > API "
            "Key Management. Needs the MAX plan. Choose Full access: a Read-only "
            "key can look things up, but can't add or change anything."
        ),
    )


TEST_CREDENTIALS = APIKeyCredentials(
    id="493a5744-0ec2-4c07-bef8-a50d44cc21f8",
    provider="housecall_pro",
    title="Mock Housecall Pro key",
    api_key=SecretStr("mock-housecall-pro-key"),
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("housecall_pro"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
