"""Shared provider and credential configuration for Zendesk blocks."""

from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    ProviderBuilder,
    ProviderName,
    SecretStr,
    UserPasswordCredentials,
)

# A login is one Zendesk account: its scope names the account's server, so
# there is no platform-wide default login to read from the environment.
zendesk = (
    ProviderBuilder("zendesk")
    .with_description("Support tickets, replies and customers")
    .with_supported_auth_types("user_password")
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

ZendeskCredentials = UserPasswordCredentials
ZendeskCredentialsInput = CredentialsMetaInput

CREDENTIALS_DESCRIPTION = (
    "Your Zendesk login: the server is yourcompany.zendesk.com, the username "
    "your Zendesk agent email, the password an API token from Admin Center"
)

TEST_CREDENTIALS = UserPasswordCredentials(
    id="7c1d4a52-3f0e-4c8b-9a61-2d5e8f0b9c34",
    provider="zendesk",
    username=SecretStr("agent@example.com"),
    password=SecretStr("mock-zendesk-token"),
    scope="https://acme.zendesk.com",
    title="Mock Zendesk login",
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("zendesk"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
