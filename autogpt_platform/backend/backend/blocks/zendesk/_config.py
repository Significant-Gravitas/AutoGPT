"""Shared provider and credential configuration for Zendesk blocks."""

from backend.blocks.zendesk._oauth import ZENDESK_SCOPES, ZendeskOAuthHandler
from backend.integrations.oauth.server_scoped import SERVER_METADATA_KEY
from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

# Zendesk's sign-in, on the account's own server. API tokens are gone for
# accounts created since 2026-07-28 and for everyone on 2027-04-30, and
# Zendesk's developer policy bars a third-party app from using a customer's
# token or own OAuth client, so OAuth from the platform's client is the only
# login. Without the client's id and secret the provider has no way to
# connect, and load_all_blocks() leaves the blocks out.
zendesk = (
    ProviderBuilder("zendesk")
    .with_description("Support tickets, replies and customers")
    .with_oauth(
        ZendeskOAuthHandler,
        scopes=ZENDESK_SCOPES,
        client_id_env_var="ZENDESK_CLIENT_ID",
        client_secret_env_var="ZENDESK_CLIENT_SECRET",
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

ZendeskCredentials = OAuth2Credentials
ZendeskCredentialsInput = CredentialsMetaInput

CREDENTIALS_DESCRIPTION = (
    "Your Zendesk account, connected through Zendesk's sign-in as a Zendesk "
    "agent or admin: enter its address, like yourcompany.zendesk.com"
)


def zendesk_credentials_field() -> ZendeskCredentialsInput:
    """Every Zendesk block's credentials input: one sign-in covers them all."""
    return zendesk.credentials_field(
        description=CREDENTIALS_DESCRIPTION, required_scopes=set(ZENDESK_SCOPES)
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="7c1d4a52-3f0e-4c8b-9a61-2d5e8f0b9c34",
    provider="zendesk",
    title="Mock Zendesk login",
    username="agent@example.com (acme.zendesk.com)",
    access_token=SecretStr("mock-zendesk-access-token"),
    refresh_token=SecretStr("mock-zendesk-refresh-token"),
    access_token_expires_at=None,
    scopes=ZENDESK_SCOPES,
    metadata={SERVER_METADATA_KEY: "acme.zendesk.com"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("zendesk"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
