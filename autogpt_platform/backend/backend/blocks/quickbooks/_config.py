"""Shared provider and credential configuration for QuickBooks Online blocks.

QuickBooks Online has no personal API key: a company connects through the
platform's Intuit app with OAuth, and every call names that company by its
realm id. Without the app's client id and secret the blocks are disabled and
the provider offers no sign-in.
"""

from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)
from backend.util.settings import Secrets

from ._oauth import QuickBooksOAuthHandler

# `openid` makes Intuit return an ID token, whose `realmid` claim names the
# company the user picked; the token endpoint says nothing else about it.
SCOPES = ["com.intuit.quickbooks.accounting", "openid"]

secrets = Secrets()
QUICKBOOKS_OAUTH_IS_CONFIGURED = bool(
    secrets.quickbooks_client_id and secrets.quickbooks_client_secret
)

quickbooks = (
    ProviderBuilder("quickbooks")
    .with_description("Invoices, bills, customers and payments")
    .with_oauth(
        QuickBooksOAuthHandler,
        scopes=SCOPES,
        client_id_env_var="QUICKBOOKS_CLIENT_ID",
        client_secret_env_var="QUICKBOOKS_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

QuickBooksCredentials = OAuth2Credentials
QuickBooksCredentialsInput = CredentialsMetaInput

TEST_CREDENTIALS = OAuth2Credentials(
    id="0b6c3a52-8f0e-4d3e-9a51-6a2f1c7e4d90",
    provider="quickbooks",
    access_token=SecretStr("mock-quickbooks-access-token"),
    refresh_token=SecretStr("mock-quickbooks-refresh-token"),
    access_token_expires_at=None,
    title="Mock QuickBooks company",
    scopes=SCOPES,
    username="Craig's Design and Landscaping Services",
    metadata={"realm_id": "9341453050298464", "environment": "sandbox"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("quickbooks"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
