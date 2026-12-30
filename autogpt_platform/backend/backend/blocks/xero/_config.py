"""Shared provider and credential configuration for Xero blocks.

Xero has no personal API key for its Accounting API: an organisation connects
through the platform's Xero app with OAuth, and every call names that
organisation by its tenant id. Without the app's client id and secret the
blocks are disabled and the provider offers no sign-in.
"""

import os

from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

from ._oauth import SCOPES, XeroOAuthHandler

XERO_OAUTH_IS_CONFIGURED = bool(
    os.getenv("XERO_CLIENT_ID") and os.getenv("XERO_CLIENT_SECRET")
)

xero = (
    ProviderBuilder("xero")
    .with_description("Invoices, bills, contacts and payments")
    .with_oauth(
        XeroOAuthHandler,
        scopes=SCOPES,
        client_id_env_var="XERO_CLIENT_ID",
        client_secret_env_var="XERO_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

XeroCredentials = OAuth2Credentials
XeroCredentialsInput = CredentialsMetaInput

TEST_TENANT_ID = "e0da6937-de07-4a14-adee-37abfac298ce"
TEST_CREDENTIALS = OAuth2Credentials(
    id="5d1b7c3e-2a4f-4e8b-9c61-7f0a3b2d9e14",
    provider="xero",
    access_token=SecretStr("mock-xero-access-token"),
    refresh_token=SecretStr("mock-xero-refresh-token"),
    access_token_expires_at=None,
    title="Demo Company (US)",
    scopes=SCOPES,
    username=TEST_TENANT_ID,
    metadata={
        "tenant_id": TEST_TENANT_ID,
        "connection_id": "32587c85-a9b3-4306-ac30-b416e8f2c841",
        "tenant_name": "Demo Company (US)",
    },
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("xero"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
