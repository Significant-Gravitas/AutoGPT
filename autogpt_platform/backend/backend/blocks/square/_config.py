"""Shared provider and credential configuration for the Square blocks.

A business connects through the platform's Square app with OAuth. Without the
app's client id and secret the provider offers no sign-in, and
load_all_blocks() leaves the blocks out.
"""

from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

from ._oauth import SCOPES, SquareOAuthHandler

square = (
    ProviderBuilder("square")
    .with_description("Payments, sales, customers, items and invoices")
    .with_oauth(
        SquareOAuthHandler,
        scopes=SCOPES,
        client_id_env_var="SQUARE_CLIENT_ID",
        client_secret_env_var="SQUARE_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

SquareCredentials = OAuth2Credentials
SquareCredentialsInput = CredentialsMetaInput


def square_credentials_field() -> SquareCredentialsInput:
    """Every Square block's credentials input: one connection covers them all."""
    return square.credentials_field(description="Your Square account")


TEST_CREDENTIALS = OAuth2Credentials(
    id="c1f0a6c5-3d0f-4c55-9f43-5f2f3f3f7a61",
    provider="square",
    title="Mock Square business",
    username="mock-merchant-id",
    access_token=SecretStr("mock-square-access-token"),
    refresh_token=SecretStr("mock-square-refresh-token"),
    access_token_expires_at=None,
    scopes=SCOPES,
    metadata={"environment": "production", "merchant_id": "mock-merchant-id"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("square"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
