"""Shared provider and credential configuration for the Deputy blocks.

A business connects through the platform's Deputy app with OAuth. Without the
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

from ._oauth import SCOPES, DeputyOAuthHandler

deputy = (
    ProviderBuilder("deputy")
    .with_description("Staff schedules, timesheets and leave")
    .with_oauth(
        DeputyOAuthHandler,
        scopes=SCOPES,
        client_id_env_var="DEPUTY_CLIENT_ID",
        client_secret_env_var="DEPUTY_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

DeputyCredentials = OAuth2Credentials
DeputyCredentialsInput = CredentialsMetaInput


def deputy_credentials_field() -> DeputyCredentialsInput:
    """Every Deputy block's credentials input: one connection covers them all."""
    return deputy.credentials_field(
        description="Your Deputy account. Otto sees what you can see in Deputy"
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="36c1d0a7-52f1-4a3e-8d0a-6f2b7a5f9f10",
    provider="deputy",
    title="Mock Manager (mock-cafe.na)",
    username="mock-cafe.na.deputy.com/1",
    access_token=SecretStr("mock-deputy-access-token"),
    refresh_token=SecretStr("mock-deputy-refresh-token"),
    access_token_expires_at=None,
    scopes=SCOPES,
    metadata={"endpoint": "mock-cafe.na.deputy.com"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("deputy"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
