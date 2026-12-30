"""Shared provider and credential configuration for Jobber blocks.

Jobber has no API keys: a Jobber account's admin connects it through the
platform's Jobber app with OAuth. Without the app's client id and secret the
provider offers no sign-in, and load_all_blocks() leaves the blocks out.
"""

from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

from ._oauth import JobberOAuthHandler

jobber = (
    ProviderBuilder("jobber")
    .with_description("Service clients, properties, requests, jobs and invoices")
    .with_oauth(
        JobberOAuthHandler,
        client_id_env_var="JOBBER_CLIENT_ID",
        client_secret_env_var="JOBBER_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

JobberCredentials = OAuth2Credentials
JobberCredentialsInput = CredentialsMetaInput


def jobber_credentials_field() -> JobberCredentialsInput:
    """Every Jobber block's credentials input: one connection covers them all."""
    return jobber.credentials_field(
        description="Your Jobber account, connected by one of its admins"
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="2463fc12-6426-413b-a657-b817359fd7f3",
    provider="jobber",
    title="Mock Jobber account",
    username="mock-account-id",
    access_token=SecretStr("mock-jobber-access-token"),
    refresh_token=SecretStr("mock-jobber-refresh-token"),
    access_token_expires_at=None,
    scopes=[],
    metadata={"account_id": "mock-account-id"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("jobber"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
