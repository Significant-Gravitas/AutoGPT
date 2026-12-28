"""Shared provider and credential configuration for the Clover blocks.

A business connects through the platform's Clover app with OAuth. Without the
app's ID and secret the provider offers no sign-in, and load_all_blocks()
leaves the blocks out. Clover takes no scopes at sign-in: a connection gets the
permissions ticked on the app in Clover's developer dashboard.
"""

from backend.integrations.oauth.server_scoped import SERVER_METADATA_KEY
from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

from ._oauth import CloverOAuthHandler
from ._regions import NORTH_AMERICA

clover = (
    ProviderBuilder("clover")
    .with_description("Shop and restaurant orders, sales, customers and stock")
    .with_oauth(
        CloverOAuthHandler,
        client_id_env_var="CLOVER_CLIENT_ID",
        client_secret_env_var="CLOVER_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

CloverCredentials = OAuth2Credentials
CloverCredentialsInput = CredentialsMetaInput


def clover_credentials_field() -> CloverCredentialsInput:
    """Every Clover block's credentials input: one connection covers them all."""
    return clover.credentials_field(
        description="Your Clover business; each location connects on its own"
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="ac83362d-7695-40ea-bd96-0a07d1fc00bb",
    provider="clover",
    title="Mock Clover business",
    username="MOCKMERCHANT1",
    access_token=SecretStr("mock-clover-access-token"),
    refresh_token=SecretStr("mock-clover-refresh-token"),
    access_token_expires_at=None,
    scopes=[],
    metadata={SERVER_METADATA_KEY: NORTH_AMERICA, "merchant_id": "MOCKMERCHANT1"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("clover"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
