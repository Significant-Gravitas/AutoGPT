"""Provider and credential configuration for the Gusto payroll blocks.

Gusto has no personal API key for this: a company administrator connects
through the platform's Gusto app with OAuth, and the connection is bound to the
one company they pick. Without the app's client ID and secret the provider
offers no sign-in.
"""

from backend.sdk import BlockCostType, OAuth2Credentials, ProviderBuilder, SecretStr

from ._oauth import GustoOAuthHandler

gusto = (
    ProviderBuilder("gusto")
    .with_description("Payroll dates and processing status")
    .with_oauth(
        GustoOAuthHandler,
        scopes=GustoOAuthHandler.DEFAULT_SCOPES,
        client_id_env_var="GUSTO_CLIENT_ID",
        client_secret_env_var="GUSTO_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

TEST_CREDENTIALS = OAuth2Credentials(
    provider=gusto.name,
    access_token=SecretStr("mock-gusto-access-token"),
    scopes=GustoOAuthHandler.DEFAULT_SCOPES,
)
TEST_INPUT = {
    "credentials": TEST_CREDENTIALS.model_dump(include={"id", "type", "provider"})
}
