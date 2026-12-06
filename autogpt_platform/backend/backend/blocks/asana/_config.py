"""Shared provider and credential configuration for Asana blocks."""

from backend.sdk import (
    APIKeyCredentials,
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    ProviderBuilder,
    ProviderName,
    SecretStr,
)

from ._oauth import AsanaOAuthHandler

SCOPES = AsanaOAuthHandler.DEFAULT_SCOPES

# A personal access token works on every plan with no app to register; OAuth is
# offered only where the platform has an Asana app's client id and secret.
asana = (
    ProviderBuilder("asana")
    .with_description("Tasks, projects and sections")
    .with_api_key("ASANA_API_KEY", "Asana Personal Access Token")
    .with_oauth(
        AsanaOAuthHandler,
        scopes=SCOPES,
        client_id_env_var="ASANA_CLIENT_ID",
        client_secret_env_var="ASANA_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

AsanaCredentials = OAuth2Credentials | APIKeyCredentials
AsanaCredentialsInput = CredentialsMetaInput

TEST_CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="asana",
    api_key=SecretStr("mock-asana-token"),
    title="Mock Asana token",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("asana"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
