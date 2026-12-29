"""Shared provider and credential configuration for the Instagram blocks.

A professional (business or creator) account connects through the platform's Meta
app with OAuth. Without the app's ID and secret the provider offers no sign-in, and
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

from ._oauth import SCOPES, InstagramOAuthHandler, InstagramScope

instagram = (
    ProviderBuilder("instagram")
    .with_description("Posts, comments, private replies and direct messages")
    .with_oauth(
        InstagramOAuthHandler,
        scopes=SCOPES,
        client_id_env_var="INSTAGRAM_CLIENT_ID",
        client_secret_env_var="INSTAGRAM_CLIENT_SECRET",  # pragma: allowlist secret
    )
    .with_base_cost(1, BlockCostType.RUN)
    .build()
)

InstagramCredentials = OAuth2Credentials
InstagramCredentialsInput = CredentialsMetaInput


def instagram_credentials_field(*scopes: InstagramScope) -> InstagramCredentialsInput:
    return instagram.credentials_field(
        description="Your Instagram business or creator account",
        required_scopes={scope.value for scope in (InstagramScope.BASIC, *scopes)},
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="0f6d6c1c-95f1-4d1f-8d4b-3c5f3f0b7a52",
    provider="instagram",
    title="@mapleflorist",
    username="17841400000000001",
    access_token=SecretStr("mock-instagram-access-token"),
    refresh_token=SecretStr("mock-instagram-access-token"),
    access_token_expires_at=None,
    scopes=SCOPES,
    metadata={"account_id": "17841400000000001", "username": "mapleflorist"},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("instagram"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
