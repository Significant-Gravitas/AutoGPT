"""Shared provider and credential configuration for the Instagram blocks.

Professional (business and creator) accounts connect through the platform's Meta app
with OAuth. Without the app's ID, secret and login configuration the provider offers
no sign-in, and load_all_blocks() leaves the blocks out.
"""

import logging
import os

from backend.sdk import (
    BlockCostType,
    CredentialsMetaInput,
    OAuth2Credentials,
    Provider,
    ProviderBuilder,
    ProviderName,
    SchemaField,
    SecretStr,
)

from ._oauth import (
    CONFIG_ID_ENV_VAR,
    SCOPES,
    InstagramOAuthHandler,
    InstagramScope,
)

logger = logging.getLogger(__name__)


def _build_provider() -> Provider:
    builder = (
        ProviderBuilder("instagram")
        .with_description("Posts, comments, private replies and direct messages")
        .with_base_cost(1, BlockCostType.RUN)
    )
    if os.getenv(CONFIG_ID_ENV_VAR):
        builder.with_oauth(
            InstagramOAuthHandler,
            scopes=SCOPES,
            client_id_env_var="INSTAGRAM_CLIENT_ID",
            client_secret_env_var="INSTAGRAM_CLIENT_SECRET",  # pragma: allowlist secret
        )
    else:
        logger.warning(f"Instagram has no sign-in: {CONFIG_ID_ENV_VAR} is not set")
    return builder.build()


instagram = _build_provider()

InstagramCredentials = OAuth2Credentials
InstagramCredentialsInput = CredentialsMetaInput


def instagram_credentials_field(*scopes: InstagramScope) -> InstagramCredentialsInput:
    return instagram.credentials_field(
        description="Your Instagram business or creator account",
        required_scopes={scope.value for scope in (InstagramScope.BASIC, *scopes)},
    )


def instagram_account_field() -> str:
    return SchemaField(
        description="Handle of the account to use, such as @mapleflorist. Only needed "
        "when your connection covers more than one",
        default="",
        advanced=True,
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="0f6d6c1c-95f1-4d1f-8d4b-3c5f3f0b7a52",
    provider="instagram",
    title="@mapleflorist",
    username="17841400000000001",
    access_token=SecretStr("mock-instagram-access-token"),
    access_token_expires_at=None,
    scopes=SCOPES,
    metadata={"accounts": [{"id": "17841400000000001", "username": "mapleflorist"}]},
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("instagram"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
