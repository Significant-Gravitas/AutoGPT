"""Shared provider, credential and input configuration for the Facebook blocks.

A business connects its Pages through the platform's Meta app with OAuth. Without the
app's ID, secret and login configuration the provider offers no sign-in, and
load_all_blocks() leaves the blocks out.
"""

import logging
import os

from backend.sdk import (
    BlockCostType,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    OAuth2Credentials,
    Provider,
    ProviderBuilder,
    ProviderName,
    SchemaField,
    SecretStr,
)

from ._oauth import CONFIG_ID_ENV_VAR, SCOPES, FacebookOAuthHandler, FacebookScope

logger = logging.getLogger(__name__)

MAX_FIRST_CHECK_HOURS = 90 * 24


def _build_provider() -> Provider:
    builder = (
        ProviderBuilder("facebook")
        .with_description("Leads, Messenger conversations and comments for your Page")
        .with_base_cost(1, BlockCostType.RUN)
    )
    if os.getenv(CONFIG_ID_ENV_VAR):
        builder.with_oauth(
            FacebookOAuthHandler,
            scopes=SCOPES,
            client_id_env_var="FACEBOOK_CLIENT_ID",
            client_secret_env_var="FACEBOOK_CLIENT_SECRET",  # pragma: allowlist secret
        )
    else:
        logger.warning(f"Facebook has no sign-in: {CONFIG_ID_ENV_VAR} is not set")
    return builder.build()


facebook = _build_provider()

FacebookCredentials = OAuth2Credentials
FacebookCredentialsInput = CredentialsMetaInput


def facebook_credentials_field(*scopes: FacebookScope) -> FacebookCredentialsInput:
    # Every block needs these two to get the Page's own token.
    needed = (FacebookScope.SHOW_PAGES, FacebookScope.READ_PAGE, *scopes)
    return facebook.credentials_field(
        description="The business portfolio that has your Facebook Page",
        required_scopes={scope.value for scope in needed},
    )


def facebook_page_field() -> str:
    return SchemaField(
        description="Name or ID of the Page to use. Only needed when your connection "
        "covers more than one",
        default="",
        advanced=True,
    )


def handled_ids_field(output: str) -> list[str]:
    """`output` is the block's output whose IDs it can leave out."""
    return SchemaField(
        description=f"The `{output}` of each one that was handled already, to leave "
        "it out. For a run that stopped before it could save its checkpoint",
        default_factory=list,
        advanced=True,
    )


class NewItemsInput(BlockSchemaInput):
    """What every block that returns only what is new asks for."""

    checkpoint: str = SchemaField(
        description="The `checkpoint` that the last check returned. Empty on the "
        "first one",
        default="",
        advanced=False,
    )
    limit: int = SchemaField(
        description="Most to return at once. The rest come with the next check",
        default=50,
        ge=1,
        le=500,
    )
    first_check_hours: int = SchemaField(
        description="How many hours back to look when there is no checkpoint",
        default=24,
        ge=1,
        le=MAX_FIRST_CHECK_HOURS,
    )
    page: str = facebook_page_field()


class NewItemsOutput(BlockSchemaOutput):
    checkpoint: str = SchemaField(
        description="Where this check ended. Save it once everything it returned is "
        "handled, and give it to the next check. Until then the same ones come again"
    )
    has_more: bool = SchemaField(
        description="True when the limit left some out. Check again with the new "
        "checkpoint to get them"
    )


TEST_CREDENTIALS = OAuth2Credentials(
    id="b8752a17-f29d-42b1-9af3-65508444fe22",
    provider="facebook",
    title="Maple Florist",
    username="101",
    access_token=SecretStr("mock-facebook-access-token"),
    access_token_expires_at=None,
    scopes=SCOPES,
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("facebook"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
