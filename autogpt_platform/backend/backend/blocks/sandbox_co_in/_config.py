"""Sandbox.co.in's provider and the credentials its blocks share."""

from backend.sdk import (
    CredentialsMetaInput,
    ProviderBuilder,
    ProviderName,
    SchemaField,
    SecretStr,
    UserPasswordCredentials,
)

# Each business connects its own Sandbox account, so no server environment
# variable is read: a key spends that account's wallet credits.
sandbox_co_in = (
    ProviderBuilder("sandbox_co_in")
    .with_description("India GST, PAN and income tax lookups")
    .with_supported_auth_types("user_password")
    .build()
)

# The username holds the API key and the password the API secret.
SandboxCredentials = UserPasswordCredentials


def sandbox_credentials_field() -> CredentialsMetaInput:
    """Every Sandbox block's credentials input: one key and secret cover them all."""
    return sandbox_co_in.credentials_field(
        title="Sandbox.co.in API key and secret",
        description=(
            "In Sandbox's console, open Settings > API Keys. Enter the API key as "
            "the username and the API secret as the password. A live key "
            "(key_live_...) looks up real records and spends the account's "
            "credits; a test key (key_test_...) is free but only answers the "
            "examples in Sandbox's API reference."
        ),
    )


def accept_cached_field() -> bool:
    """The input for Sandbox's `x-accept-cache`, where an API offers it."""
    return SchemaField(
        default=False,
        advanced=True,
        description="Accept an answer Sandbox kept from an earlier lookup: faster, "
        "but it may be out of date",
    )


TEST_CREDENTIALS = UserPasswordCredentials(
    id="1788a6bd-ea2f-4b00-9f4b-9ca5c2aaca56",
    provider="sandbox_co_in",
    title="Mock Sandbox.co.in test key",
    username=SecretStr("key_test_mock"),
    password=SecretStr("secret_test_mock"),  # pragma: allowlist secret
)
TEST_CREDENTIALS_INPUT = CredentialsMetaInput(
    provider=ProviderName("sandbox_co_in"),
    id=TEST_CREDENTIALS.id,
    type=TEST_CREDENTIALS.type,
    title=TEST_CREDENTIALS.title,
).model_dump(mode="json")
