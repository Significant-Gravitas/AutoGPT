"""Shared provider and credential configuration for TinyFish blocks."""

from backend.sdk import APIKeyCredentials, ProviderBuilder, SecretStr

# Users connect their own key: tinyfish isn't in RUNNABLE_SDK_DEFAULT_PROVIDERS,
# so a platform "tinyfish-default" key is refused.
tinyfish = (
    ProviderBuilder("tinyfish")
    .with_description("Web search, page fetching and browser automation for AI agents")
    .with_api_key("TINYFISH_API_KEY", "TinyFish API Key")
    .build()
)

TEST_CREDENTIALS = APIKeyCredentials(
    id="3f8b2c1e-6d4a-4f7b-9c2e-8a1d5e7f9b30",
    provider="tinyfish",
    api_key=SecretStr("mock-tinyfish-api-key"),
    title="Mock TinyFish API key",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}
