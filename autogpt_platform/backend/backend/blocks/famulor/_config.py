"""Shared configuration for all Famulor blocks."""

from backend.sdk import ProviderBuilder

# Famulor bills calls to the workspace that owns the API key, so there is no
# per-run platform cost to pass through here.
famulor = (
    ProviderBuilder("famulor")
    .with_description("AI voice agents for inbound and outbound phone calls")
    # Users enter their own workspace key. No env-backed default credential:
    # the platform refuses "famulor-default", and a shared key would place
    # billable calls in the operator's workspace.
    .with_managed_api_key()
    .build()
)

TEST_CREDENTIALS = famulor.get_test_credentials()

TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}
