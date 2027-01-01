"""CallRail's provider and the credentials its blocks share."""

from backend.sdk import APIKeyCredentials, CredentialsMetaInput, ProviderBuilder

# Each business pastes its own key, so no server environment variable is read:
# a key reaches everything the person who made it can see.
callrail = (
    ProviderBuilder("callrail")
    .with_description("See which marketing makes customers call, and qualify leads")
    .with_supported_auth_types("api_key")
    .build()
)

CallRailCredentials = APIKeyCredentials
TEST_CREDENTIALS = callrail.get_test_credentials()
TEST_CREDENTIALS_INPUT = TEST_CREDENTIALS.model_dump(include={"id", "type", "provider"})


def callrail_credentials_field() -> CredentialsMetaInput:
    return callrail.credentials_field(
        title="CallRail API key",
        description=(
            "In CallRail, open Integrations > Data Access > API Keys and create "
            "an API v3 key. It sees every account and company you can see. To let "
            "workflows add notes, tags and lead scores, turn on Allow Writes for "
            "the key."
        ),
    )
