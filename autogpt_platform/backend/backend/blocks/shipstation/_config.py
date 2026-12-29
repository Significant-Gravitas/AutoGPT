"""ShipStation's provider and the credentials its blocks share."""

from backend.sdk import APIKeyCredentials, CredentialsMetaInput, ProviderBuilder

# Each shop pastes its own key, so no server environment variable is read: a
# shared key would buy every shop's labels on one account.
shipstation = (
    ProviderBuilder("shipstation")
    .with_description("Compare shipping rates, buy and void labels, track packages")
    .with_supported_auth_types("api_key")
    .build()
)

ShipStationCredentials = APIKeyCredentials
TEST_CREDENTIALS = shipstation.get_test_credentials()
TEST_CREDENTIALS_INPUT = TEST_CREDENTIALS.model_dump(include={"id", "type", "provider"})


def shipstation_credentials_field() -> CredentialsMetaInput:
    return shipstation.credentials_field(
        title="ShipStation V2 API key",
        description=(
            "Needs a ShipStation Standard or Premium plan, and only the account "
            "owner can make the key: Settings > Account > API Settings, version "
            "V2. The key expires after 3, 6 or 12 months. An account has one "
            "active V2 key, so making a new one can cut off another tool that "
            "uses the old one."
        ),
    )
