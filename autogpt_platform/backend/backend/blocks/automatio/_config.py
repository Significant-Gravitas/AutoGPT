from backend.sdk import ProviderBuilder

# Automatio bills the owner of the API key in its own credits, and these blocks
# run on the user's key, so no platform base cost is registered.
automatio = (
    ProviderBuilder("automatio")
    .with_description("Web search and page reading for agents")
    .with_api_key("AUTOMATIO_API_KEY", "Automatio API Key")
    .build()
)
