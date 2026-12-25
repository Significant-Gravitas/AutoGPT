from backend.sdk import ProviderBuilder

# Vendor quotas vary by account and endpoint, not a fixed platform base cost.
anysearch = (
    ProviderBuilder("anysearch")
    .with_description(
        "AI-native web search, parallel search, URL extraction "
        "and domain catalog discovery"
    )
    .with_api_key("ANYSEARCH_API_KEY", "AnySearch API Key")
    .build()
)
