from backend.sdk import ProviderBuilder

# AnySearch sets its own tiers (https://www.anysearch.com/docs/usage-and-rate-limits);
# charges are on the user's AnySearch account, separate from AutoGPT platform
# billing, so this provider registers no base_cost and its blocks report no
# provider_cost. Platform-side cost accounting is unchanged.
anysearch = (
    ProviderBuilder("anysearch")
    .with_description(
        "AI-native web search, parallel search, URL extraction "
        "and domain catalog discovery"
    )
    .with_api_key("ANYSEARCH_API_KEY", "AnySearch API Key")
    .build()
)
