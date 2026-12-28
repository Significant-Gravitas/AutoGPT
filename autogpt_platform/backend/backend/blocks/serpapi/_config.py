from backend.sdk import ProviderBuilder

# Runs use the user's own SerpApi key, so the provider registers no base_cost.
# Each block records SEARCH_USD (see _api.py) as provider_cost for the
# platform's cost log.
serpapi = (
    ProviderBuilder("serpapi")
    .with_description(
        "Google results pages and other search engines as structured JSON"
    )
    .with_api_key("SERPAPI_API_KEY", "SerpApi API Key")
    .build()
)
