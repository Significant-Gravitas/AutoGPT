from backend.sdk import BlockCostType, ProviderBuilder

# Autom bills 1 credit per successful request, whatever the engine; failed
# requests are free. On the Starter plan 1 credit is $0.001. Each block's
# run() reports that as provider_cost via merge_stats, billed at the
# platform's standard 150 credits per USD (see dataforseo/_config.py).
autom = (
    ProviderBuilder("autom")
    .with_description("Google, Bing, Brave, DuckDuckGo and Yahoo search results")
    .with_api_key("AUTOM_API_KEY", "Autom API Key")
    .with_base_cost(150, BlockCostType.COST_USD)
    .build()
)
