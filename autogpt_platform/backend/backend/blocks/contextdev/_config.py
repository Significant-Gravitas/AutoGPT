from backend.sdk import ProviderBuilder

ContextDevProvider = (
    ProviderBuilder("contextdev")
    .with_description("Search the web and scrape pages into Markdown with Context.dev.")
    .with_api_key("CONTEXTDEV_API_KEY", "Context.dev API Key")
    .build()
)
