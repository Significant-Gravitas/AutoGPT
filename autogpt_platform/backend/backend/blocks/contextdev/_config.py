from backend.sdk import ProviderBuilder

# No base cost: the blocks run without a key, or on the user's own. A platform
# key from CONTEXTDEV_API_KEY is refused at run time, because "contextdev" isn't
# in RUNNABLE_SDK_DEFAULT_PROVIDERS. Set a cost here before adding it there.
ContextDevProvider = (
    ProviderBuilder("contextdev")
    .with_description("Search the web and scrape pages into Markdown with Context.dev.")
    .with_api_key("CONTEXTDEV_API_KEY", "Context.dev API Key")
    .build()
)
