from backend.sdk import BlockCostType, ProviderBuilder

# Users connect their own HeyGen API key, and HeyGen bills the video to their
# HeyGen account. The platform has no HeyGen key to offer, so the blocks cost
# no credits.
heygen = (
    ProviderBuilder("heygen")
    .with_description("AI avatar video generation")
    .with_supported_auth_types("api_key")
    .with_base_cost(0, BlockCostType.RUN)
    .build()
)
