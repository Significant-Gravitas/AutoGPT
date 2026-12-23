import os

from luxor_ai import AsyncClient

from backend.sdk import APIKeyCredentials, BlockCostType, ProviderBuilder, SecretStr


def _api_key_env_var() -> str:
    if not os.getenv("LUXOR_API_KEY") and os.getenv("TENKI_API_KEY"):
        return "TENKI_API_KEY"
    return "LUXOR_API_KEY"


luxor = (
    ProviderBuilder("luxor")
    .with_description("Luxor ephemeral cloud sandboxes for secure code execution")
    .with_api_key(_api_key_env_var(), "Luxor API Key")
    .with_base_cost(1, BlockCostType.SECOND, cost_divisor=10)
    .build()
)

TEST_CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="luxor",
    title="Mock Luxor API Key",
    api_key=SecretStr("mock-luxor-api-key"),
    expires_at=None,
)

TEST_CREDENTIALS_INPUT = {
    "id": TEST_CREDENTIALS.id,
    "provider": TEST_CREDENTIALS.provider,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}


def create_client(credentials: APIKeyCredentials) -> AsyncClient:
    api_key = credentials.api_key.get_secret_value().strip()
    if not api_key:
        raise ValueError("A Luxor API key is required")
    return AsyncClient(auth_token=api_key, timeout=30)
