"""Credentials for the AI/ML API Tools blocks.

They share the ``aiml_api`` provider with the model blocks, which
``blocks/_static_provider_configs.py`` declares: building it here with
``with_api_key`` would add a second platform key, ``aiml_api-default``.
"""

from typing import Literal

from backend.data.model import APIKeyCredentials, CredentialsField, CredentialsMetaInput
from backend.sdk import ProviderName, SecretStr

AimlCredentialsInput = CredentialsMetaInput[
    Literal[ProviderName.AIML_API], Literal["api_key"]
]


def aiml_credentials_field() -> AimlCredentialsInput:
    return CredentialsField(
        description="Your own AI/ML API key, from aimlapi.com/app/keys. Runs are "
        "paid from that account's balance."
    )


TEST_CREDENTIALS = APIKeyCredentials(
    id="c66aeb03-f621-48ce-ade0-b1079807f19c",
    provider="aiml_api",
    api_key=SecretStr("mock-aiml-api-key"),
    title="Mock AI/ML API key",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}
