import pytest
from pydantic import SecretStr

from forge.llm.providers.llamafile.llamafile import (
    LlamafileCredentials,
    LlamafileTokenizer,
)


@pytest.mark.parametrize(
    "api_base", ["http://localhost:8081/v1", "http://localhost:8081/v1/"]
)
def test_tokenizer_url_keeps_the_port(api_base: str) -> None:
    credentials = LlamafileCredentials(api_base=SecretStr(api_base))

    assert (
        LlamafileTokenizer(credentials)._tokenizer_base_url == "http://localhost:8081"
    )
