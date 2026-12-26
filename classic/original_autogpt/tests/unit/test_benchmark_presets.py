import pytest
from pydantic import TypeAdapter

from direct_benchmark.__main__ import get_default_model
from direct_benchmark.models import MODEL_PRESETS
from forge.llm.providers import CHAT_MODELS, ModelName

KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "GROQ_API_KEY")


@pytest.mark.parametrize("key", KEYS)
def test_there_are_default_models_for_every_api_key(
    key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, "x")

    preset = MODEL_PRESETS[get_default_model()]

    provider = CHAT_MODELS[TypeAdapter(ModelName).validate_python(preset.smart_llm)]
    assert key.startswith(provider.provider_name.upper())
