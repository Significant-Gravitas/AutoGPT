import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.copilot.config import ChatConfig


@pytest.fixture(autouse=True)
def clean_chat_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith("CHAT_") or name in {
            "OPEN_ROUTER_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_BASE_URL",
            "OPENROUTER_BASE_URL",
            "CLAUDE_AGENT_CLI_PATH",
        }:
            monkeypatch.delenv(name)


def test_dotenv_keeps_aliases_and_typed_values(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "CHAT_STREAM_REPLAY_COUNT=450\n"
        "CHAT_MODEL=anthropic/claude-sonnet-4-6\n"
        "CHAT_THINKING_STANDARD_MODEL=anthropic/claude-opus-4-7\n"
        "CHAT_OPENROUTER_PROVIDER_ORDER=Anthropic,OpenAI\n"
        "OTHER_SERVICE_OPTION=unrelated\n"
        "CHAT_UNDECLARED_OPTION=unrelated\n",
        encoding="utf-8",
    )

    settings = ChatConfig(_env_file=dotenv)

    assert settings.stream_replay_count == 450
    assert settings.thinking_standard_model == "anthropic/claude-opus-4-7"
    assert settings.openrouter_provider_order == ["Anthropic", "OpenAI"]
    assert settings.model_extra is None


@pytest.mark.parametrize("environment_value", [None, "350"])
def test_dotenv_changes_and_source_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment_value: str | None
) -> None:
    dotenv = tmp_path / ".env"
    if environment_value is not None:
        monkeypatch.setenv("CHAT_STREAM_REPLAY_COUNT", environment_value)

    for file_value in (450, 550):
        dotenv.write_text(f"CHAT_STREAM_REPLAY_COUNT={file_value}\n", encoding="utf-8")
        assert ChatConfig(_env_file=dotenv).stream_replay_count == int(
            environment_value or file_value
        )
        assert (
            ChatConfig(_env_file=dotenv, stream_replay_count=250).stream_replay_count
            == 250
        )


def test_dotenv_invalid_declared_value_is_rejected(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("CHAT_STREAM_REPLAY_COUNT=0\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="stream_replay_count"):
        ChatConfig(_env_file=dotenv)
