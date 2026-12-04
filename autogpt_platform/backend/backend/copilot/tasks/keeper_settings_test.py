"""The keeper's two optional levels switch off on their own."""

import pytest

from backend.copilot.config import ChatConfig

_SWITCHES = ("CHAT_TASK_KEEPER_JEV_ENABLED", "CHAT_TASK_KEEPER_LLM_ENABLED")


@pytest.fixture(autouse=True)
def no_keeper_env(monkeypatch: pytest.MonkeyPatch):
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising=False)


def test_both_optional_levels_are_on_by_default():
    config = ChatConfig()

    assert (config.task_keeper_jev_enabled, config.task_keeper_llm_enabled) == (
        True,
        True,
    )


@pytest.mark.parametrize(
    "switch, expected",
    [
        ("CHAT_TASK_KEEPER_JEV_ENABLED", (False, True)),
        ("CHAT_TASK_KEEPER_LLM_ENABLED", (True, False)),
    ],
)
def test_each_optional_level_turns_off_alone(monkeypatch, switch, expected):
    monkeypatch.setenv(switch, "false")

    config = ChatConfig()

    assert (config.task_keeper_jev_enabled, config.task_keeper_llm_enabled) == (
        expected
    )


def test_the_keeper_has_a_bounded_budget():
    config = ChatConfig()

    assert config.task_keeper_timeout_s > config.task_keeper_jev_timeout_s > 0
    assert config.task_keeper_packet_max_bytes > config.task_keeper_message_max_chars
    assert 0 < config.task_keeper_jev_min_probability < 1


def test_one_jev_call_and_one_model_call_fit_in_a_keeper_run():
    config = ChatConfig()

    outer = 0.5 + 1.0  # the margins each call waits past its own timeout
    assert config.task_keeper_timeout_s > (
        config.task_keeper_jev_timeout_s + config.task_keeper_llm_timeout_s + outer
    )
