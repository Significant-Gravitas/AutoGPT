"""The keeper's two optional levels switch off on their own."""

import pytest
from pydantic import ValidationError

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


def test_one_task_s_slowest_levels_fit_in_a_run_with_level_1_s_reserve_left():
    config = ChatConfig()

    worst = 2 * config.task_keeper_jev_wait_s + config.task_keeper_llm_wait_s
    assert config.task_keeper_jev_wait_s > config.task_keeper_jev_timeout_s
    assert config.task_keeper_llm_wait_s > config.task_keeper_llm_timeout_s
    assert worst <= config.task_keeper_timeout_s - config.task_keeper_level1_reserve_s
    assert config.task_keeper_level1_reserve_s > 0


@pytest.mark.parametrize(
    "setting",
    [
        {"task_keeper_llm_timeout_s": 30.0},
        {"task_keeper_jev_timeout_s": 9.0},
        {"task_keeper_timeout_s": 10.0},
        {"task_keeper_level1_reserve_s": 19.0},
    ],
)
def test_call_timeouts_that_do_not_fit_a_run_are_refused(setting):
    with pytest.raises(ValidationError, match="task keeper"):
        ChatConfig(**setting)


@pytest.mark.parametrize(
    "setting",
    [
        {"task_keeper_step_window": 120},
        {"task_keeper_message_max_chars": 100_000},
        {"task_keeper_action_max_chars": 100_000},
    ],
)
def test_packet_settings_have_an_upper_bound(setting):
    with pytest.raises(ValidationError):
        ChatConfig(**setting)


def test_the_level_3_switch_says_the_model_never_words_an_open_task():
    described = ChatConfig.model_fields["task_keeper_llm_enabled"].description or ""

    assert "where it stands" not in described
    assert "never" in described and "open task" in described
