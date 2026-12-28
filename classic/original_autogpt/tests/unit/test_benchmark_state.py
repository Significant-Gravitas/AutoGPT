"""The benchmark skips finished challenges, unless their preset has changed since."""

import json
from pathlib import Path

from direct_benchmark.models import ChallengeResult, ModelConfig
from direct_benchmark.state import StateManager

OLD = ModelConfig(name="claude", smart_llm="claude-old", fast_llm="claude-fast")
NEW = ModelConfig(name="claude", smart_llm="claude-new", fast_llm="claude-fast")
OTHER = ModelConfig(name="openai", smart_llm="gpt", fast_llm="gpt")


def finish_a_challenge(state: StateManager, preset: ModelConfig) -> None:
    state.mark_completed(
        ChallengeResult(
            config_name=f"one_shot/{preset.name}", challenge_name="ReadFile"
        )
    )


def test_only_results_of_changed_presets_are_reset(tmp_path: Path) -> None:
    state = StateManager(tmp_path)
    state.reset_changed_presets([OLD, OTHER])
    finish_a_challenge(state, OLD)
    finish_a_challenge(state, OTHER)

    assert StateManager(tmp_path).reset_changed_presets([OLD, OTHER]) == 0
    assert StateManager(tmp_path).reset_changed_presets([NEW, OTHER]) == 1

    state = StateManager(tmp_path)
    assert state.list_configs() == {"one_shot/openai"}
    assert state.reset_changed_presets([NEW, OTHER]) == 0


def test_results_without_a_recorded_preset_are_reset_once(tmp_path: Path) -> None:
    state = StateManager(tmp_path)
    finish_a_challenge(state, OLD)
    saved = json.loads(state.state_file.read_text())
    del saved["presets"]
    state.state_file.write_text(json.dumps(saved))

    assert StateManager(tmp_path).reset_changed_presets([OLD]) == 1

    state = StateManager(tmp_path)
    finish_a_challenge(state, OLD)
    assert state.reset_changed_presets([OLD]) == 0
