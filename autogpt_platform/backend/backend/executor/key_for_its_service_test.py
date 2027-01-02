from typing import Any

import pytest

from backend.blocks import load_all_blocks
from backend.blocks.codex import CodeGenerationBlock, CodexExecutionTransport
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.blocks.orchestrator import ExecutionMode, OrchestratorBlock
from backend.data.graph import Node
from backend.data.model import CredentialsFieldInfo, CredentialsMetaInput

from .key_for_its_service import for_another_service


def _asks(
    block_id: str, field: CredentialsFieldInfo, provider: Any, values: dict[str, Any]
) -> str | None:
    connection: CredentialsMetaInput = CredentialsMetaInput(
        id="any", provider=provider, type=next(iter(field.supported_types))
    )
    return for_another_service(Node(block_id=block_id), field, connection, values)


def test_every_step_whose_service_hangs_on_another_input():
    """Whoever's the key is, the platform's too: only which service it is for counts."""
    asked = 0
    for cls in load_all_blocks().values():
        block = cls()
        for field in block.input_schema.get_credentials_fields_info().values():
            mapping = field.discriminator_mapping or {}
            for chosen, service in mapping.items():
                values = {str(field.discriminator): chosen}
                assert _asks(block.id, field, service, values) is None
                for other in set(mapping.values()) - {service}:
                    said = _asks(block.id, field, other, values)
                    assert said and said.startswith("“"), (block.name, chosen, other)
                    asked += 1
    assert asked


def _field(block: Any) -> CredentialsFieldInfo:
    return block().input_schema.get_credentials_fields_info()["credentials"]


@pytest.mark.parametrize("model", ["no-such-model", ["a", "list"], 7])
def test_a_model_that_there_is_none_of_isnt_judged(model: Any):
    field = _field(AITextGeneratorBlock)
    values = {"model": model}
    assert _asks(AITextGeneratorBlock().id, field, "openai", values) is None


def test_what_the_step_leaves_to_the_block_counts():
    field = _field(AITextGeneratorBlock)
    default = AITextGeneratorBlock.Input.model_fields["model"].default
    service = LLMModel(default).metadata.provider
    other = next(each for each in field.provider if each != service)
    assert _asks(AITextGeneratorBlock().id, field, service, {}) is None
    assert _asks(AITextGeneratorBlock().id, field, other, {})


@pytest.mark.parametrize(
    "mode, provider, taken",
    [
        (ExecutionMode.EXTENDED_THINKING, "open_router", True),
        (ExecutionMode.EXTENDED_THINKING, "openai", False),
        (ExecutionMode.BUILT_IN, "open_router", False),
    ],
)
def test_the_orchestrators_agent_sdk_takes_openrouter_for_claude(
    mode: ExecutionMode, provider: str, taken: bool
):
    claude = next(model for model in LLMModel if model.metadata.provider == "anthropic")
    values = {"model": claude.value, "execution_mode": mode.value}
    said = _asks(OrchestratorBlock().id, _field(OrchestratorBlock), provider, values)
    assert (said is None) is taken


def test_where_the_way_to_run_decides():
    values = {"transport": CodexExecutionTransport.CODEX_APP_SERVER.value}
    said = _asks(
        CodeGenerationBlock().id, _field(CodeGenerationBlock), "openai", values
    )
    assert said and "model" not in said
    assert "the step's connection is to OpenAI" in said
    assert "or set the step to use OpenAI." in said
