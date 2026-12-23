import json
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from backend.blocks import llm

EXPECTED_FORMAT = {"key": "description"}
OBJECT = {"key": "value"}


@pytest.mark.parametrize("force_json_output", [False, True])
@pytest.mark.parametrize(
    "list_result,rejected,accepted",
    [
        (False, [], OBJECT),
        (False, [OBJECT], OBJECT),
        (True, "", [OBJECT]),
        (True, "", []),
    ],
)
async def test_an_answer_of_the_wrong_shape_is_asked_for_again(
    list_result: bool, rejected: Any, accepted: Any, force_json_output: bool
):
    """One object is expected without `list_result`, a list of them with it."""
    outputs, llm_call = await _run(
        [rejected, accepted], list_result, force_json_output, retry=3
    )

    assert outputs["response"] == accepted
    assert llm_call.await_count == 2
    feedback = llm_call.await_args.kwargs["prompt"][-1]["content"]
    assert f"Expected an object, but got {type(rejected)}" in feedback


@pytest.mark.parametrize("force_json_output", [False, True])
@pytest.mark.parametrize("answer", [[], [OBJECT]])
async def test_the_block_fails_when_every_answer_is_a_list(
    answer: list[Any], force_json_output: bool
):
    with pytest.raises(RuntimeError, match="valid JSON object"):
        await _run([answer] * 2, False, force_json_output, retry=2)


async def _run(
    answers: list[Any], list_result: bool, force_json_output: bool, retry: int
) -> tuple[dict[str, Any], AsyncMock]:
    """Run the block on a model that gives *answers* in turn."""
    block = llm.AIStructuredResponseGeneratorBlock()
    tag_id = block.get_collision_proof_output_tag_id(EXPECTED_FORMAT)
    texts = [json.dumps(answer) for answer in answers]
    if not force_json_output:
        texts = [f'<json_output id="{tag_id}">{t}</json_output>' for t in texts]
    llm_call = AsyncMock(
        side_effect=[
            llm.LLMResponse(
                raw_response="",
                prompt=[],
                response=text,
                tool_calls=None,
                prompt_tokens=0,
                completion_tokens=0,
                reasoning=None,
            )
            for text in texts
        ]
    )
    input_data = llm.AIStructuredResponseGeneratorBlock.Input(
        prompt="Test prompt",
        expected_format=EXPECTED_FORMAT,
        list_result=list_result,
        force_json_output=force_json_output,
        model=llm.DEFAULT_LLM_MODEL,
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
        retry=retry,
    )
    with patch.object(block, "llm_call", llm_call):
        outputs = {
            name: value
            async for name, value in block.run(
                input_data, credentials=llm.TEST_CREDENTIALS
            )
        }
    return outputs, llm_call
