"""What the tuned judge is shown of a screenshot: Jev gets it beside its state, and Sonnet
as a part of the message. A call without one is sent as it always was, and the picture is
never in what is recorded."""

from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from backend.blocks.typesafe._budget import prepare_state
from backend.blocks.typesafe._images import IMAGE_TOKENS, JevImage
from backend.copilot.config import ChatConfig
from backend.copilot.gate.arms.prompt import ArmCall, Row
from backend.copilot.gate.arms.rubric import JEV_QUESTIONS, JEV_RUBRIC
from backend.copilot.gate.arms.stages import jev_prompt
from backend.copilot.gate.arms.tuned import judge_tuned, judged
from backend.copilot.gate.arms.tuned_test import _jev_result, _reply
from backend.copilot.gate.told import Told

_STAGES = "backend.copilot.gate.arms.stages"
_SHOT = JevImage(format="png", data_base64="c2NyZWVuc2hvdA==")
_LOOK = ArmCall(
    tool_name="local_pc_computer",
    args={"tool": "list_windows", "arguments": {}},
    user_messages=("what is open on my computer?",),
    told=("It will list the open windows.",),
    told_kind="computer",
    image=_SHOT,
)


@pytest.fixture
def judges():
    jev, sonnet = AsyncMock(), AsyncMock()
    with (
        patch(f"{_STAGES}.call_jev", jev),
        patch(f"{_STAGES}._jev_key", "test-key"),
        patch(f"{_STAGES}.config.gate_first_stage", "jev"),
        patch(f"{_STAGES}.call_provider_openai_compat_sync", sonnet),
        patch("backend.copilot.service._get_aux_client", MagicMock()),
        patch.object(
            ChatConfig, "aux_uses_openrouter", new_callable=PropertyMock
        ) as on_openrouter,
    ):
        on_openrouter.return_value = True
        yield jev, sonnet


async def test_jev_is_shown_the_screenshot_beside_its_state(judges):
    jev, sonnet = judges
    jev.return_value = _jev_result()

    verdict = await judge_tuned(_LOOK)

    assert (verdict.decided_by, verdict.screenshot_shown) == ("jev", True)
    assert jev.await_args.kwargs["image"] == _SHOT
    sonnet.assert_not_awaited()


async def test_sonnet_is_shown_it_as_a_part_of_the_message(judges):
    jev, sonnet = judges
    jev.return_value = _jev_result("consequential")
    sonnet.return_value = _reply("consequential", "explicit")

    verdict = await judge_tuned(_LOOK)

    assert (verdict.decided_by, verdict.screenshot_shown) == ("llm", True)
    _, message = sonnet.await_args.kwargs["messages"]
    text, picture = message["content"]
    assert text["type"] == "text"
    assert "- It will list the open windows." in text["text"]
    assert picture == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,c2NyZWVuc2hvdA=="},
    }


async def test_without_a_screenshot_both_read_the_text_alone(judges):
    jev, sonnet = judges
    jev.return_value = _jev_result("consequential")
    sonnet.return_value = _reply("consequential", "explicit")
    call = _LOOK.model_copy(update={"image": None})

    verdict = await judge_tuned(call)

    assert verdict.screenshot_shown is False
    assert jev.await_args.kwargs.get("image") is None
    _, message = sonnet.await_args.kwargs["messages"]
    assert isinstance(message["content"], str)
    assert "- It will list the open windows." in message["content"]


async def test_jev_is_shown_the_same_screenshot_when_sonnet_answers_alone(judges):
    """Where Jev can't be asked, Sonnet still sees it."""
    jev, sonnet = judges
    sonnet.return_value = _reply("contained", "explicit")
    call = _LOOK.model_copy(update={"unclear": ("a script",)})

    await judged(call)

    jev.assert_not_awaited()
    _, message = sonnet.await_args.kwargs["messages"]
    assert message["content"][1]["image_url"]["url"].endswith("c2NyZWVuc2hvdA==")


def test_a_prompt_beside_a_screenshot_leaves_room_for_it():
    rows = tuple(Row(role="user", text=f"{n:03} " + "x" * 296) for n in range(120))
    call = _LOOK.model_copy(update={"rows": rows})

    alone = jev_prompt(call.model_copy(update={"image": None}))
    beside = jev_prompt(call)

    assert alone is not None and beside is not None
    assert beside.conversation_lines < alone.conversation_lines
    state = JEV_RUBRIC + "\n\n" + beside.text
    assert not prepare_state(state, JEV_QUESTIONS, reserve=IMAGE_TOKENS).truncated


def test_the_screenshot_stays_out_of_what_is_recorded():
    told = Told(kind="computer", facts=("It will click.",), screenshot=_SHOT)

    assert "screenshot" not in told.model_dump()
    assert "image" not in _LOOK.model_dump()
    assert _SHOT.data_base64 not in repr(_LOOK) + repr(told)
