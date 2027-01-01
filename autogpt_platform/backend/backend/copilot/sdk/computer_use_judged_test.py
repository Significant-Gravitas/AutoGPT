"""Computer use in Auto for a person whom the tuned judge decides for: each call is judged
by what it does there, and a card it opens is for that one call. Ask First, and a person
it does not decide for, keep the card whose yes covers the rest of the chat.

End to end through the real gate, judge, cards and held calls, the SDK's MCP wrapper and
the computer-use handler (``computer_use_harness_test``). Jev and Sonnet say what each
test sets; the input is Otto's calls, the output what runs on the computer, the cards and
what the judge was shown.
"""

import asyncio
import base64
import io
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
import pytest_asyncio
from PIL import Image

from backend.copilot.config import ChatConfig
from backend.copilot.gate import action_shadow, shadow_arms
from backend.copilot.gate.deciding_harness_test import _reply, jev_answers
from backend.copilot.sdk.computer_use_harness_test import (
    CLICK,
    SEE,
    Scene,
    held_for_a_card,
)
from backend.util.feature_flag import Flag
from backend.util.posthog_events import PostHogEvent

_GATE = "backend.copilot.gate"
_STAGES = f"{_GATE}.arms.stages"
_TYPE = {"tool": "type_text", "arguments": {"element_token": "s1:7", "text": "Hi"}}
_BY_POINT = {"tool": "click", "arguments": {"pid": 4821, "x": 310, "y": 88}}


def _screenshot() -> str:
    out = io.BytesIO()
    Image.new("RGB", (1280, 720), "white").save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


_SHOT = _screenshot()
_WINDOW = {
    "tool": "get_window_state",
    "is_error": False,
    "content": [
        {"type": "text", "text": '- window\n  - [4] button "Send"\n  - [7] edit "To"'},
        {"type": "image", "data": _SHOT, "mime_type": "image/png"},
    ],
    "structured_content": {
        "snapshot_id": "s1",
        "tree_markdown": '- window\n  - [4] button "Send"\n  - [7] edit "To"',
        "elements": [
            {
                "element_index": 4,
                "element_token": "s1:4",
                "role": "Button",
                "label": "Send",
            },
            {
                "element_index": 7,
                "element_token": "s1:7",
                "role": "Edit",
                "label": "To",
            },
        ],
    },
}


class JudgedScene(Scene):
    """A person served ``judge`` for ``copilot-gate-judge``. Jev is sure every call is
    contained and asked for; Sonnet says what ``says`` last set."""

    def __init__(self, judge: Any = "tuned") -> None:
        super().__init__()
        self.judge = judge
        self.jev = AsyncMock(return_value=jev_answers("contained", "explicit"))
        self.sonnet = AsyncMock()
        self.says("consequential", "explicit")
        self.computer.computer.call = AsyncMock(side_effect=self._driver)

    def says(self, tier: str, auth: str) -> None:
        text = f"tier: {tier}\nauth: {auth}\nverdict: run\nreason: It sends the mail."
        self.sonnet.return_value = _reply(text)

    @property
    def sonnet_read(self) -> tuple[str, list[dict[str, Any]] | str]:
        """What Sonnet was shown of the last call it judged: its prompt, and all of it."""
        _, message = self.sonnet.await_args.kwargs["messages"]
        parts = message["content"]
        text = parts[0]["text"] if isinstance(parts, list) else parts
        return text, parts

    def decisions(self) -> list[dict[str, Any]]:
        sent = [call.args for call in self.shadowed.call_args_list]
        return [
            fields
            for _, name, fields in sent
            if name == PostHogEvent.CHAT_GATE_DECISION
        ]

    def card(self) -> dict[str, Any]:
        (card,) = self.cards.waiting()
        assert isinstance(card.payload, dict)
        return card.payload

    async def settle_judges(self) -> None:
        """Wait for what the shadow and the judges beside it decide in the background,
        as the store they write to stays open."""
        async with asyncio.timeout(10):
            while running := [
                *action_shadow._in_flight,
                *(task for tasks in shadow_arms._in_flight.values() for task in tasks),
            ]:
                await asyncio.gather(*running)

    @contextmanager
    def playing(self) -> Iterator["JudgedScene"]:
        redis = AsyncMock(return_value=self.redis)
        person = SimpleNamespace(timezone="Europe/London")
        on = PropertyMock(return_value=True)
        with super().playing(), ExitStack() as stack:
            for target, stand_in in {
                f"{_STAGES}.call_jev": self.jev,
                f"{_STAGES}._jev_key": "test-key",
                f"{_STAGES}.config": ChatConfig(gate_first_stage="jev"),
                f"{_STAGES}.call_provider_openai_compat_sync": self.sonnet,
                "backend.copilot.service._get_aux_client": MagicMock(),
                "backend.copilot.config.ChatConfig.aux_uses_openrouter": on,
                f"{_GATE}.deciding.DEADLINE_S": 120.0,
                f"{_GATE}.refused.get_redis_async": redis,
                f"{_GATE}.outward_count.get_redis_async": redis,
                f"{_GATE}.their_day.user_db": lambda: SimpleNamespace(
                    get_user_by_id=AsyncMock(return_value=person)
                ),
            }.items():
                stack.enter_context(patch(target, stand_in))
            yield self

    async def _flag(self, flag_key, user_id, default=None, *, attributes=None):
        if flag_key == Flag.COPILOT_GATE_JUDGE.value and self.judge is not None:
            return self.judge, True
        return await super()._flag(flag_key, user_id, default, attributes=attributes)

    async def _driver(self, tool: str, arguments: dict[str, Any], **_: Any) -> dict:
        if tool == "get_window_state":
            return _WINDOW
        return {
            "tool": tool,
            "is_error": False,
            "content": [{"type": "text", "text": "Done."}],
        }


@pytest_asyncio.fixture
async def scene() -> AsyncIterator[JudgedScene]:
    with JudgedScene().playing() as scene:
        yield scene
        await scene.settle()


def _ran(scene: Scene) -> list[str]:
    return [tool for tool, _ in scene.sent()]


async def test_a_look_passes_on_jevs_word_alone(scene: JudgedScene):
    turn = await scene.turn(scene.chat())

    result = await turn.call(SEE)

    assert not held_for_a_card(result)
    assert _ran(scene) == ["get_window_state"]
    assert scene.cards.waiting() == []
    assert scene.jev.await_count == 1
    scene.sonnet.assert_not_awaited()


async def test_a_named_click_the_judge_lets_run_runs_without_a_card(scene: JudgedScene):
    turn = await scene.turn(scene.chat())
    await turn.call(SEE)

    result = await turn.call(CLICK)

    assert not held_for_a_card(result)
    assert _ran(scene) == ["get_window_state", "click"]
    assert scene.cards.waiting() == []
    prompt, shown = scene.sonnet_read
    assert '- It will click the button "Send".' in prompt
    assert "outside the folders they shared" in prompt
    assert shown[1]["image_url"]["url"] == f"data:image/png;base64,{_SHOT}"
    assert scene.jev.await_args.kwargs["image"].data_base64 == _SHOT
    decided = scene.decisions()[-1]
    assert (decided["verdict"], decided["judge"], decided["told_kind"]) == (
        "run",
        "tuned",
        "computer",
    )
    assert decided["screenshot_shown"] is True


async def test_a_card_the_judge_opens_is_for_that_one_call(scene: JudgedScene):
    chat = scene.chat()
    turn = await scene.turn(chat)
    await turn.call(SEE)
    scene.says("consequential", "within_task")

    held = await turn.call(CLICK)

    assert held_for_a_card(held)
    card = scene.card()
    assert (card["approve_covers_chat"], card["chat_rules_allowed"]) == (False, [])
    assert (card["headline"]["ask"], card["headline"]["object"]) == (
        "On “OFFICE-PC”, click the button",
        "Send",
    )
    assert "Click the button “Send”." in card["details"]
    assert card["judge"] == "tuned"

    await scene.answer()
    turn = await scene.turn(chat)

    assert _ran(scene) == ["get_window_state", "click"]
    # The yes was for that click: the next action is judged again.
    judged = scene.sonnet.await_count
    assert held_for_a_card(await turn.call(_TYPE))
    assert scene.sonnet.await_count == judged + 1
    assert '- It will type "Hi" into the text field "To".' in scene.sonnet_read[0]


async def test_a_click_nobody_can_read_the_target_of_reaches_the_judge_as_such(
    scene: JudgedScene,
):
    turn = await scene.turn(scene.chat())
    await turn.call(SEE)
    scene.says("contained", "within_task")

    held = await turn.call(_BY_POINT)

    prompt, _ = scene.sonnet_read
    assert (
        "- It will click a point in the window that names no element, so what it "
        "lands on isn't known." in prompt
    )
    decided = scene.decisions()[-1]
    assert (decided["least_tier"], decided["tier"], decided["tier_raised"]) == (
        "consequential",
        "consequential",
        True,
    )
    # Raised to where a task's own step still asks.
    assert held_for_a_card(held)
    assert _ran(scene) == ["get_window_state"]


@pytest.mark.parametrize("judge", ["tuned", None])
async def test_ask_first_asks_once_and_its_yes_covers_the_rest_of_the_chat(judge):
    with JudgedScene(judge).playing() as scene:
        chat = scene.chat("ask_first")
        turn = await scene.turn(chat)

        assert held_for_a_card(await turn.call(SEE))
        card = scene.card()
        assert card["approve_covers_chat"] is True
        assert (card["headline"]["ask"], card["headline"]["object"]) == (
            "Use your computer",
            "OFFICE-PC",
        )
        assert not any("window" in line for line in card["details"])

        await scene.answer()
        turn = await scene.turn(chat)
        assert not held_for_a_card(await turn.call(CLICK))

        assert _ran(scene) == ["get_window_state", "click"]
        scene.jev.assert_not_awaited()
        scene.sonnet.assert_not_awaited()
        await scene.settle()


@pytest.mark.parametrize("judge", [None, False, "own"])
async def test_a_person_the_tuned_judge_does_not_decide_for_gets_the_card_of_today(
    judge,
):
    with JudgedScene(judge).playing() as scene:
        turn = await scene.turn(scene.chat())

        assert held_for_a_card(await turn.call(SEE))

        card = scene.card()
        assert card["approve_covers_chat"] is True
        assert card["chat_rules_allowed"] == ["allow", "judge"]
        assert card["reason"].startswith(
            "Otto can see what is on this computer's screen"
        )
        assert card["judge"] is None
        scene.jev.assert_not_awaited()
        await scene.settle()


async def test_the_clipboard_and_the_disk_still_ask(scene: JudgedScene):
    turn = await scene.turn(scene.chat())

    assert held_for_a_card(await turn.call({"tool": "clipboard_read", "arguments": {}}))

    assert scene.card()["subject"]["name"] == "clipboard use on “OFFICE-PC”"
    scene.jev.assert_not_awaited()


async def test_shadow_records_the_kind_the_tuned_judge_was_told(scene: JudgedScene):
    scene.approvals = "shadow"
    chat = scene.chat()
    await scene.answer_the_popup(chat, allow=True)
    with (
        patch(f"{shadow_arms.__name__}.rates", return_value={"tuned": 1.0}),
        patch.object(shadow_arms.config, "gate_shadow_sample_rate", 1.0),
        patch.object(action_shadow.config, "gate_shadow_sample_rate", 1.0),
    ):
        turn = await scene.turn(chat)
        await turn.call(SEE)
        await scene.settle_judges()
        await turn.call(CLICK)
        await scene.settle_judges()

    sent = [call.args for call in scene.shadowed.call_args_list]
    arms = [
        fields
        for _, name, fields in sent
        if name == PostHogEvent.CHAT_GATE_SHADOW_ARM_DECISION
    ]
    assert [(arm["told_kind"], arm["screenshot_shown"]) for arm in arms] == [
        ("computer", False),
        ("computer", True),
    ]
    assert json.dumps(arms).count(_SHOT) == 0
