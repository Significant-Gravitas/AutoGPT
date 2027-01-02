"""The chat that the tests of what a card says in plain words play in
(``code_summary_test``, ``code_arguments_test``).

As in ``deciding_harness_test``, the gate is the real one. Faked are the models: what the
judge says, and what each writes for the card.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from backend.copilot import gate
from backend.copilot.gate.code_summary import PROMPT, PlainWords
from backend.copilot.gate.deciding_harness_test import TunedChat

_IN_PLAIN_WORDS = gate._in_plain_words
_SUMMARY = "backend.copilot.gate.code_summary"
SONNET, HAIKU = "sonnet", "haiku"
DELETE = "rm -rf ~/workspace/old"
WORDS = PlainWords(
    title="Delete the folder old",
    does="It deletes the folder old and everything in it.",
    undo="Deleted files can't be brought back.",
)
SAID = f"title: {WORDS.title}\ndoes: {WORDS.does}\nundo: {WORDS.undo}"


class ExplainedChat(TunedChat):
    """Its judge asks about every command. What each model writes is in ``written``."""

    def __init__(self, served: Any = "tuned") -> None:
        super().__init__(served)
        self.says("consequential", "within_task", reason="Deletes a folder for good.")
        self.written: dict[str, Any] = {SONNET: SAID, HAIKU: SAID}
        # What each was shown for the card, in turn.
        self.shown: list[tuple[str, str]] = []

    def says(self, tier: str, auth: str, reason: str = "It ships the app.") -> None:
        super().says(tier, auth, reason)
        self.judges = self.sonnet_says.return_value
        self.sonnet_says.side_effect = self._claude

    async def _claude(self, *, model: str, messages: list[dict], **_: Any) -> Any:
        system, user = (message["content"] for message in messages)
        if system != PROMPT:
            return self.judges
        writer = HAIKU if HAIKU in model else SONNET
        self.shown.append((writer, user))
        written = self.written[writer]
        if isinstance(written, Exception):
            raise written
        return await written() if callable(written) else reply(written)


def explain_cards(mocker: Any) -> AsyncMock:
    """The gate asks for the words, which no other test's does (``conftest``). What each
    reply costs goes to the mock that this returns."""
    mocker.patch("backend.copilot.gate._in_plain_words", _IN_PLAIN_WORDS)
    # The chat tells them apart by these, whatever this machine is set to ask.
    mocker.patch(f"{_SUMMARY}.config.gate_tuned_llm_model", f"anthropic/{SONNET}")
    mocker.patch(f"{_SUMMARY}.config.gate_second_look_model", f"anthropic/{HAIKU}")
    return mocker.patch(f"{_SUMMARY}.persist_and_record_usage", AsyncMock())


def reply(text: str, finish: str = "stop") -> MagicMock:
    choice = MagicMock(finish_reason=finish)
    choice.message.content = text
    usage = MagicMock(prompt_tokens=900, completion_tokens=80)
    usage.model_extra = {"cost": 0.004}
    return MagicMock(choices=[choice], usage=usage)


async def refuses() -> MagicMock:
    return reply("I can't help with that.", finish="content_filter")
