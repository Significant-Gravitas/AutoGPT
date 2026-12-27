"""The chat that the tests of what a card says in plain words play in
(``plain_words_test``, ``code_arguments_test``).

As in ``deciding_harness_test``, the gate is the real one. Faked are the models: what the
judge says, and what each writes for the card.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from backend.copilot import gate
from backend.copilot.gate.deciding_harness_test import TunedChat
from backend.copilot.gate.plain_words import PROMPT, PlainWords

_IN_PLAIN_WORDS = gate._in_plain_words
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
        self.judges = self.sonnet_says.return_value
        self.sonnet_says = AsyncMock(side_effect=self._claude)
        self.written: dict[str, Any] = {SONNET: SAID, HAIKU: SAID}
        # What each was shown for the card, in turn.
        self.shown: list[tuple[str, str]] = []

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


def explain_cards(mocker: Any) -> None:
    """The gate asks for the words, which no other test's does (``conftest``)."""
    mocker.patch("backend.copilot.gate._in_plain_words", _IN_PLAIN_WORDS)


def reply(text: str, finish: str = "stop") -> MagicMock:
    choice = MagicMock(finish_reason=finish)
    choice.message.content = text
    return MagicMock(choices=[choice])


async def refuses() -> MagicMock:
    return reply("I can't help with that.", finish="content_filter")
