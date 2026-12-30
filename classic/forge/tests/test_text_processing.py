from unittest.mock import AsyncMock, MagicMock

import pytest

from forge.content_processing.text import split_text, summarize_text
from forge.llm.providers.schema import AssistantChatMessage


class WordTokenizer:
    """Counts one token per word, and gives up if the text is never fully split."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, text: str) -> list[str]:
        self.calls += 1
        assert self.calls < 100, "split_text is not making progress"
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


@pytest.mark.parametrize("length", [49, 50, 51, 99, 100, 101, 150])
def test_split_text_handles_a_sentence_around_the_maximum_length(length: int):
    words = [f"word{i}" for i in range(length)]

    chunks = [
        chunk
        for chunk, _ in split_text(
            " ".join(words),
            max_chunk_length=50,
            tokenizer=WordTokenizer(),
            with_overlap=False,
        )
    ]

    assert " ".join(chunks).split() == words
    assert all(len(chunk.split()) <= 50 for chunk in chunks)


async def test_text_of_exactly_the_maximum_length_takes_one_request():
    provider = MagicMock()
    provider.get_token_limit.return_value = 600  # 550 of these are set aside
    provider.count_tokens.side_effect = lambda text, _: len(text.split())
    provider.get_tokenizer.return_value = WordTokenizer()
    provider.create_chat_completion = AsyncMock(
        return_value=MagicMock(
            parsed_result=None, response=AssistantChatMessage(content="A summary")
        )
    )

    summary, _ = await summarize_text("word " * 50, provider, MagicMock())

    assert summary == "A summary"
    provider.create_chat_completion.assert_awaited_once()
