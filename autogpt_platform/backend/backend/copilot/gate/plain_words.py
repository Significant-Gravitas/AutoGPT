"""Plain words from what a model wrote: a part of the task's title, from its
``title`` argument or its prompt, and whether a line it wrote for the
customer says nothing of how the platform runs the work."""

import re
from typing import Any

from backend.copilot.tasks.words import card_line, trim_words

_MAX_TITLE_CHARS = 60
# A part of the task's title, as the tool's schema asks for it.
_TITLE_WORDS = 8
# What a prompt holds that names how the platform runs the work, not the
# work: code, a file reference, a block or tool reference, a tool it is run
# through, an id.
_PROMPT_IDS = re.compile(
    r"`[^`]*`|@@agptfile:\S+|\b(?:block|tool):\S+|\bvia\s+run_\w+"
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
# Words a customer never reads on a card, and tool names ("web_fetch").
_PLATFORM_WORDS = re.compile(
    r"\b(?:subtasks?|blocks?|sandbox(?:es)?)\b|\w_\w", re.IGNORECASE
)
# Where an id was taken out, and the word that led to it ("Use block:...").
_CUT = "\x00"
_LED_TO_CUT = re.compile(
    rf"\b(?:use|using|call|run|via|with|in|from|on|through|see)\s+(?:{_CUT}\s*)+",
    re.IGNORECASE,
)
# What is left leading a sentence once its tool is out ("to find" -> "find").
_LEAD_LEFT_BARE = re.compile(r"^(?:please\s+)?(?:to|then|and)\s+", re.IGNORECASE)
_HEADINGS = re.compile(r"^\s*#.*$", re.MULTILINE)
_PERSONA = re.compile(r"(?:you are|you're|act as|your role)\b", re.IGNORECASE)
_SPACE_BEFORE_MARK = re.compile(r"\s+([,.;:!?])")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def sub_work_title(args: dict[str, Any]) -> str | None:
    """A part of the task as its card names it: the call's ``title`` when it
    reads as a card line, cut to 8 words and 60 characters; else the first
    sentence of its prompt without ids, code or tool names; None when
    neither leaves a plain line. A call without a title still runs: the SDK
    drops ``required`` from the schema and the baseline engine does not
    check it."""
    title = args.get("title")
    if isinstance(title, str) and (line := _title_line(title)):
        return line
    prompt = args.get("prompt")
    return _prompt_title(prompt) if isinstance(prompt, str) else None


def _prompt_title(prompt: str) -> str | None:
    """The prompt's first sentence that is not a persona ("You are a..."),
    with what names how the work runs taken out, and the words that only
    led to it ("Use block:... to find" reads "Find")."""
    text = _PROMPT_IDS.sub(_CUT, _HEADINGS.sub(" ", prompt)).replace("**", "")
    text = _LED_TO_CUT.sub(" ", text).replace(_CUT, " ")
    plain = _SPACE_BEFORE_MARK.sub(r"\1", " ".join(text.split()))
    sentences = (s for s in _SENTENCE_END.split(plain) if not _PERSONA.match(s))
    first = _LEAD_LEFT_BARE.sub("", next(sentences, "").lstrip(" ,.;:"))
    return _title_line(first[:1].upper() + first[1:])


def plain_line(text: str, max_chars: int) -> str | None:
    """*text* as one card line that says nothing of how the platform runs the
    work (an id, code, a tool name, block, sandbox or subtask); None when it
    does, or ``card_line`` refuses it."""
    if _PROMPT_IDS.search(text) or _PLATFORM_WORDS.search(text):
        return None
    return card_line(text, max_chars)


def _title_line(text: str) -> str | None:
    words = text.split()
    line = " ".join(words[:_TITLE_WORDS])
    if len(words) > _TITLE_WORDS:
        line = f"{line.rstrip(',.;:')}…"
    line = trim_words(line, _MAX_TITLE_CHARS).rstrip(".").rstrip()
    return plain_line(line, _MAX_TITLE_CHARS)
