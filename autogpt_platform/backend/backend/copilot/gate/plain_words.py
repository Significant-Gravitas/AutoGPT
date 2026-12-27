"""What a card says in plain words about the code that a call runs, for a person who can't
read code.

One more model call, as the card opens, whoever asks for the card: a judge, a rule or the
mode. It is shown the code, the files that the code runs or may load and where it runs, and
nothing of the chat (``plain_words_input``). Its words go on the card, as
an automatic summary that can be wrong, and nowhere else: not to the assistant, whom a
text in the code may be after, and not to analytics.

Sonnet refuses to look at some code. That is the code a person most needs to hear about,
so Haiku, which does look, is asked then.
"""

import asyncio
import hashlib
import logging
import re
import time
from pathlib import Path
from typing import Any, Literal

from openai import APITimeoutError
from pydantic import BaseModel, ConfigDict

from backend.copilot.config import ChatConfig
from backend.copilot.sharing.redaction import _redact_secret_keys
from backend.util.llm.prompt_refusal import is_prompt_refused

from .arms.stages import ask_claude
from .code_arguments import code_and_others
from .executed_files import RunFiles
from .local_pc import LocalPC
from .passwords import has_a_key, repeats_a_key
from .plain_words_input import WORDS, of_the_call, of_what_changed
from .subject import Subject

logger = logging.getLogger(__name__)
config = ChatConfig()

PROMPT = (Path(__file__).parent / "plain_words_prompt.txt").read_text(encoding="utf-8")
# A card waits this long for them, and opens without them past that.
TIMEOUT_S = 5.0
# What Sonnet refuses can be scrambled, and takes longer to make out.
SECOND_LOOK_S = 8.0
_EFFORT = "low"
_MAX_TOKENS = 2_000
# Of code that is longer, or that was read only in part, a summary would tell of a part of
# it. What changed since the chat began is kept to a length where it is read.
_MOST_CHARS = 60_000
# The three lines, and the most that a card has room for of each.
LINE_CHARS = {"title": 90, "does": 360, "undo": 200}
# Whether it is safe is not for a summary of it to say. Some of these words can be about
# something else, and a card without a summary is no worse than one that vouches.
_VOUCHES = re.compile(
    r"\b(safe|safely|harmless|risk-free|no risk|trusted|don't worry|recommend\w*"
    r"|you should|you can approve)\b",
    re.IGNORECASE,
)
# What the models are told besides the call, and what drops an answer.
MEASURED = "\0".join([PROMPT, WORDS, _VOUCHES.pattern])
# Changes with anything that changes what a card says, so that a readout can keep them
# apart.
VERSION = hashlib.sha256(
    "\0".join(
        [
            *(MEASURED, _EFFORT),
            *(config.gate_tuned_llm_model, config.gate_second_look_model),
        ]
    ).encode()
).hexdigest()[:12]

# Why a card has none.
Missing = Literal[
    "timeout", "failed", "refused", "unparsed", "vouched", "too_long", "withheld"
]


class PlainWords(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    does: str
    undo: str

    def lines(self) -> list[str]:
        return [self.title, self.does, self.undo]


class Summary(BaseModel):
    """The words, or why there are none."""

    model_config = ConfigDict(frozen=True)

    words: PlainWords | None = None
    missing: Missing | None = None
    # Haiku was asked too, as Sonnet gave none.
    second_look: bool = False
    # How long the card waited, and for how much code.
    ms: int = 0
    code_chars: int = 0


async def summarized(
    args: dict[str, Any],
    subject: Subject | None,
    pc: LocalPC | None,
    files: RunFiles | None,
) -> Summary | None:
    """None for a call that runs no code: its card shows what it does. ``pc``: the
    person's own computer, for a command there."""
    code, others = code_and_others(_redact_secret_keys(args), subject)
    if not code:
        # What stands under a secret's name is shown to no model, but the card says so.
        is_withheld = bool(code_and_others(args, subject)[0])
        return Summary(missing="withheld") if is_withheld else None
    files = files or RunFiles()
    prompt = of_the_call(code, others, subject, pc, files)
    chars = sum(len(text) for _, text in code)
    if files.cut or files.too_many or len(prompt) > _MOST_CHARS:
        return Summary(missing="too_long", code_chars=chars)
    if files.changed:
        prompt += "\n\n" + of_what_changed(files.changed)
    started = time.monotonic()
    answer = await _asked(prompt)
    if answer.words and repeats_a_key("\n".join(answer.words.lines()), prompt):
        answer = Summary(missing="unparsed", second_look=answer.second_look)
    ms = round((time.monotonic() - started) * 1000)
    return answer.model_copy(update={"ms": ms, "code_chars": chars})


async def _asked(prompt: str) -> Summary:
    first = await _said_by(config.gate_tuned_llm_model, prompt, TIMEOUT_S)
    if first.words or first.missing == "timeout":
        return first
    second = await _said_by(config.gate_second_look_model, prompt, SECOND_LOOK_S)
    return (second if second.words else first).model_copy(update={"second_look": True})


async def _said_by(model: str, prompt: str, timeout_s: float) -> Summary:
    try:
        async with asyncio.timeout(timeout_s):
            reply = await ask_claude(
                PROMPT,
                prompt,
                model=model,
                effort=_EFFORT,
                max_tokens=_MAX_TOKENS,
                timeout_s=timeout_s,
            )
    except (TimeoutError, APITimeoutError):
        return Summary(missing="timeout")
    except Exception as error:
        if is_prompt_refused(error):
            return Summary(missing="refused")
        logger.warning("A card opens without plain words", exc_info=True)
        return Summary(missing="failed")
    choice = reply.choices[0] if reply.choices else None
    if choice is None or choice.finish_reason == "content_filter":
        return Summary(missing="refused" if choice else "failed")
    return _read(choice.message.content or "")


def _read(text: str) -> Summary:
    """The three lines, and nothing that is not one of them."""
    said = [line.partition(":") for line in text.strip().splitlines() if line.strip()]
    lines = {label.strip().lower(): _plain(value) for label, _, value in said}
    if list(lines) != list(LINE_CHARS) or len(said) != len(LINE_CHARS):
        return Summary(missing="unparsed")
    if not all(lines.values()) or any(map(has_a_key, lines.values())):
        return Summary(missing="unparsed")
    if any(_VOUCHES.search(line.replace("’", "'")) for line in lines.values()):
        return Summary(missing="vouched")
    return Summary(
        words=PlainWords(
            **{key: _cut(lines[key], most) for key, most in LINE_CHARS.items()}
        )
    )


def _plain(text: str) -> str:
    """One line, with no link in it (``check_words``)."""
    return " ".join(text.replace("](", "] (").split()).strip("*`")


def _cut(text: str, most: int) -> str:
    return text if len(text) <= most else text[: most - 1] + "…"
