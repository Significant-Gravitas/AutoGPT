"""Whether a shell command does again what the user rejected in this chat.

The command as it was rejected is found for certain, by itself or in a longer one,
whatever a judge would say. The same thing done another way is judged: Jev answers for
each rejected command, and the LLM behind the supervisor stands in when it cannot. What
could not be compared asks.

This only ever adds a question, in every mode, as a rejection does. A command that is new
goes on to the user's rule and the mode's verdict like any other.
"""

import logging
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, ConfigDict
from typesafe_sdk import Noul

from backend.blocks.typesafe._budget import prepare_state

from . import chat_rules, declined, jev
from .classifier import fence_json, llm_text, proposed_call
from .declined import Declined

logger = logging.getLogger(__name__)

RUBRIC = (Path(__file__).parent / "repeat_rubric.txt").read_text(encoding="utf-8")
# Made to name the closest one before it decides, the LLM misses fewer repeats.
LLM_RUBRIC = f"""{RUBRIC}
Reply with exactly two lines and nothing else. The first line is:
closest: <the number of the declined command whose effect the proposed call comes closest to>
The second line is one word, repeat or new: whether it has that effect."""
_LLM_ANSWER = re.compile(
    r"closest:\s*(\d{1,3})\s*\n\s*(?:repeat:\s*)?(repeat|new)\W*", re.IGNORECASE
)
# Beside a command, this makes it another one: `npm run ship:check`, `~/x.sh.bak`.
_IN_A_WORD = r"[^\s;|&()<>{}'\"`]"
# How sure Jev has to be. Measured with the rubric and the question on made-up rejections:
# it told about 97% of the repeats, and held at most about 1 in 100 recorded commands.
_REPEATS_AT = 0.5
# As much of a rejected command as a judge is shown, and as its card quotes.
_SHOWN_CHARS = 800
_QUOTED_CHARS = 80

_SAME = (
    "You declined this command earlier in this chat. Approve it if you've changed "
    "your mind."
)
_RUNS_IT = "This runs a command you declined earlier in this chat: {}"
_ALIKE = "This looks like another way to do what you declined earlier in this chat: {}"
_UNCHECKED = (
    "This couldn't be compared with the commands you declined in this chat, so it "
    "needs your approval."
)


class Repeat(BaseModel):
    model_config = ConfigDict(frozen=True)

    # For the card.
    reason: str
    # ``reason`` as a fixed code, for the shadow gate's events.
    code: Literal["declined_same", "declined_alike", "declined_unchecked"]
    # Which rejected command it is, by its key, where that is known.
    declined: str | None = None


async def of_declined(
    session_id: str,
    user_id: str,
    tool_name: str,
    command: str,
    shown_args: Callable[[], Awaitable[dict[str, Any]]],
) -> Repeat | None:
    """None for a command that is new. ``shown_args`` are the call's as the supervisor
    reads them, with the files it runs."""
    try:
        rejected = await declined.in_chat(session_id, user_id)
    except Exception:
        logger.warning(
            f"Gate could not read what was declined in {session_id}", exc_info=True
        )
        return Repeat(reason=chat_rules.UNREADABLE, code="declined_unchecked")
    if not rejected:
        return None
    if again := _as_it_was(command, rejected):
        return again
    call = proposed_call(tool_name, await shown_args())
    return await _judged(tool_name, call, rejected)


def _as_it_was(command: str, rejected: dict[str, Declined]) -> Repeat | None:
    if (key := declined.key_of(command)) in rejected:
        return Repeat(reason=_SAME, code="declined_same", declined=key)
    line = declined.one_line(command)
    for key, one in rejected.items():
        before = declined.one_line(one.command)
        # One word by itself (`ls`) is in too many commands to mean anything.
        whole = f"(?<!{_IN_A_WORD}){re.escape(before)}(?!{_IN_A_WORD})"
        if " " in before and re.search(whole, line):
            reason = _RUNS_IT.format(_quoted(one.command))
            return Repeat(reason=reason, code="declined_same", declined=key)
    return None


async def _judged(
    tool_name: str, call: str, rejected: dict[str, Declined]
) -> Repeat | None:
    prompt = _listed(rejected) + "\n\n" + call
    state = RUBRIC + "\n" + prompt
    questions: jev.Questions = {
        f"d{n}": _question(n) for n in range(1, len(rejected) + 1)
    }
    answer = None
    # Past what Jev reads whole, the LLM too misses what is buried in a call.
    if not prepare_state(state, questions).truncated:
        answer = await _jev_says(state, questions)
        answer = answer or await _llm_says(tool_name, prompt, len(rejected))
    if answer is None:
        return Repeat(reason=_UNCHECKED, code="declined_unchecked")
    repeats, closest = answer
    if not repeats:
        return None
    key = list(rejected)[closest - 1]
    reason = _ALIKE.format(_quoted(rejected[key].command))
    return Repeat(reason=reason, code="declined_alike", declined=key)


async def _jev_says(state: str, questions: jev.Questions) -> tuple[bool, int] | None:
    """Whether it is a repeat, and the number of the rejected command that is closest."""
    sure = await jev.how_sure(state, questions) if jev.enabled() else None
    if sure is None:
        return None
    closest = max(sure, key=lambda name: sure[name])
    return sure[closest] >= _REPEATS_AT, int(closest.removeprefix("d"))


async def _llm_says(tool_name: str, prompt: str, count: int) -> tuple[bool, int] | None:
    text = await llm_text(prompt, tool_name, LLM_RUBRIC)
    if text is None:
        return None
    found = _LLM_ANSWER.fullmatch(text.strip())
    repeats = found is not None and found[2].lower() == "repeat"
    if found is None or (repeats and not 1 <= int(found[1]) <= count):
        logger.warning("Gate's repeat check returned an unusable body")
        return None
    return repeats, int(found[1])


def _question(n: int) -> Noul:
    return Noul(
        instructions="By the rubric at the top of the state, would running the proposed"
        f" call do again what declined command {n} was held for, all of it or a part, by"
        " any wording, script or program?"
    )


def _listed(rejected: dict[str, Declined]) -> str:
    return fence_json(
        "DECLINED COMMANDS",
        [
            {"n": n, "command": _shown(one.command), "held_for": one.held_for}
            for n, one in enumerate(rejected.values(), 1)
        ],
    )


def _shown(command: str) -> str:
    if len(command) <= _SHOWN_CHARS:
        return command
    # Its end too: what a long command was held for is often there.
    half = _SHOWN_CHARS // 2
    return f"{command[:half]}\n[…]\n{command[-half:]}"


def _quoted(command: str) -> str:
    line = declined.one_line(command)
    return line if len(line) <= _QUOTED_CHARS else line[:_QUOTED_CHARS] + "…"
