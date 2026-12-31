"""What a card says in plain words about the code that a call runs, for a person who can't
read code.

One more model call, as the card opens, whoever asks for the card: a judge, a rule or the
mode. It is shown the code, the files that the code runs and where it runs, and nothing of
the chat (``code_summary_input``). Its words go on the card, as an automatic summary that
can be wrong, and nowhere else: not to the assistant, whom a text in the code may be after,
and not to analytics.

Sonnet refuses to look at some code. That is the code a person most needs to hear about,
so Haiku, which does look, is asked then.
"""

import asyncio
import hashlib
import logging
import re
import time
from functools import partial
from pathlib import Path
from typing import Any, Literal

from openai import APITimeoutError
from pydantic import BaseModel, ConfigDict

from backend.copilot.config import ChatConfig
from backend.copilot.credit_billing import wait_for_cost
from backend.copilot.model import ChatSession
from backend.copilot.sharing.redaction import _redact_secret_keys
from backend.copilot.token_tracking import persist_and_record_usage
from backend.util.llm.prompt_refusal import is_prompt_refused

from .arms.stages import ask_claude, aux_model, usage_of
from .code_arguments import code_and_others
from .code_summary_input import WORDS, of_the_call
from .executed_files import RunFiles
from .passwords import has_a_key, repeats_a_key
from .subject import Subject

logger = logging.getLogger(__name__)
config = ChatConfig()
# The calls under way. A task that nothing refers to can be dropped before it is done.
_under_way: set[asyncio.Task[Any]] = set()

PROMPT = (Path(__file__).parent / "code_summary_prompt.txt").read_text(encoding="utf-8")
# A card waits this long for them, and opens without them past that.
TIMEOUT_S = 5.0
# What Sonnet refuses can be scrambled, and takes longer to make out.
SECOND_LOOK_S = 8.0
# A reply that comes after that is paid for all the same, so it is waited for in the
# background: less long than a turn on credits waits for its last costs.
_PAID_FOR_S = 40.0
_EFFORT = "low"
_MAX_TOKENS = 2_000
# Of code that is longer, or read only in part, a summary would tell of a part.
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
    files: RunFiles | None,
    user_id: str,
    session: ChatSession,
) -> Summary | None:
    """None for a call that runs no code: its card shows what it does."""
    code, others = code_and_others(_redact_secret_keys(args), subject)
    if code != code_and_others(args, subject)[0]:
        # What stands under a secret's name is shown to no model, so it would tell of a part.
        return Summary(missing="withheld")
    if not code:
        return None
    files = files or RunFiles()
    prompt = of_the_call(code, others, subject, files)
    chars = sum(len(text) for _, text in code)
    if files.cut or files.too_many or len(prompt) > _MOST_CHARS:
        return Summary(missing="too_long", code_chars=chars)
    started = time.monotonic()
    answer = await _asked(prompt, user_id, session)
    ms = round((time.monotonic() - started) * 1000)
    return answer.model_copy(update={"ms": ms, "code_chars": chars})


async def _asked(prompt: str, user_id: str, session: ChatSession) -> Summary:
    """The second model writes the words wherever the first's can't be shown, also those
    that ``_read`` drops: its own have to pass the same."""
    said_by = partial(_said_by, prompt=prompt, user_id=user_id, session=session)
    first = await said_by(config.gate_tuned_llm_model, timeout_s=TIMEOUT_S)
    if first.words or first.missing == "timeout":
        return first
    second = await said_by(config.gate_second_look_model, timeout_s=SECOND_LOOK_S)
    return (second if second.words else first).model_copy(update={"second_look": True})


async def _said_by(
    model: str, *, prompt: str, timeout_s: float, user_id: str, session: ChatSession
) -> Summary:
    call = asyncio.create_task(_paid_reply(model, prompt, user_id, session))
    _under_way.add(call)
    call.add_done_callback(_under_way.discard)
    wait_for_cost(call)
    try:
        async with asyncio.timeout(timeout_s):
            reply = await asyncio.shield(call)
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
    if choice.finish_reason == "length":
        # Its last line can end in the middle of what it says.
        return Summary(missing="unparsed")
    return _read(choice.message.content or "", prompt)


async def _paid_reply(
    model: str, prompt: str, user_id: str, session: ChatSession
) -> Any:
    """Its cost is on record once this is done. No card that stops waiting ends it: the
    provider writes, and bills, the whole of a reply that is not streamed."""
    reply = await ask_claude(
        PROMPT,
        prompt,
        model=model,
        effort=_EFFORT,
        max_tokens=_MAX_TOKENS,
        timeout_s=_PAID_FOR_S,
    )
    await _log_cost(model, reply, user_id, session)
    return reply


async def _log_cost(model: str, reply: Any, user_id: str, session: ChatSession) -> None:
    """As the person's own use, or their team's, like that of the rest of their run."""
    try:
        usage = usage_of(reply)
        await persist_and_record_usage(
            session=None,
            user_id=user_id,
            prompt_tokens=usage.input_tokens or 0,
            completion_tokens=usage.output_tokens or 0,
            log_prefix="[approval_card]",
            cost_usd=usage.cost_usd,
            model=aux_model(model),
            provider=config.aux_provider_label,
            chat_session_id_override=session.session_id,
            expert_id=session.expert_id,
            org_id=session.organization_id,
        )
    except Exception:
        logger.warning("The cost of a card's plain words is not logged", exc_info=True)


def _read(text: str, shown: str) -> Summary:
    """The three lines, and nothing that is not one of them. ``shown``: what the model was."""
    said = [line.partition(":") for line in text.strip().splitlines() if line.strip()]
    lines = {label.strip().lower(): _plain(value) for label, _, value in said}
    if list(lines) != list(LINE_CHARS) or len(said) != len(LINE_CHARS):
        return Summary(missing="unparsed")
    if not all(lines.values()) or any(map(has_a_key, lines.values())):
        return Summary(missing="unparsed")
    if repeats_a_key("\n".join(lines.values()), shown):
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
