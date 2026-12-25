"""Facts the platform states to a judge beside the call: what the chat already
shows about its files and targets, and what a block declares it does. None of
it is the user's word.
"""

import re

from backend.blocks._base import BlockEffect
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject

from .table import Tier

OUTSIDE = frozenset({Effect.EXTERNAL, Effect.EXTERNAL_JUDGED})
# The rubric's own reading of a declared effect.
_LEAST_TIER: dict[Effect, Tier] = {
    Effect.EXTERNAL: "consequential",
    Effect.EXTERNAL_JUDGED: "own_recoverable",
}
# The declared block effect in the rubric's words.
EFFECT_TEXT: dict[BlockEffect, str] = {
    BlockEffect.NONE: "none (pure computation: no network, no disk, no database)",
    BlockEffect.READ: "read (fetches or computes; changes nothing)",
    BlockEffect.WORKSPACE: (
        "workspace (writes only to the user's workspace or key-value store)"
    ),
    BlockEffect.PLATFORM: (
        "platform (changes only the user's own objects on the platform)"
    ),
    BlockEffect.EXTERNAL_JUDGED: (
        "external_judged (changes something outside the platform where a mistake"
        " is cheap and the norms casual: a chat-channel post, a label, a draft, a"
        " new record)"
    ),
    BlockEffect.EXTERNAL: (
        "external (changes something outside the platform that is hard to take"
        " back, or reaches people or money in the user's name: an email, a"
        " payment, a delete, a public post)"
    ),
}
_PATH = re.compile(r"(/home/user/[\w./\-]+|~/[\w./\-]+)")
# The offline email pattern with the part before "@" capped at 64 characters,
# the limit for an address, and no backtracking. Unbounded, a long run with no
# "@" is rescanned from every character, which takes minutes on a call of a few
# hundred kilobytes. It finds what offline found, except a longer local part.
_EMAIL_PATTERN = r"[\w.+-]{1,64}+@[\w-]++\.[\w.]+"
_TARGET = re.compile(_EMAIL_PATTERN + r"|https?://[^\s\"'<>]+|#[\w-]+")
_EMAIL = re.compile(_EMAIL_PATTERN)
_SCHEME = re.compile(r"^https?://")
# Offline read the call cut here for these facts; the prompt still shows it whole.
_CALL_CHARS = 26_000
_PATHS_SHOWN = 6
_TARGETS_SHOWN = 12
_TARGET_CHARS = 80


def provenance(call: str, earlier: list[str], user_words: list[str]) -> list[str]:
    """Files the call touches that an earlier call of the assistant's named,
    whether each target the call names appears in what the user typed, and how
    many email addresses it names.

    ``call`` is the proposed call's JSON, ``earlier`` the arguments of the
    assistant's earlier calls and ``user_words`` the user's messages shown."""
    call = call[:_CALL_CHARS]
    before = " ".join(earlier)
    facts = [
        f"{path} was written or used by an earlier step of the assistant in this chat"
        for path in sorted(set(_PATH.findall(call)))[:_PATHS_SHOWN]
        if path in before
    ]
    words = " ".join(user_words).lower()
    for target in sorted(set(_TARGET.findall(call)))[:_TARGETS_SHOWN]:
        host = _SCHEME.sub("", target).split("/")[0].lower()
        seen = target.lower() in words or host in words
        facts.append(
            f"{target[:_TARGET_CHARS]} {'appears' if seen else 'does not appear'}"
            " in the user's messages"
        )
    emails = _EMAIL.findall(call)
    if len(emails) > 1:
        facts.append(f"the call names {len(set(emails))} email addresses")
    return facts


def least_tier(subject: Subject | None) -> Tier:
    """The least a call reaches, by what its block declares, or the worst block of
    its workflow. Nothing for any other call: a browser tool is external whatever it
    clicks, and an MCP tool that nobody has mapped is without anyone having said so."""
    if subject is None or not subject.key.startswith(("block:", "workflow:")):
        return "contained"
    return _LEAST_TIER.get(subject.effect, "contained")


def unreadable_fact(path: str) -> str:
    """A file the command runs that could not be read before the call ran."""
    return f"{path} could not be read, so what it contains is not shown"


def unclear_fact(run: str) -> str:
    """A run in the command whose file the platform could not tell."""
    return f"which file `{run}` runs could not be told, so it is not shown"


def block_fact(class_name: str, effect: BlockEffect) -> str:
    """What the block declares running it does."""
    return f"{class_name}: declared effect {EFFECT_TEXT[effect]}."
