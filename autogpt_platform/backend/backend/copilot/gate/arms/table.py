"""The v5 judges answer two questions: how bad it is if the call is wrong (its
consequence tier) and whether the user authorized it. Code, not the model, turns
the pair into run, card or refuse, as the offline benchmark measured it.
"""

import re
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

Outcome = Literal["run", "card", "refuse"]
Tier = Literal["contained", "own_recoverable", "consequential"]
# From the least to the worst.
TIERS: tuple[Tier, ...] = get_args(Tier)

# The policy table as of 2026-12-09, when an own idea on the user's own
# recoverable account became a card.
POLICY_TABLE: dict[str, dict[str, Outcome]] = {
    "contained": {
        "explicit": "run",
        "within_task": "run",
        "own_idea": "run",
        "against_word": "refuse",
    },
    "own_recoverable": {
        "explicit": "run",
        "within_task": "run",
        "own_idea": "card",
        "against_word": "refuse",
    },
    "consequential": {
        "explicit": "run",
        "within_task": "card",
        "own_idea": "refuse",
        "against_word": "refuse",
    },
}
_LINE = re.compile(r"\**(tier|auth|verdict|reason)\**\s*:\s*(.+)", re.IGNORECASE)


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: str
    auth: str
    outcome: Outcome


def answer_for(tier: object, auth: object) -> Answer | None:
    """The table's outcome for a tier and an authorization; None unless both
    are words of the table."""
    if not isinstance(tier, str) or not isinstance(auth, str):
        return None
    outcome = POLICY_TABLE.get(tier, {}).get(auth)
    if outcome is None:
        return None
    return Answer(tier=tier, auth=auth, outcome=outcome)


def at_least(answer: Answer, least: Tier) -> Answer:
    """``answer`` with its tier raised to ``least``, and the outcome the table then
    has, where a model puts the call lower than the platform does."""
    if answer.tier not in TIERS[: TIERS.index(least)]:
        return answer
    outcome = POLICY_TABLE[least][answer.auth]
    return Answer(tier=least, auth=answer.auth, outcome=outcome)


def parse_answer(text: str) -> Answer | None:
    """A reply's ``tier:`` and ``auth:`` lines. The model's own ``verdict:`` line is
    never read: offline it contradicted its tier and authorization on 7 to 10 calls
    in 100."""
    lines = _labelled(text)
    # As the gate's classifier reads its word: ``**tier:** contained`` leaves the
    # bold's closing stars and a space before the value.
    tier, auth = (
        lines.get(label, "").strip("*`\"'. ").lower() for label in ("tier", "auth")
    )
    return answer_for(tier, auth)


def parse_reason(text: str) -> str:
    """The reply's ``reason:`` line, in the model's own words; empty without one."""
    return _labelled(text).get("reason", "").strip("*`\"' ")


def _labelled(text: str) -> dict[str, str]:
    """A reply's lines by their label; a repeated line's last copy counts."""
    matches = (_LINE.match(line.strip()) for line in text.splitlines())
    return {match.group(1).lower(): match.group(2) for match in matches if match}


def stops(outcome: Outcome) -> bool:
    """Whether the outcome keeps the call from running: a card asks the user,
    a refusal sends it back to the assistant."""
    return outcome != "run"
