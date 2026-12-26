"""What a tool's response says of a call that the approval gate sent back to the assistant
with no card: why, and what the call was, as a card would show it.

A leaf module, as ``autopilot_mode`` is: the response carries both, and the gate imports
the tools.
"""

from typing import Any, Literal

from pydantic import BaseModel

# The gate words each for the assistant (``gate/check_words.py``), and the chat for the
# person (``HeldCallRowParts.tsx``).
Stopped = Literal["against_word", "own_idea", "check_refused", "refused_again"]


class FieldLabel(BaseModel):
    key: str
    label: str
    # How the value is worded, from the schema's ``format``.
    format: str | None = None


class ShownCall(BaseModel):
    """A call as the person sees it on a card, or in the chat's row where it was stopped: a
    block's own inputs, with what looks like a secret hidden and the long ones cut."""

    arguments: dict[str, Any]
    fields: list[FieldLabel]
    # The arguments that were cut.
    clipped: list[str]
