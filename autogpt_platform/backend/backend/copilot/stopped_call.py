"""What a tool's response says of a call that the approval gate sent back to the assistant
with no card: why, and what the person reads in place of its arguments' names.

A leaf module, as ``autopilot_mode`` is: the response carries both, and the gate imports
the tools.
"""

from typing import Literal

from pydantic import BaseModel

# The gate words each for the assistant (``gate/check_words.py``), and the chat for the
# person (``HeldCallRowParts.tsx``).
Stopped = Literal["against_word", "own_idea", "check_refused", "refused_again"]


class FieldLabel(BaseModel):
    """An argument as a card shows it, or the chat's row of a stopped call."""

    key: str
    label: str
    # How the value is worded, from the schema's ``format``.
    format: str | None = None
