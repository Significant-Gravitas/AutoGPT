"""Why the approval gate sent a call back to the assistant with no card.

A leaf module, as ``autopilot_mode`` is: a tool's response carries the code, and the
gate imports the tools.
"""

from typing import Literal

# The gate words each for the assistant (``gate/check_words.py``), and the chat for the
# person (``HeldCallRowParts.tsx``).
Stopped = Literal["against_word", "own_idea", "check_refused", "refused_again"]
