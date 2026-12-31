"""What can't be typed into a page a key at a time. agent-browser's ``type`` presses a key
for each character, so a line break is the Enter key and a tab is the Tab key.

Both browser tools refuse such text, and the gate lets the refusal through with no card:
by the same rule, or a call that the gate took for refused would run.
"""

import re

_KEYS = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")


def presses_a_key(text: str) -> bool:
    """More than its characters would come of typing it."""
    return _KEYS.search(text) is not None
