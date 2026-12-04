"""Whether a line the keeper would send out looks like it holds a secret.

The packet (``packet.py``) is sent to Jev and to the small model, so it is
held to a stricter test than the Sentry scrubber's (``has_secret_shape``),
which it starts from: known key prefixes, a value given for a secret's name,
a private key, and any long run of letters and digits that reads as random.
Missing a secret costs more than withholding a line, so the test errs wide.
"""

import re

from backend.util.metrics import has_secret_shape

# Keys known by their prefix.
_KNOWN_KEY = re.compile(
    r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{10,}"
    r"|\bwhsec_[A-Za-z0-9]{10,}"
    r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\bAIza[0-9A-Za-z_-]{30,}"
    r"|\bglpat-[0-9A-Za-z_-]{20,}"
    r"|\bhf_[A-Za-z0-9]{30,}"
    r"|\bnpm_[A-Za-z0-9]{30,}"
    r"|\bSG\.[\w-]{16,}\.[\w-]{16,}"
)
# A value given for a secret's name: after ":", "=" or "is", or right after
# the name when it holds a digit.
_NAME = (
    r"(?:api[\s_-]?key|(?:auth|access|refresh|bearer)?[\s_-]?token|secret|"
    r"password|passwd|passcode|pwd|private[\s_-]?key|client[\s_-]?secret)"
)
_NAMED_VALUE = re.compile(
    rf"\b{_NAME}\b\s*(?:[:=]|\bis\b)\s*[\"']?[^\s\"']{{6,}}"
    rf"|\b{_NAME}\s+(?=[^\s\"']*\d)[^\s\"']{{8,}}",
    re.IGNORECASE,
)
# A long run of ASCII letters and digits with no space, both in it, as a key,
# a token or a hash is written (a UUID's hyphens break it into short runs).
_RANDOM_RUN = re.compile(
    r"(?<![A-Za-z0-9_+/=])(?=[A-Za-z0-9_+/=]*[0-9])(?=[A-Za-z0-9_+/=]*[A-Za-z])"
    r"[A-Za-z0-9_+/=]{24,}"
)
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")


def looks_secret(line: str) -> bool:
    """Whether *line* holds anything shaped like a secret."""
    return bool(
        has_secret_shape(line)
        or _KNOWN_KEY.search(line)
        or _NAMED_VALUE.search(line)
        or _RANDOM_RUN.search(line)
    )


def holds_private_key(text: str) -> bool:
    """Whether *text* holds a private key, whose lines are withheld as one."""
    return _PRIVATE_KEY.search(text) is not None
