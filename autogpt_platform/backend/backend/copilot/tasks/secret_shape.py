"""Whether a line the keeper would send out looks like it holds a secret.

The packet (``packet.py``) is sent to Jev and to the small model, so it is
held to a stricter test than the Sentry scrubber's (``has_secret_shape``),
which it starts from: known key prefixes, a value given for a secret's name,
a short code given for a card's or a lock's name (a CVC, a PIN, a security
code), a private key, and any long run of letters and digits that reads as
random. A name may be followed by a word for what the value is ("number",
"code", "no.", "#"), then by "is", ":", "=" or a dash, or "is" and one of
those. The packet also checks its lines joined, for a secret split across
them; a line that starts with a bullet starts a new item, never a value.
Missing a secret costs more than withholding a line, so the test errs wide.
A payment card number is not a line's secret here: ``card_number.py``
withholds the number itself, where it stands.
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
# A value given for a secret's name: after ":", "=", a dash or "is", or right
# after the name when it holds a digit.
_NAME = (
    r"(?:api[\s_-]?key|(?:auth|access|refresh|bearer)?[\s_-]?token|secret|"
    r"pass[\s_-]?(?:word|code)|passwd|pass|pwd|pw|pin|cvc|cvv|"
    r"private[\s_-]?key|client[\s_-]?secret)"
)
_DASH = "\\-\u2010-\u2015\u2212"
# A word for what the value is, between the name and the value.
_FILLER = r"(?:\s*(?:(?:number|code|no)\b\.?|#))?"
# What gives the value: "is", ":" or "=", "is" and one of those, or a dash
# with whitespace after it (so "pin-striped" gives nothing).
_GIVES = rf"(?:\s*\bis\b\s*[:={_DASH}]?|\s*[:=]|\s*[{_DASH}](?=\s))"
_NAMED_VALUE = re.compile(
    rf"\b{_NAME}\b{_FILLER}{_GIVES}\s*[\"']?[^\s\"']{{6,}}"
    rf"|\b{_NAME}{_FILLER}\s+(?=[^\s\"']*\d)[^\s\"']{{8,}}",
    re.IGNORECASE,
)
# A long run of ASCII letters and digits with no space, both in it, as a key,
# a token or a hash is written (a UUID's hyphens break it into short runs).
_RANDOM_RUN = re.compile(
    r"(?<![A-Za-z0-9_+/=])(?=[A-Za-z0-9_+/=]*[0-9])(?=[A-Za-z0-9_+/=]*[A-Za-z])"
    r"[A-Za-z0-9_+/=]{24,}"
)
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
# A card's security code, a PIN or a sign-in code, given for its name: a few
# digits.
_SHORT_CODE = re.compile(
    r"\b(?:cvc2?|cvv2?|cid|pin|security\s+code|verification\s+code|"
    rf"pass[\s_-]?code)\b{_FILLER}(?:{_GIVES})?\s*\d{{3,8}}\b",
    re.IGNORECASE,
)
# A bullet that starts a line: a new item of a list, never a value.
_BULLET = re.compile(rf"^[*+\u2022\u00b7{_DASH}]\s+")


def looks_secret(line: str) -> bool:
    """Whether *line* holds anything shaped like a secret."""
    return bool(
        has_secret_shape(line)
        or _KNOWN_KEY.search(line)
        or _NAMED_VALUE.search(line)
        or _RANDOM_RUN.search(line)
        or _SHORT_CODE.search(line)
    )


def looks_secret_across(lines: list[str]) -> bool:
    """Whether *lines*, read as one text, hold a secret: one none of them
    holds alone, split across them."""
    return looks_secret(" ".join(_unbulleted(line) for line in lines))


def splits_a_named_value(before: str, line: str) -> bool:
    """Whether a secret's name ends *before* and its value starts *line*, as
    in "Password:" on one line and the password on the next."""
    joined = f"{before} {_unbulleted(line)}"
    return any(
        match.start() < len(before) < match.end()
        for pattern in (_NAMED_VALUE, _SHORT_CODE)
        for match in pattern.finditer(joined)
    )


def holds_private_key(text: str) -> bool:
    """Whether *text* holds a private key, whose lines are withheld as one."""
    return _PRIVATE_KEY.search(text) is not None


def _unbulleted(line: str) -> str:
    return _BULLET.sub("", line, count=1)
