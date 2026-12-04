"""Whether a line the keeper would send out looks like it holds a secret.

The packet (``packet.py``) is sent to Jev and to the small model, so it is
held to a stricter test than the Sentry scrubber's (``has_secret_shape``),
which it starts from: known key prefixes, a value given for a secret's name,
a short code given for a card's or a lock's name (a CVC, a PIN), a payment
card number, a private key, and any long run of letters and digits that reads
as random. Missing a secret costs more than withholding a line, so the test
errs wide.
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
    r"password|passwd|passcode|pwd|pw|pin|cvc|cvv|"
    r"private[\s_-]?key|client[\s_-]?secret)"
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
# A card's security code or a PIN, given for its name: a few digits.
_SHORT_CODE = re.compile(
    r"\b(?:cvc2?|cvv2?|cid|pin)\b\s*(?:[:=#]|\bis\b)?\s*\d{3,8}\b", re.IGNORECASE
)
# Digits in groups split by one space or dash, as a card number is written.
_DIGIT_RUN = re.compile(r"\d+(?:[ -]\d+)*")
_CARD_DIGITS = range(13, 20)


def looks_secret(line: str) -> bool:
    """Whether *line* holds anything shaped like a secret."""
    return bool(
        has_secret_shape(line)
        or _KNOWN_KEY.search(line)
        or _NAMED_VALUE.search(line)
        or _RANDOM_RUN.search(line)
        or _SHORT_CODE.search(line)
        or _holds_card_number(line)
    )


def holds_private_key(text: str) -> bool:
    """Whether *text* holds a private key, whose lines are withheld as one."""
    return _PRIVATE_KEY.search(text) is not None


def _holds_card_number(line: str) -> bool:
    """Whether *line* holds a payment card number: 13 to 19 digits, whole
    groups of a run of digit groups, that pass the Luhn check."""
    for run in _DIGIT_RUN.finditer(line):
        groups = re.split(r"[ -]", run.group())
        for start in range(len(groups)):
            digits = ""
            for group in groups[start:]:
                digits += group
                if len(digits) > _CARD_DIGITS[-1]:
                    break
                if len(digits) in _CARD_DIGITS and _luhn(digits):
                    return True
    return False


def _luhn(digits: str) -> bool:
    total = 0
    for place, char in enumerate(reversed(digits)):
        value = int(char) * (2 if place % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0
