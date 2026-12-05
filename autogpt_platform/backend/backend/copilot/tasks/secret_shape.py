"""Whether a line the keeper would send out looks like it holds a secret.

The packet (``packet.py``) is sent to Jev and to the small model, so it is
held to a stricter test than the Sentry scrubber's (``has_secret_shape``),
which it starts from: known key prefixes, a value given for a secret's name,
a short code given for a card's or a lock's name (a CVC, a PIN, a security
code), a private key, and any long run of letters and digits that reads as
random. A name may be followed by a word for what the value is ("number",
"code", "no.", "#") and by what it is for ("for the wifi"). ":" or "=" gives
any value; a word, an arrow or a dash ("is", "was", "'s", "->", " - ")
gives one only when it is no plain word, since a note says these of a
secret too ("API key - rotate it monthly", "the PIN number is printed on
the letter"). A short code may be spaced out, quoted or in brackets. The
packet also checks its lines joined, for a secret split across them; a line
that starts with a bullet starts a new item, never a value.
Missing a secret costs more than withholding a line, so the test errs wide.
A payment card number is not a line's secret here: ``card_number.py``
withholds the number itself, where it stands.
"""

import re
import unicodedata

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
# A value given for a secret's name, by the rules below, or right after the
# name when it holds a digit.
_NAME = (
    r"(?:api[\s_-]?key|(?:auth|access|refresh|bearer)?[\s_-]?token|secret|"
    r"pass[\s_-]?(?:word|code|phrase)|passwd|pass|pwd|pw|pin|cvc|cvv|"
    r"private[\s_-]?key|client[\s_-]?secret|cred(?:ential)?s?)"
)
_DASH = "\\-\u2010-\u2015\u2043\u2212\ufe58\ufe63\uff0d"
# A word for what the value is, between the name and the value.
_FILLER = r"(?:\s*(?:(?:number|code|no)\b\.?|#))?"
_FILLER_GIVEN = r"\s*(?:(?:number|code|no)\b\.?|#)"
# What the secret is for: "the password for the wifi".
_FOR = r"(?:\s+(?:for|to|of|on)\s+(?:(?:the|my|our|your|this|that)\s+)?[\w.-]+)?"
# A mark that gives the value whatever it is: ":" or "=", after "is" or not.
_FIRMLY = r"\s*(?:\bis\b\s*)?[:=]"
# A word, an arrow or a dash with whitespace after it (so "pin-striped" gives
# nothing). Notes say these of a secret too ("password - change it monthly"),
# so the value must look like one.
_SOFTLY = (
    rf"\s*(?:\b(?:is|was)\b(?:\s*[{_DASH}](?=\s))?|['\u2019]s\b|->|=>|\u2192"
    rf"|[{_DASH}](?=\s))"
)
_QUOTE = "[\"'\u2018\u201c]?"
_VALUE = rf"\s*{_QUOTE}[^\s\"'\u2019\u201d]{{6,}}"
# A value that is no plain word: a digit, a symbol, or a capital after a small
# letter.
_SECRET_VALUE = (
    rf"\s*{_QUOTE}(?=[^\s\"']*(?:\d|(?-i:[a-z][A-Z])|[#$%&*+=@^~|\\<>{{}}\[\]_]"
    rf"|[!?](?=[^\s\"'])))[^\s\"'\u2019\u201d]{{6,}}"
)
_NAMED_VALUE = re.compile(
    rf"\b{_NAME}\b{_FILLER}{_FOR}{_FIRMLY}{_VALUE}"
    rf"|\b{_NAME}\s*\bis\b{_VALUE}"
    rf"|\b{_NAME}\b{_FILLER}{_FOR}{_SOFTLY}{_SECRET_VALUE}"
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
# A card's security code, a PIN or a one-time, sign-in or door code, given
# for its name: a few digits, spaced out or not, quoted or in brackets.
_CODE_NAME = (
    r"cvc2?|cvv2?|cvn|cid|csc|otp|pass[\s_-]?code|one[\s-]?time\s+pass(?:word)?|"
    r"(?:security|sec|verification|access|door|gate|entry|alarm|lock|login|"
    r"sign[\s-]?in|auth(?:entication)?|sms|2fa|mfa|two[\s-]factor|"
    r"one[\s-]?time(?:\s+pass)?)\s*code"
)
_CODE_GIVEN = r"\s*(?:\bis\b|\bwas\b|['\u2019]s\b|->|=>|\u2192)"
_CODE_GIVES = rf"(?:{_CODE_GIVEN})?\s*[:={_DASH}]?"
_DIGIT_CODE = rf"\s*[(\[]?\s*{_QUOTE}\d(?: ?\d){{2,7}}\b"
# A lone "pin code" or "pin number" is a postcode or a pin on a board as often
# as not; only the capitals of "PIN" name the number with nothing giving it.
_SHORT_CODE = re.compile(
    rf"(?i:\b(?:{_CODE_NAME})\b{_FILLER}{_CODE_GIVES}){_DIGIT_CODE}"
    rf"|(?i:\bpin\b{_CODE_GIVES}){_DIGIT_CODE}"
    rf"|(?i:\bpin\b{_FILLER_GIVEN}(?:{_CODE_GIVEN}\s*[:={_DASH}]?|\s*[:={_DASH}]))"
    rf"{_DIGIT_CODE}"
    rf"|\bPIN\b(?i:{_FILLER}{_CODE_GIVES}){_DIGIT_CODE}"
)
# A bullet that starts a line: a new item of a list, never a value.
_BULLET = re.compile(rf"^[*+\u2022\u00b7{_DASH}]\s+")


def looks_secret(line: str) -> bool:
    """Whether *line* holds anything shaped like a secret, its fullwidth
    letters, digits and marks (a CJK input method's colon) read as plain
    ones."""
    line = _plain(line)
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
    before = _plain(before)
    joined = f"{before} {_plain(_unbulleted(line))}"
    return any(
        match.start() < len(before) < match.end()
        for pattern in (_NAMED_VALUE, _SHORT_CODE)
        for match in pattern.finditer(joined)
    )


def holds_private_key(text: str) -> bool:
    """Whether *text* holds a private key, whose lines are withheld as one."""
    return _PRIVATE_KEY.search(text) is not None


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _unbulleted(line: str) -> str:
    return _BULLET.sub("", line, count=1)
