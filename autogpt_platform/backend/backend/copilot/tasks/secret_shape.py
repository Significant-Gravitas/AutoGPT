"""Whether a line the keeper would send out looks like it holds a secret.

The packet (``packet.py``) is sent to Jev and to the small model, so it is
held to a stricter test than the Sentry scrubber's (``has_secret_shape``),
which it starts from: known key prefixes, a value given for a secret's name,
a short code given for a card's or a lock's name (a CVC, a PIN, a security
code), a private key, and any long run of letters and digits that reads as
random. A name may be followed by a word for what the value is ("number",
"code", "no.", "#") and by what it is for ("for the wifi", "on the back").

Ordinary text goes in whole, so a value is only what a note never says of
a secret. Only a password may be a plain word: ":" or "=" gives any value
for it, and "is" one that says no state of it ("the password is
incorrect", "is already set"). A key, a token, a credential, a PIN or a
card's code is never a plain word, nor is a value right after "pass" alone
(a boarding pass, a pass to someone, "type pass: passed"), so for these a
word, a mark, an arrow or a dash gives only a value with a digit, a symbol
or a capital inside ("API key - rotate it monthly", "the credential is
invalid", "the output pin is already defined" go in). "basic" or "bearer"
before a plain word is prose ("basic features"), and a run of letters and
digits reads as random only when a long piece of it, between underscores
or a link's slashes, holds both (a file name or a link's path is words). A
short code may be spaced out, quoted or in brackets; a code whose name
names other numbers too (an OTP, an auth, door or access code) is four to
eight digits that are no year right after its name, or any after "is" or
":", never on the next line. The packet also checks its lines joined, for
a secret split across them; a line that starts with a bullet starts a new
item, and is a value only after a line that ends giving one ("Password:").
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
# name when it holds a digit. Only a password may be a plain word: ":" or
# "=" gives any value for it, and "is" one that says no state of it ("the
# password is sunshine", not "the password is already set"). A key, a
# token, a credential, a PIN or a card's code is never a plain word, and
# "pass" alone is a boarding pass or a pass to someone as often as a
# password, so for these only a value that is no plain word is given ("the
# credential is invalid", "API key: people and company search", "type pass:
# passed" and "the output pin is already defined" are prose).
_PASSWORD = r"pass[\s_-]?(?:word|code|phrase)|passwd|pwd|pw"
_KEY = (
    r"api[\s_-]?key|(?:auth|access|refresh|bearer)?[\s_-]?token|secret|"
    r"private[\s_-]?key|client[\s_-]?secret|cred(?:ential)?s?"
)
_CARD_CODE = r"pin|cvc|cvv"
_NAME = rf"(?:{_PASSWORD}|{_KEY}|{_CARD_CODE}|pass)"
_NAMED = rf"(?:{_PASSWORD}|{_KEY}|{_CARD_CODE})"
_DASH = "\\-\u2010-\u2015\u2043\u2212\ufe58\ufe63\uff0d"
# A word for what the value is, between the name and the value.
_FILLER = r"(?:\s*(?:(?:number|code|no)\b\.?|#))?"
_FILLER_GIVEN = r"\s*(?:(?:number|code|no)\b\.?|#)"
# What the secret is for: "the password for the wifi", "the PIN for my debit
# card", "the CVV on the back". Words, never a number, which may be the value.
_FOR_PHRASE = r"\s+(?:for|to|of|on)(?:\s+[^\W\d_][\w.'\u2019-]*){1,4}"
_FOR = rf"(?:{_FOR_PHRASE})?"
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
# What a password is said to be in a note, never what it is: a state, a word
# that ends as an adverb or a participle does ("usually", "updated",
# "expiring"), or a word prose puts there ("already set").
_STATE = (
    r"\s+(?:not|(?:in)?valid|(?:in)?correct|wrong|missing|required|needed|"
    r"optional|reset|hidden|blank|empty|weak|strong|attached|below|above|"
    r"unknown|(?:in)?secure|already|always|another|something|somewhere|"
    r"available|between|(?:long|short|strong|weak)er|visible|written|broken|"
    r"chosen|given|taken|stolen|shown|forgotten|temporary|different|"
    r"[a-z]+(?:ed|ly|ing))\b"
)
# A value that is no plain word: a digit, a symbol, or a capital after a small
# letter; never a link, which the random-run test reads on its own.
_SECRET_VALUE = (
    rf"\s*{_QUOTE}(?![^\s\"']*://)"
    rf"(?=[^\s\"']*(?:\d|(?-i:[a-z][A-Z])|[#$%&*+=@^~|\\<>{{}}\[\]_]"
    rf"|[!?](?=[^\s\"'])))[^\s\"'\u2019\u201d]{{6,}}"
)
# A date is no password ("update password 2026-12-08").
_DATE = r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b"
_NAMED_VALUE = re.compile(
    rf"\b(?:{_PASSWORD})\b{_FILLER}{_FOR}{_FIRMLY}{_VALUE}"
    rf"|\b(?:{_PASSWORD})\s*\bis\b(?!{_STATE}){_VALUE}"
    rf"|\b{_NAME}\b{_FILLER}{_FOR}(?:{_FIRMLY}|{_SOFTLY}){_SECRET_VALUE}"
    rf"|\b{_NAMED}{_FILLER}\s+(?!{_DATE}|[^\s\"']*://)(?=[^\s\"']*\d)[^\s\"']{{8,}}",
    re.IGNORECASE,
)
# A long run of ASCII letters and digits with no space, both in it, as a key,
# a token or a hash is written (a UUID's hyphens break it into short runs).
# A piece of it between underscores, or between slashes in a link or a path
# with no capitals, must be long and hold both too: a file name
# ("2010_nobel_prize_winners") or a path ("AutoGPT/pull/13359",
# "integrations/dataforb2b/enrich") is words. A key's slashes split it only
# in a link.
_RANDOM_RUN = re.compile(
    r"(?<![A-Za-z0-9_+/=])(?=[A-Za-z0-9_+/=]*[0-9])(?=[A-Za-z0-9_+/=]*[A-Za-z])"
    r"[A-Za-z0-9_+/=]{24,}"
)
_RANDOM_PIECE = re.compile(
    r"(?<![A-Za-z0-9+/=])(?=[A-Za-z0-9+/=]*[0-9])(?=[A-Za-z0-9+/=]*[A-Za-z])"
    r"[A-Za-z0-9+/=]{16,}"
)
_RANDOM_PIECE_OF_A_PATH = re.compile(
    r"(?<![A-Za-z0-9+=])(?=[A-Za-z0-9+=]*[0-9])(?=[A-Za-z0-9+=]*[A-Za-z])"
    r"[A-Za-z0-9+=]{16,}"
)
# "basic" or "bearer" before a plain word ("basic features", "bearer
# authentication"), which the Sentry scrubber's test reads as a credential
# sent with its scheme.
_SCHEME_IN_PROSE = re.compile(
    r"\b(?i:basic|bearer)(?=\s+(?:[A-Z]?[a-z]{1,15}|[A-Z]{1,15})\b(?![-._~+/=\d]))"
)
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
# A card's security code, a PIN or a one-time, sign-in or door code, given
# for its name: a few digits, spaced out or not, quoted or in brackets.
_CODE_NAME = (
    r"cvc2?|cvv2?|cvn|cid|csc|pass[\s_-]?code|(?:security|sec|verification)\s*code"
)
# Codes whose names name other numbers too ("OTP 2026 rollout", "auth code
# 401 returned"): right after the name, only four to eight digits that are
# no year are the code, and never on the next line.
_OTHER_CODE_NAME = (
    r"otp|one[\s-]?time\s+pass(?:word)?|(?:access|door|gate|entry|alarm|lock|"
    r"login|sign[\s-]?in|auth(?:entication)?|sms|2fa|mfa|two[\s-]factor|"
    r"one[\s-]?time(?:\s+pass)?)\s*code"
)
_ANY_CODE_NAME = rf"{_CODE_NAME}|{_OTHER_CODE_NAME}|pin"
_CODE_GIVEN = r"\s*(?:\bis\b|\bwas\b|['\u2019]s\b|->|=>|\u2192)"
_CODE_GIVES = rf"(?:{_CODE_GIVEN})?\s*[:={_DASH}]?"
_CODE_GIVES_FIRMLY = rf"(?:{_CODE_GIVEN}\s*[:={_DASH}]?|\s*[:={_DASH}])"
_DIGIT_CODE = rf"\s*[(\[]?\s*{_QUOTE}\d(?: ?\d){{2,7}}\b"
_PIN_DIGITS = r"\s*\d(?: ?\d){2,3}\b"
_NO_YEAR = r"\s*(?!(?:19|20)\d\d\b)\d{4,8}\b"
# What a code's name gives on its own line or across a line break. A lone
# lowercase "pin code" or "pin number" with five digits or more is a postcode
# or a pin on a board as often as not ("pin code 90210 area"); a PIN has four
# digits, or the capitals of "PIN".
_SHORT_CODE_PARTS = (
    rf"(?i:\b(?:{_CODE_NAME})\b{_FILLER}{_CODE_GIVES}){_DIGIT_CODE}",
    rf"(?i:\b(?:{_OTHER_CODE_NAME})\b{_FILLER}{_CODE_GIVES_FIRMLY}){_DIGIT_CODE}",
    rf"(?i:\b(?:{_ANY_CODE_NAME})\b{_FILLER}{_FOR_PHRASE}{_CODE_GIVES_FIRMLY})"
    rf"{_DIGIT_CODE}",
    rf"(?i:\bpin\b{_CODE_GIVES}){_DIGIT_CODE}",
    rf"(?i:\bpin\b{_FILLER_GIVEN}{_CODE_GIVES_FIRMLY}){_DIGIT_CODE}",
    rf"(?i:\bpin\b{_FILLER_GIVEN}){_PIN_DIGITS}",
    rf"\bPIN\b(?i:{_FILLER}{_CODE_GIVES}){_DIGIT_CODE}",
)
_SHORT_CODE_ACROSS = re.compile("|".join(_SHORT_CODE_PARTS))
_SHORT_CODE = re.compile(
    "|".join(
        [*_SHORT_CODE_PARTS, rf"(?i:\b(?:{_OTHER_CODE_NAME})\b{_FILLER}){_NO_YEAR}"]
    )
)
# A bullet that starts a line: a new item of a list, never a value.
_BULLET = re.compile(rf"^[*+\u2022\u00b7{_DASH}]\s+")
# The end of a line that gives the value on the next: "Password:".
_GIVES_AT_END = re.compile(r"(?:[:=]|\bis)\s*$", re.IGNORECASE)


def looks_secret(line: str) -> bool:
    """Whether *line* holds anything shaped like a secret, its fullwidth
    letters, digits and marks (a CJK input method's colon) read as plain
    ones."""
    return _holds_secret(_plain(line), _SHORT_CODE)


def looks_secret_across(lines: list[str]) -> bool:
    """Whether *lines*, read as one text, hold a secret: one none of them
    holds alone, split across them. A line that starts with a bullet starts a
    new item, unless the line before gives it a value ("Password:")."""
    return any(
        _holds_secret(
            " ".join(_plain(_unbulleted(line)) for line in item), _SHORT_CODE_ACROSS
        )
        for item in _items(lines)
    )


def splits_a_named_value(before: str, line: str) -> bool:
    """Whether a secret's name ends *before* and its value starts *line*, as
    in "Password:" on one line and the password on the next. A bulleted line
    is a value only after a line that ends giving one."""
    before, line = _plain(before), _plain(line)
    if _BULLET.match(line) and not _GIVES_AT_END.search(before):
        return False
    joined = f"{before} {_unbulleted(line)}"
    return any(
        match.start() < len(before) < match.end()
        for pattern in (_NAMED_VALUE, _SHORT_CODE_ACROSS)
        for match in pattern.finditer(joined)
    )


def holds_private_key(text: str) -> bool:
    """Whether *text* holds a private key, whose lines are withheld as one."""
    return _PRIVATE_KEY.search(text) is not None


def _holds_secret(text: str, short_code: re.Pattern[str]) -> bool:
    return bool(
        has_secret_shape(_SCHEME_IN_PROSE.sub("", text))
        or _KNOWN_KEY.search(text)
        or _NAMED_VALUE.search(text)
        or any(_is_random(text, run) for run in _RANDOM_RUN.finditer(text))
        or short_code.search(text)
    )


def _is_random(text: str, run: re.Match[str]) -> bool:
    """Whether *run* reads as random: a long piece of it holds letters and
    digits both."""
    start = text.rfind("://", 0, run.start())
    in_link = start >= 0 and not any(
        char.isspace() for char in text[start : run.start()]
    )
    is_path = in_link or run[0] == run[0].lower()
    piece = _RANDOM_PIECE_OF_A_PATH if is_path else _RANDOM_PIECE
    return piece.search(run[0]) is not None


def _items(lines: list[str]) -> list[list[str]]:
    """*lines* as the items of a list: a bulleted line starts a new one,
    unless the line before ends giving it a value."""
    items: list[list[str]] = []
    for line in lines:
        if items and not (
            _BULLET.match(_plain(line))
            and not _GIVES_AT_END.search(_plain(items[-1][-1]))
        ):
            items[-1].append(line)
        else:
            items.append([line])
    return items


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _unbulleted(line: str) -> str:
    return _BULLET.sub("", line, count=1)
