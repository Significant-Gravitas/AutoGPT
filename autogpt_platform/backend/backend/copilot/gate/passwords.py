"""The keys and passwords that stand in the code of a call, as far as they can be told.

What a card says of that code in plain words (``code_summary``) goes to a linked channel
too, which everybody there reads and which shows no code. So a summary that repeats a key
is dropped.
"""

import re
from collections.abc import Iterator

# A name that ends in one of these is that of a key or a password.
_NAME = (
    r"[\w.-]{0,60}?(?:pass(?:word|wd|phrase|code)|(?<=[_.-])(?:pass|auth)|pwd|secret|token"
    r"|(?:api|access|private|secret|auth|signing|encryption|service)[_-]?key)"
)


def _in_quotes(quote: str) -> str:
    """What such a name is set to between two of these."""
    return (
        rf"(?<![\w.-])(?:{_NAME}|pass|auth)[\"']?[ \t]*+(?:=>|=|:)[ \t]*+{quote}"
        rf"(?P<key>(?:[^{quote}\\\n]|\\[^\n]){{4,1000}}+)(?={quote})"
    )


_IN_THE_CODE = (
    # In an address, and in what a request is sent with.
    r"(?<=://)[^\s/:@\"'`$();&|<>]{0,100}:(?P<key>[^\s/@\"'`$();&|<>]{1,300})(?=@)",
    r"(?<=://)(?P<key>[\w.~+-]{16,300})(?=@)",
    r"\bcurl\b(?:\\\r?\n|[^\n;|&]){0,300}?\s(?:-u|--user)[\s=][\"']?[^\s:\"'`$()]{1,100}:"
    r"(?P<key>[^\s\"'`$();&|<>/]{1,300})",
    r"\b(?:authorization|x-[\w-]{0,40}?(?:key|token|auth|secret)[\w-]{0,40})[\"']?"
    r"(?:\s?(?::\s?[\"']?|=\s?[\"'])(?:basic|bearer|token|digest|apikey)\s"
    r"|\s?:\s?[\"']?(?=[^\s\"']{0,300}\d))(?P<key>[\w+/=.~-]{8,})",
    rf"<{_NAME}>(?P<key>[^\s<>$`;&|(){{}}]{{4,300}})(?=</)",
    # What SQL sets one to.
    r"\b(?:password|identified[\w \t]{0,60}?\bby)[ \t]++'(?P<key>[^'\\\n]{3,1000}+)(?=')",
    # What a name is set to, in quotes and as one word.
    _in_quotes("'"),
    _in_quotes('"'),
    rf"(?<![\w.-]){_NAME}(?:=|:[ \t]++|[ \t]++=[ \t]++)"
    r"(?P<key>[^\s\"'`&;|()<>\[\]\\,]{4,1000}+)"
    r"(?=[\s;,&|)<>]|$|[\"'](?=[\s;,&|)<>\]}]|$))",
)
# One of the usual kinds, by its shape. As a part of a path it would be a file's name.
_OF_A_USUAL_KIND = (
    r"(?<![\w./\\-])(?P<key>"
    r"(?:sk|rk|pk)[-_](?=[\w-]{0,200}\d)(?=[\w-]{0,200}[^\W_]{16})[\w-]{16,}"
    r"|gh[opusr]_[^\W_]{30,}|github_pat_[^\W_]{20,}_[^\W_]{30,}|glpat-[\w-]{20,}"
    r"|xox[a-z]-\d[\w-]{10,}|AKIA[0-9A-Z]{16}\b|AIza[\w-]{30,}|npm_[^\W_]{30,}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]*)(?![\w/\\])"
)
_PATTERNS = [
    *(re.compile(pattern, re.IGNORECASE) for pattern in _IN_THE_CODE),
    re.compile(_OF_A_USUAL_KIND),
]
# None of these is one: a name for it, what is filled in later or worked out as it runs,
# and a word that says what is allowed.
_IS_NONE = re.compile(
    r"\$\(|`|[$#@{]\{|\{%|^\$\w+$|^<.*>$|^%(?:\(\w+\)s|\w+%)$"
    r"|^(?:true|false|null|none|read|write)$",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\s\"'`=:;,&|()<>\[\]{}@/\\]{4,}")


def has_a_key(text: str) -> bool:
    """Whether a sentence has one in it, as far as it says so itself."""
    return any(True for _ in _spans(text))


def repeats_a_key(said: str, code: str) -> bool:
    """Whether ``said`` has one of ``code`` in it, or a word of one, that stands for nothing
    else there."""
    spans = sorted(_spans(code))
    keys = {" ".join(code[start:end].split()) for start, end in spans}
    words = {word.strip(".!?") for key in keys for word in _WORD.findall(key)}
    others = _without(code, spans)
    return any(
        _stands_in(key, said) and not _stands_in(key, others) for key in keys | words
    )


def _spans(text: str) -> Iterator[tuple[int, int]]:
    for pattern in _PATTERNS:
        for found in pattern.finditer(text):
            if not _IS_NONE.search(found["key"]):
                yield found.span("key")


def _without(text: str, spans: list[tuple[int, int]]) -> str:
    """``spans``: in order. Two of them can overlap."""
    kept: list[str] = []
    at = 0
    for start, end in spans:
        kept.append(text[at:start])
        at = max(at, end)
    return " ".join(" ".join([*kept, text[at:]]).split())


def _stands_in(key: str, text: str) -> bool:
    """As a word of its own, and not one that is too short to tell."""
    if len(key) < 3 or key not in text:
        return False
    return re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text) is not None
