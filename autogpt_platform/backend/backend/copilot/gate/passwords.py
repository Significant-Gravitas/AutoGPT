"""The text of a file of any kind without the keys and passwords in it, as far as they can be
told, for a model (``settings_files``).

What stands in the place of one is always seen. It says that it is a key alone where it can
be nothing else, and that it can be a command too where a shell could run it, or a tool
start it by its name. What is worked out when the file runs stays in view.
"""

import re

from .file_kinds import ends_as_code, runs_in_a_shell, sets_up_a_tool

HIDDEN = "(hidden)"
# For a word after a blank, which to a shell can be a command: `X=token: this`.
EITHER = "(hidden: a key, or a command)"
# In one that is more than this there can be a command. And in any, where a tool or a shell
# starts or loads what stands there by its name.
_NO_COMMAND = re.compile(r"[\w@%+=:,.~!#^*?-]+")
NOTHING = re.compile(r"(?!)")

# In an address, in what a request is sent with, and between tags.
_IN_AN_ADDRESS = (
    r"(?<=://)([^\s/:@\"'`$();&|<>]{0,100}:)[^\s/@\"'`$();&|<>]{1,300}(?=@)"
    r"|(?<=://)()[\w.~+-]{16,300}(?=@)"
)
# A name that ends in one of these is one's.
_NAME = (
    r"[\w.-]{0,60}?(?:pass(?:word|wd|phrase|code)|pwd|secret|token"
    r"|(?:api|access|private|secret|auth|signing|encryption|service)[_-]?key)"
)
_PASSWORD = re.compile(
    rf"{_IN_AN_ADDRESS}"
    r"|(\bcurl\b(?:\\\r?\n|[^\n;|&]){0,300}?\s(?:-u|--user)[\s=][\"']?[^\s:\"'`$()]{1,100}:)"
    r"[^\s\"'`$();&|<>/]{1,300}"
    rf"|(<{_NAME}>)[^<>\n$`]{{4,300}}(?=</)",
    re.IGNORECASE,
)
_HEADER = re.compile(
    r"(\b(?:authorization|x-[\w-]{0,40}?(?:key|token|auth|secret)[\w-]{0,40})[\"']?"
    r"(?:\s?(?::\s?[\"']?|=\s?[\"'])(?:basic|bearer|token|digest|apikey)\s"
    r"|\s?:\s?[\"']?(?=[^\s\"']{0,300}\d)))(?![/~.])[\w+/=.~-]{8,}",
    re.IGNORECASE,
)
# One of the usual kinds, by its shape: all letters and numbers for long. As a part of a path
# it would be the name of a file.
_USUAL_KEY = re.compile(
    r"(?<![\w./\\-])(?:(?:sk|rk|pk)[-_](?=[\w-]{0,200}\d)(?=[\w-]{0,200}[^\W_]{16})[\w-]{16,}"
    r"|gh[opusr]_[^\W_]{30,}|github_pat_[^\W_]{20,}_[^\W_]{30,}|glpat-[\w-]{20,}"
    r"|xox[a-z]-\d[\w-]{10,}|AKIA[0-9A-Z]{16}\b|AIza[\w-]{30,}|npm_[^\W_]{30,}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]*)(?![\w/\\])"
)
# What a name is set to: in quotes, as one word to a shell, and as what is on its line. In
# code one without quotes is another name.
_BLANKS = r"[ \t]{0,20}+"


def _set_in(quote: str) -> re.Pattern[str]:
    return re.compile(
        rf"((?<![\w.-]){_NAME}[\"']?(?::[ \t]?[\w.\[\]| ]{{1,40}}(?==))?{_BLANKS}(?:=>|=|:)"
        rf"{_BLANKS}{quote})(?:[^{quote}\\\n]|\\[^\n]){{4,1000}}+(?={quote})",
        re.IGNORECASE,
    )


_IN_SINGLE_QUOTES, _IN_QUOTES = _set_in("'"), _set_in('"')
_ONE_WORD = re.compile(
    rf"((?<![\w.-]){_NAME}(?:=|:[ \t]{{1,20}}|[ \t]{{1,20}}=[ \t]{{1,20}}))"
    r"[^\s\"'`&;|()<>\[\]\\,]{4,1000}+(?=[\s;,&|)<>]|$)",
    re.IGNORECASE,
)
# All of the line but a comment, where it isn't written as a shell has it: `X=y run`.
_A_NAME_FOR_IT = r"\$?\{{1,3}[^\n{}]{0,300}\}{1,3}"
_ON_ITS_LINE = re.compile(
    rf"(^[ \t]*(?:-[ \t]{{1,20}})?{_NAME})(?:({_BLANKS}:{_BLANKS}|[ \t]{{1,20}}+={_BLANKS})"
    rf"(?![\s\"'(])(?:{_A_NAME_FOR_IT}|(?:[^\s,\]}}]|[,\]}}](?![ \t]*\r?$)|[ \t]+(?![\s#;])){{4,1000}}+)"
    rf"|(={_BLANKS})(?![\s\"'(])(?:{_A_NAME_FOR_IT}|(?:[^\s,\]}}]|[,\]}}](?=\S)){{4,1000}}+))",
    re.IGNORECASE | re.MULTILINE,
)
# None of these is one: a name for it, a word that says what is allowed, and what runs. In
# settings `$NAME` is one too, and to a shell each that has such a name in it.
_NO_KEY = (
    r"\$\(|`|\{[^{}]*\}|^<.*>$|^%(?:\(\w+\)s|\w+%)$|^\(hidden"
    r"|^(?:true|false|null|none|read|write)(?![\w@$!])"
)
_NONE_IN_CODE = re.compile(_NO_KEY, re.IGNORECASE)
_NONE_IN_DATA = re.compile(rf"{_NO_KEY}|^\$\w+$", re.IGNORECASE)
_NONE_TO_A_SHELL = re.compile(rf"{_NO_KEY}|\$[\w{{]", re.IGNORECASE)
# Settings in which a `$` is a letter like any other, and a value no command.
_IS_DATA = re.compile(r"\.(json\w?|ya?ml|toml|ini|cfg|conf(ig)?|properties|xml)$", re.I)


def without_secrets(path: str, text: str, *, runs: bool = False) -> str:
    """``runs``: the command runs the file as code, whatever its name says."""
    is_code = ends_as_code(path) and not runs_in_a_shell(path)
    is_data = _IS_DATA.search(path) is not None and not runs
    text = without_passwords(without_usual_keys(text), is_for_a_shell=not is_code)
    names_programs = sets_up_a_tool(path) and not ends_as_code(path)
    one = NOTHING if names_programs else _NO_COMMAND
    if is_code or is_data:
        none = _NONE_IN_CODE if is_code else _NONE_IN_DATA
        for pattern in (_IN_SINGLE_QUOTES, _IN_QUOTES):
            text = hidden_in(pattern, text, one=one, none=none)
        if is_code:
            return text
        text = hidden_in(_ON_ITS_LINE, text, one=one, none=none)
    # To a shell a word after a blank is a command, and nothing in single quotes a name.
    text = hidden_in(_IN_SINGLE_QUOTES, text, EITHER, one=one, none=_NONE_IN_CODE)
    for pattern in (_IN_QUOTES, _ONE_WORD):
        text = hidden_in(pattern, text, EITHER, one=one, none=_NONE_TO_A_SHELL)
    return text


def has_a_key(text: str) -> bool:
    """Whether a sentence has a key or a password in it."""
    return without_secrets("", text) != text


def without_usual_keys(text: str) -> str:
    return _USUAL_KEY.sub(HIDDEN, text)


def without_passwords(
    text: str, *, is_for_a_shell: bool, one: re.Pattern[str] | None = None
) -> str:
    """Of those that go with an address or a request. To a shell `PATH=x-key:bin2/x` is no
    header."""
    text = hidden_in(_PASSWORD, text, one=one)
    return hidden_in(_HEADER, text, one=NOTHING if is_for_a_shell else one)


def hidden_in(
    pattern: re.Pattern[str],
    text: str,
    after_a_blank: str = HIDDEN,
    *,
    one: re.Pattern[str] | None = None,
    none: re.Pattern[str] | None = None,
) -> str:
    """``one``: what is hidden can only be told as one value where it is no more than
    this. ``none``: what is found is left where this is in it."""

    def said(found: re.Match[str]) -> str:
        before = "".join(filter(None, found.groups()))
        value = found[0][len(before) :]
        if none and none.search(value):
            return found[0]
        if one and not one.fullmatch(value):
            return before + EITHER
        up_to_it = before.rstrip("\"'")
        blank = up_to_it[len(up_to_it.rstrip()) :]
        if "\n" in blank:  # On a line of its own it can be one in any code.
            return before + EITHER
        return before + (after_a_blank if blank else HIDDEN)

    return pattern.sub(said, text)
