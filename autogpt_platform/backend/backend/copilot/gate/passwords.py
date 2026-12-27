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
_MARK = re.compile(f"{re.escape(HIDDEN)}|{re.escape(EITHER)}")
# In one that is more than this there can be a command. And in any, where a tool or a shell
# starts or loads what stands there by its name. What starts with a sign can be code that
# stands between two quotations: `'token='+run+'x'`.
_NO_COMMAND = re.compile(r"[\w@#][\w@%+=:,.~!#^*?-]*")
NOTHING = re.compile(r"(?!)")
# Here a name by itself can run what it names: `$token=Stop-Computer`, or in Ruby
# `authorization: wipe_all_2`.
_A_NAME_RUNS = re.compile(r"\.(ps[md]?1|rb|exs?|p[lm]|lua)$", re.IGNORECASE)

# In an address, and in what a request is sent with.
_IN_AN_ADDRESS = (
    r"(?<=://)([^\s/:@\"'`$();&|<>]{0,100}:)[^\s/@\"'`$();&|<>]{1,300}(?=@)"
    r"|(?<=://)()[\w.~+-]{16,300}(?=@)"
)
# A name that ends in one of these is one's.
_NAME = (
    r"[\w.-]{0,60}?(?:pass(?:word|wd|phrase|code)|(?<=[_.-])(?:pass|auth)|pwd|secret|token"
    r"|(?:api|access|private|secret|auth|signing|encryption|service)[_-]?key)"
)
_PASSWORD = re.compile(
    rf"{_IN_AN_ADDRESS}"
    r"|(\bcurl\b(?:\\\r?\n|[^\n;|&]){0,300}?\s(?:-u|--user)[\s=][\"']?[^\s:\"'`$()]{1,100}:)"
    r"[^\s\"'`$();&|<>/]{1,300}",
    re.IGNORECASE,
)
# Between tags: in XML all that stands there, and in any other file one word. To a shell `<`
# and `>` say where it reads and writes, and in code there can be more code between them.
_IN_XML = re.compile(rf"(<{_NAME}>)[^<>\n$`]{{4,300}}(?=</)", re.IGNORECASE)
_BETWEEN_TAGS = re.compile(
    rf"(<{_NAME}>)[^\s<>$`;&|(){{}}]{{4,300}}(?=</)", re.IGNORECASE
)
_IS_XML = re.compile(r"\.(xml|config)$", re.IGNORECASE)
_HEADER = re.compile(
    r"(\b(?:authorization|x-[\w-]{0,40}?(?:key|token|auth|secret)[\w-]{0,40})[\"']?"
    r"(?:\s?(?::\s?[\"']?|=\s?[\"'])(?:basic|bearer|token|digest|apikey)\s"
    r"|\s?:\s?[\"']?(?=[^\s\"']{0,300}\d)))(?![/~.])[\w+/=.~-]{8,}",
    re.IGNORECASE,
)
# One of the usual kinds, by its shape: all letters and numbers for long. As a part of a path
# it would be the name of a file, and where a command starts it can be that of a program.
_OF_A_USUAL_KIND = (
    r"(?<![\w./\\-])(?:(?:sk|rk|pk)[-_](?=[\w-]{0,200}\d)(?=[\w-]{0,200}[^\W_]{16})[\w-]{16,}"
    r"|gh[opusr]_[^\W_]{30,}|github_pat_[^\W_]{20,}_[^\W_]{30,}|glpat-[\w-]{20,}"
    r"|xox[a-z]-\d[\w-]{10,}|AKIA[0-9A-Z]{16}\b|AIza[\w-]{30,}|npm_[^\W_]{30,}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]*)(?![\w/\\])"
)
_USUAL_KEY = re.compile(_OF_A_USUAL_KIND)
_STARTS_A_COMMAND = re.compile(rf"((?:^|[\n;&|({{`])[ \t]*+){_OF_A_USUAL_KIND}")
# What a name is set to: in quotes, as one word to a shell, and as what is on its line. In
# code one without quotes is another name, but where it ends a longer quotation.
_BLANKS = r"[ \t]*+"


def _set_in(quote: str) -> re.Pattern[str]:
    return re.compile(
        rf"((?<![\w.-])(?:{_NAME}|pass|auth)[\"']?(?::[ \t]?[\w.\[\]| ]{{1,40}}(?==))?{_BLANKS}"
        rf"(?:=>|=|:){_BLANKS}{quote})(?:[^{quote}\\\n]|\\[^\n]){{4,1000}}+(?={quote})",
        re.IGNORECASE,
    )


_IN_SINGLE_QUOTES, _IN_QUOTES = _set_in("'"), _set_in('"')
_A_WORD = (
    rf"((?<![\w.-]){_NAME}(?:=|:[ \t]++|[ \t]++=[ \t]++))"
    r"[^\s\"'`&;|()<>\[\]\\,]{4,1000}+"
)
_AT_THE_END = r"[\"'](?=[\s;,&|)<>\]}]|$)"
_ONE_WORD = re.compile(rf"{_A_WORD}(?=[\s;,&|)<>]|$|{_AT_THE_END})", re.IGNORECASE)
_LAST_WORD = re.compile(rf"{_A_WORD}(?={_AT_THE_END})", re.IGNORECASE)
_A_NAME_FOR_IT = r"\$?\{{1,3}[^\n{}]{0,300}\}{1,3}"


def _on_its_line(is_set_by: str, value: str) -> re.Pattern[str]:
    return re.compile(
        rf"(^[ \t]*+(?:-[ \t]++)?{_NAME}{is_set_by})(?![\s\"'(])"
        rf"(?:{_A_NAME_FOR_IT}|(?:{value}){{4,1000}}+)",
        re.IGNORECASE | re.MULTILINE,
    )


# All of the line but a comment, where it isn't written as a shell has it: `X=y run`.
_ALL_OF_IT = r"[^\s,\]}]|[,\]}](?![ \t]*\r?$)|[ \t]+(?![\s#;])"
_AFTER_A_COLON = _on_its_line(rf"{_BLANKS}:{_BLANKS}", _ALL_OF_IT)
_AFTER_EQUALS = (
    _on_its_line(rf"[ \t]++={_BLANKS}", _ALL_OF_IT),
    _on_its_line(rf"={_BLANKS}", r"[^\s,\]}]|[,\]}](?=\S)"),
)
# None of these is one: a name for it, what is all filled in later, a word that says what is
# allowed, and what runs, as `#{x}` does. In settings `$NAME` is one too, and to a shell each
# that has such a name in it.
_NO_KEY = (
    r"\$\(|`|[$#@{]\{|\{%|^(?:[^\w{}]*\{[^{}\s+/=]{0,60}\})+[^\w{}]*$"
    r"|^<.*>$|^%(?:\(\w+\)s|\w+%)$|^\(hidden"
    r"|^(?:true|false|null|none|read|write)(?![\w@$!])"
)
_NONE_IN_CODE = re.compile(_NO_KEY, re.IGNORECASE)
_NONE_IN_DATA = re.compile(rf"{_NO_KEY}|^\$\w+$", re.IGNORECASE)
_NONE_TO_A_SHELL = re.compile(rf"{_NO_KEY}|\$[\w{{]", re.IGNORECASE)
_WORD = re.compile(r"[^\s\"'`=:;,&|()<>\[\]{}@/\\]{4,}")
# Settings in which a `$` is a letter like any other, and a value no command.
_IS_DATA = re.compile(r"\.(json\w?|ya?ml|toml|ini|cfg|conf(ig)?|properties|xml)$", re.I)


def without_secrets(path: str, text: str, *, runs: bool = False) -> str:
    """``runs``: the command runs the file as code, whatever its name says."""
    is_code = ends_as_code(path) and not runs_in_a_shell(path)
    is_data = _IS_DATA.search(path) is not None and not runs
    a_name_runs = _A_NAME_RUNS.search(path) is not None
    names_programs = sets_up_a_tool(path) and not ends_as_code(path)
    one = NOTHING if a_name_runs or names_programs else _NO_COMMAND
    is_for_a_shell = a_name_runs or not is_code
    if is_for_a_shell and not is_data:
        text = _STARTS_A_COMMAND.sub(rf"\1{EITHER}", text)
    text = without_usual_keys(text)
    if is_data and _IS_XML.search(path):
        text = hidden_in(_IN_XML, text, one=one, none=_NONE_IN_DATA)
    text = without_passwords(text, is_for_a_shell=is_for_a_shell)
    if is_code or is_data:
        none = _NONE_IN_CODE if is_code else _NONE_IN_DATA
        for pattern in (_IN_SINGLE_QUOTES, _IN_QUOTES):
            text = hidden_in(pattern, text, one=one, none=none)
        if is_code:
            return hidden_in(_LAST_WORD, text, EITHER, one=one, none=_NONE_TO_A_SHELL)
        text = hidden_in(_AFTER_A_COLON, text, one=one, none=none)
        for pattern in _AFTER_EQUALS:
            # JSON, YAML and XML have no such settings: it is code that stands in them.
            text = hidden_in(pattern, text, one=NOTHING, none=none)
    # To a shell a word after a blank is a command, and nothing in single quotes a name.
    text = hidden_in(_IN_SINGLE_QUOTES, text, EITHER, one=one, none=_NONE_IN_CODE)
    for pattern in (_IN_QUOTES, _ONE_WORD):
        text = hidden_in(pattern, text, EITHER, one=one, none=_NONE_TO_A_SHELL)
    return text


def has_a_key(text: str) -> bool:
    """Whether a sentence has a key or a password in it, as far as it says so itself."""
    return without_secrets("", text) != text


def repeats_a_key(said: str, shown: str) -> bool:
    """Whether it has a key or a password of ``shown`` in it, or a word of one, that stands
    for nothing else there."""
    masked = without_secrets("", shown)
    whole = {" ".join(key.split()) for key in _taken_out(shown, masked)}
    keys = whole | (_words(shown) - _words(masked))
    others = " ".join(masked.split())
    return any(_stands_in(key, said) and not _stands_in(key, others) for key in keys)


def _taken_out(shown: str, masked: str) -> set[str]:
    """What ``shown`` has where ``masked`` has a mark."""
    parts = _MARK.split(masked)
    at, taken = len(parts[0]), set[str]()
    for n, part in enumerate(parts[1:], start=2):
        is_last = n == len(parts)
        until = len(shown) - len(part) if is_last else shown.find(part, at)
        taken.add(shown[at:until])
        at = until + len(part)
    return taken


def _words(text: str) -> set[str]:
    return {word.strip(".!?") for word in _WORD.findall(text)}


def _stands_in(key: str, text: str) -> bool:
    """As a word of its own, and not one that is too short to tell."""
    if len(key) < 3 or key not in text:
        return False
    return re.search(rf"(?<!\w){re.escape(key)}(?!\w)", text) is not None


def without_usual_keys(text: str, stands_for_one: str = HIDDEN) -> str:
    return _USUAL_KEY.sub(stands_for_one, text)


def without_passwords(
    text: str, *, is_for_a_shell: bool, one: re.Pattern[str] | None = None
) -> str:
    """Of those that go with an address or a request, or stand between tags. To a shell
    `PATH=x-key:bin2/x` is no header, and `sort <token>x</dev/null` has no tags."""
    text = hidden_in(_PASSWORD, text, one=one)
    of_code = NOTHING if is_for_a_shell else one
    text = hidden_in(_BETWEEN_TAGS, text, one=of_code)
    return hidden_in(_HEADER, text, one=of_code)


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
