"""A file on the person's own computer as a model may be shown it: without the keys in it, as
far as they can be told.

A settings file such as ``.env`` is there to hold them, so its values go and the names stay.
But a command can run such a file as shell code, and then a line in it that sets nothing is
a command like any other. So all other code stays, and so do the values of the settings that
make a program load or run something. Where a line goes on after a value it may be more of
that: this is shown where the file is run as code, and else the line says that there is more.
So does a value that can be more to a shell than one value: it has something in it that runs
when the value is worked out, or that is a command where a line before opened a quotation.

What stands for something hidden is always seen, and is never more than one word or one
value. A private key takes many lines, so no file that has one is shown.
"""

import re

from backend.util.sandbox_login import judged_text

from .file_kinds import holds_secrets, is_settings_file
from .passwords import (
    EITHER,
    HIDDEN,
    NOTHING,
    hidden_in,
    without_passwords,
    without_secrets,
    without_usual_keys,
)

_AND_MORE = "(hidden, and more on this line)"
_SPACE = r"[ \t]"
# As the shell reads a value, where that has no command in it: quoted in each of its ways,
# or not. Here a repetition gives nothing back once it has it (`++`), or a long file would
# take minutes.
_VALUE = r"""(?:'[^']*+'|\$'(?:[^'\\]|\\.)*+'|\$?"(?:[^"\\$`]|\\.|\$(?!\())*+"|\\."""
_VALUE += r"""|\$(?![('"])|[^\s'"\\`;&|<>()$])*+"""
# One setting and what stands before it on its line, as a program that reads such files or
# JSON has them, and as the shell does, to which `x = 1` and `1x=1` are commands.
_SETTING = re.compile(
    rf"({_SPACE}*+(?:(?:;|&&|[,{{\[]){_SPACE}*+)*+(?:export{_SPACE}++)?[\"']?)([\w.-]++)"
    rf"([\"']?{_SPACE}*+(?:=|:(?=[\s\"'{{\[])){_SPACE}*+)({_VALUE})"
)
_OF_CODE = (
    rf"({_SPACE}*+(?:(?:;|&&){_SPACE}*+)*+(?:export{_SPACE}++)?)"
    rf"([A-Za-z_][A-Za-z0-9_]*+)(=)({_VALUE})"
)
_SETTING_OF_CODE = re.compile(_OF_CODE)
# Nothing but the end of what was read, and to a shell. A `#` starts a comment only where a
# word does: `]#/x` is a path, and so is one that a line before goes on with.
_COMMENT = r"(?:(?<![^\s;])(?<!\\\n)(?<!\\\r\n)#.*+)?\r?"
_NO_MORE = re.compile(rf"[ \t,;}}\]]*+{_COMMENT}")
_END_OF_CODE = rf"[ \t;]*+{_COMMENT}"
_NO_MORE_CODE = re.compile(_END_OF_CODE)
# The lines at the start of a file on which a shell finds only settings. What it finds there
# is a value, whatever it says. After any other line a quotation can have started before.
_ONLY_SETS = re.compile(
    rf"(?:(?:{_OF_CODE})*+{_END_OF_CODE}\n)*+(?:(?:{_OF_CODE})*+{_END_OF_CODE}\Z)?"
)
# A shell can work a value out later on, as a sum or a prompt, and run what is in it:
# `x[$(run)]`, `\044(run)`. A name alone is only filled in.
_WORKS_OUT = re.compile(r"\$(?!\{[A-Za-z_]\w*\}|[A-Za-z_])|[`\\]")
# And nothing in one like this ends a word or a command, wherever it stands.
_ONE_WORD = re.compile(r"([\"']?)[\w@%+=:,./~-]*+\1")
# No part of a value: `; rm x`, `| sh`, `$(x)`.
_IS_CODE = re.compile(r"\$\(|`|[;&|]\s|\s[;&|]")
# These say which programs and files are loaded, and hold no key.
LOADS = (
    r"PATH|(node|python|class|go|perl|ruby|cd|c|cplus_include|library|pkg_config)_?PATH"
    r"|(node|java|java_tool|_java|jdk_java)_OPTIONS|(java|maven|gradle|sbt)_OPTS|RUBYOPT"
    r"|PERL5\w*|RUBYLIB|PYTHON\w*|PYTEST_ADDOPTS|LD_\w+|DYLD_\w+|\w*PRELOAD\w*|\w*ASKPASS"
    r"|(go|rust|c|cxx|ld|make)FLAGS|BASH_ENV|ENV|IFS|HOME|SHELL|EDITOR|VISUAL|PAGER|BROWSER"
    r"|PROMPT_COMMAND|GIT_(ssh\w*|editor|pager|dir|work_tree|exec_path|config\w*|external_diff"
    r"|template_dir|sequence_editor|proxy_command)"
    r"|(npm_config_)?((script[_-])?shell|node[_-]options|registry|prefix|ignore[_-]scripts"
    r"|(user|global)config)"
)
_LOADS = re.compile(LOADS, re.IGNORECASE)
# One of them on a further line of a quotation. A shell reads that as a part of the value, but
# npm and Docker read such a file line by line.
_LOADS_ON_A_LINE = re.compile(
    rf"(?<!\s)[^\S\n\r]*+[\n\r]\s*+(?P<set>(?:export\s++)?[\"']?(?:@[\w.~-]++:)?(?P<name>{LOADS})[\"']?"
    rf"{_SPACE}*+[=:])(?P<value>[^\n\r]*+)",
    re.IGNORECASE,
)
# The name of a key, and not of where one is.
_NAMES_A_KEY = (
    r"[\w.-]{0,60}?(?:key|token|secret|(?<!ask)pass|pwd|auth|credential|cookie|session"
    r"|mnemonic|phrase|(?<![a-z])(?:pw|seed|salt)(?![a-z]))"
)
_NAMES_A_KEY += r"[\w.-]{0,60}(?<!path)"
_IS_KEYS = re.compile(_NAMES_A_KEY, re.IGNORECASE)
# What a key looks like, or is said to be one, on any line of such a file. Not the name of a
# setting, or a long path. By itself on a line it can be a program, so that says more.
_KEY = re.compile(
    rf"(?<![\w+-])(?=[\w+-]*\d)[\w+-]{{20,}}+(?!=[^=\s]|{_SPACE}+=|[\"']?:[\s\"'])=*"
    r"|(?<![\w+/-])(?=[\w+/-]*\d)(?=[\w+/-]*[A-Z])[\w+/-]{40,}+=*"
)
_SAID_TO_BE_ONE = re.compile(
    rf"(?<![\w.-])({_NAMES_A_KEY}(?![\w.-])[\"']?(?:=|:(?=[\s\"']){_SPACE}*))"
    r"(?:\"[^\"\s$`]+\"|'[^'\s$`]+'|[^\s\"'`$&;|()<>]+)",
    re.IGNORECASE,
)
# In a quotation a private key goes on over lines that have nothing but its letters, up to
# the line that says where it ends.
_LINES_OF_ONE = (
    r"-----BEGIN[^\"'\n]*+(?:\n(?!-----END)[\w+/=-]*+\r?)*+\n-----END[ \w-]*+(?:\r?\n)?"
)
_UNDER_A_KEYS_NAME = re.compile(
    rf"(?<![\w.-])({_NAMES_A_KEY}(?![\w.-])[\"']?(?:=|{_SPACE}++={_SPACE}*+"
    rf"|:(?=[\s\"']){_SPACE}*+))(?:\"(?:{_LINES_OF_ONE}|[^\"\n]*+)\""
    rf"|'(?:{_LINES_OF_ONE}|[^'\n]*+)'|(?![\"'])[^\s;&|]++)",
    re.IGNORECASE,
)
# What Java gets, in what says what it loads.
_OF_JAVA = re.compile(rf"(-D{_NAMES_A_KEY}=)[^\s\"'`$&;|()<>]+", re.IGNORECASE)
_IS_JAVAS = re.compile(r"java|maven|gradle|sbt", re.IGNORECASE)
_IS_AN_ADDRESS = re.compile(r"registry$", re.IGNORECASE)
# The first line of a private key, and that with the letters that come after it, in a file or
# in code. A mask over so many lines could take others with it.
_OF_A_PRIVATE_KEY = r"PRIVATE KEY(?: BLOCK)?-----"
_HAS_A_PRIVATE_KEY = re.compile(
    rf"-----BEGIN [A-Z ]{{0,20}}{_OF_A_PRIVATE_KEY}(?:\\[nr]|[\s\"'+,.\\]|[bruf](?=[\"'])|[\w-]{{4,20}}: [^\n]{{0,80}}\n)*+"
    r"[A-Za-z0-9+/]{16}",
    re.IGNORECASE,
)
# This one is only ever run as code.
_IS_RUN = re.compile(r"(^|[/\\])\.envrc$", re.IGNORECASE)
# Each of the settings that a shell finds, in its turn, and what stands between two of them.
_IN_ITS_TURN = re.compile(rf"([ \t;\r\n]++|#.*+)|{_OF_CODE}")
# In a file that is run as code, a value that can be a command or a part of one: one of
# several words, a path, or a plain word.
_CAN_RUN = re.compile(r"[\s$`/\\]|^[\"']?[a-z]{1,11}[\"']?$", re.IGNORECASE)


def for_a_model(path: str, raw: bytes, *, runs: bool = False) -> str | None:
    """The text of a file on the person's own computer. None for one that no model is
    shown. ``runs``: the command runs it as code."""
    return _shown(path, judged_text(raw), runs)


def for_its_places(path: str, text: str, *, runs: bool = True) -> str:
    """``text`` of a file for the places that it names: none where no model is shown it. A
    key can be written as a path is, so no place is one that stands under a key's name in
    settings, but for a command, or in what is hidden of any other file."""
    text = text.removeprefix("\ufeff")
    shown = _shown(path, text, runs)
    if shown is None or not is_settings_file(path):
        return shown or ""
    settled = _settled(text)
    # After that a quotation takes no more than its line: it can be one that ends there.
    return _IN_ITS_TURN.sub(_but_a_keys_value, text[:settled]) + _UNDER_A_KEYS_NAME.sub(
        lambda it: it[0] if _IS_CODE.search(it[0]) else it[1], text[settled:]
    )


def _but_a_keys_value(found: re.Match[str]) -> str:
    between, before, name, is_set_to, value = found.groups()
    if between or not _IS_KEYS.fullmatch(name) or _IS_CODE.search(value):
        return found[0]
    return "\n".join([before + name + is_set_to, *_loaded_within(value)])


def _shown(path: str, text: str, runs: bool) -> str | None:
    if is_settings_file(path):
        shown = without_values(text, runs=runs or _IS_RUN.search(path) is not None)
        return None if re.search(_OF_A_PRIVATE_KEY, shown) else shown
    if holds_secrets(path) or _HAS_A_PRIVATE_KEY.search(text):
        return None
    return without_secrets(path, text, runs=runs)


def without_values(text: str, *, runs: bool = False) -> str:
    text = text.removeprefix("\ufeff")
    settled = _settled(text)
    lines: list[str] = []
    at = 0
    while at < len(text):
        line, at = _line(text, at, runs, settled)
        if line:
            lines.append(line)
    return "\n".join(lines)


def _settled(text: str) -> int:
    """Where the lines end at its start on which a shell finds only settings."""
    only_sets = _ONLY_SETS.match(text)
    return only_sets.end() if only_sets else 0


def _line(text: str, at: int, runs: bool, settled: int) -> tuple[str, int]:
    """What is shown of the line that starts there, and where the next one does: a
    quotation can take it over several."""
    said = ""
    is_shown = True
    while setting := (_SETTING_OF_CODE if runs else _SETTING).match(text, at):
        before, name, is_set_to, value = setting.groups()
        at = setting.end()
        is_key = _IS_KEYS.fullmatch(name) is not None
        is_shown = _LOADS.fullmatch(name) is not None and not is_key
        said += before + name + is_set_to
        if is_shown or not value:
            said += _what_it_loads(name, value)
        elif runs and not is_key and _CAN_RUN.search(value):
            # Another line can run it, as `$NAME` does.
            said += _without_keys(value, HIDDEN)
        else:
            said += HIDDEN if _is_one(setting, settled) else _AND_MORE
            said = "\n".join([said, *_loaded_within(value)])
    end = text.find("\n", at)
    end = len(text) if end < 0 else end
    if (_NO_MORE_CODE if runs else _NO_MORE).fullmatch(text, at, end):
        return said.strip(), end + 1
    rest = _without_keys(text[at:end], _AND_MORE)
    if is_shown or runs or _IS_CODE.search(rest):
        return (said + rest).strip(), end + 1
    said = said.strip().removesuffix(_AND_MORE).removesuffix(HIDDEN)
    return said + _AND_MORE, end + 1


def _loaded_within(value: str) -> list[str]:
    """Each line of a quotation that says what is loaded, as it is shown by itself."""
    return [
        line["set"] + _what_it_loads(line["name"], line["value"])
        for line in _LOADS_ON_A_LINE.finditer(value)
        if not _IS_KEYS.fullmatch(line["name"])
    ]


def _what_it_loads(name: str, value: str) -> str:
    """A place or a program can look like a key, but where the value is an address."""
    is_address = _IS_AN_ADDRESS.search(name) is not None
    value = without_usual_keys(value, HIDDEN if is_address else EITHER)
    one = None if is_address else NOTHING
    value = without_passwords(value, is_for_a_shell=not is_address, one=one)
    return hidden_in(_OF_JAVA, value) if _IS_JAVAS.search(name) else value


def _is_one(setting: re.Match[str], settled: int) -> bool:
    """Whether what it is set to is one value to a shell too, and stays one."""
    if setting.end() <= settled:
        return _WORKS_OUT.search(setting[4]) is None
    of_code = _SETTING_OF_CODE.fullmatch(setting[0])
    return of_code is not None and _ONE_WORD.fullmatch(of_code[4]) is not None


def _without_keys(text: str, stands_for_one: str) -> str:
    """In a file that is there to hold them."""
    shown = hidden_in(_SAID_TO_BE_ONE, _KEY.sub(stands_for_one, text), EITHER)
    return without_passwords(without_usual_keys(shown), is_for_a_shell=True)
