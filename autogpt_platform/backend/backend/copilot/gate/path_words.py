"""The words of a command, or of a file, that are written as a path on the person's own
computer (``places_outside``).

Nothing here reads a text as its shell does. In a command, what is written as a path mostly
is one. In a file, or in quotes, a route, a pattern or a comment is written so as well: there
only a path to where people keep files counts.
"""

import re
from collections.abc import Iterator

from .command_text import without_quotes
from .installed_programs import FOLDER, IN_QUOTES, PROGRAM
from .settings_files import LOADS

# Any part of one can be in quotes. What a repetition has it keeps (`++`), here and below, and
# what is looked for from many places ends somewhere, or one long text would hold up
# everything else for seconds.
_QUOTED = r"\"[^\"]*\"|'[^']*'"
_WORD = re.compile(rf"(?:{_QUOTED}|[^\s\"'&|;,()<>=])++")
_IN_QUOTES = re.compile(r"\"([^\"]*)\"|'([^']*)'")
# From the start of a word, or right after an option: `-I/tmp/x`.
_AFTER = r"(?:-[\w-]{0,30}?|@(?=[/.])|#!)?"
_UP = r"(?:[^$`]*/)?\.\.(?:/.*)?"
_BY_NAME = r"(?:\$\{?(?:HOME|TMPDIR|TMP|TEMP|OLDPWD|XDG_\w+)\}?|~(?!\d)[\w.-]*)"
_KEPT = (
    r"(?:/+(?:tmp|var/(?:tmp|folders|lock|crash|lib|www)|run/(?:user|lock|media)|private|dev/shm"
    r"|Users|home|root|opt|srv|mnt|media/[^/\s]+|Volumes|workspaces?|usr/local)"
    rf"|{_BY_NAME})"
)
_UP_THERE = r"(?:[^$%]*[\\/])?\.\.(?:[\\/].*)?"
_KEPT_THERE = (
    r"(?:[A-Za-z]:[\\/]|\\\\[\w.-]+\\|~[\\/]|(?:%|\$env:)(?:TEMP|TMP|USERPROFILE|HOMEPATH"
    r"|(?:LOCAL)?APPDATA|PROGRAMDATA|PUBLIC)\b)"
)
# Any path, one that a word in quotes is all of, and one to where people keep files.
_ON_POSIX = [
    re.compile(rf"{_AFTER}(/.*|{_BY_NAME}(?:/.*)?|{_UP})"),
    re.compile(rf"{_AFTER}(/+[^/\s].*|{_BY_NAME}(?:/.*)?|{_UP})"),
    re.compile(rf"{_AFTER}({_KEPT}/+[^/\s].*|{_UP})"),
]
_ON_WINDOWS = [
    re.compile(
        rf"(?:[-/]\w*?)?((?:{_KEPT_THERE}|[A-Za-z]:(?=\.\.|$)|\\[\\\w.]).*|{_UP_THERE})",
        re.IGNORECASE,
    ),
    re.compile(rf"((?:{_KEPT_THERE}|\\[\w.]).*|{_UP_THERE})", re.IGNORECASE),
    re.compile(rf"({_KEPT_THERE}.*|{_UP_THERE})", re.IGNORECASE),
]
# With what stands right after it. The person's own search path is that of every command.
_FILLED_IN = (
    re.compile(
        r"\$(?:\{!?(?!PATH\b)[A-Za-z_][^{}]*\}|(?!PATH\b)[A-Za-z_]\w*|[@*1-9])[\w./-]*"
    ),
    re.compile(r"(?:%(?!PATH%)\w+%|\$(?:env:)?\w+)[\w.\\/-]*", re.IGNORECASE),
)
_IN_SINGLE_QUOTES = re.compile(r"'[^']*'")
_NO_PLACE = re.compile(
    r"/+dev/(?:null|zero|std\w+|tty|u?random|fd/\d+)|/+\**/*|\*+/+", re.IGNORECASE
)
# A command, up to where the next one starts, and the program that it starts.
_ONE = re.compile(rf"(?:{_QUOTED}|>&|&>|[^\"';&|\n])++")
# What can stand before it is looked for from each place where a command can start. So but for
# quotes, `${a}` and `{}` there is no such place in it, or each would be read many times over.
_SET_TO = rf"(?:{_QUOTED}|\$\{{[^{{}}]{{0,80}}+\}}|[^\s\"'`{{;&|()])*+"
_BEFORE_IT = (
    rf"(?:#!)?[\s(){{}}!]{{0,20}}+(?:(?:\w++\+?={_SET_TO}|-[^\s`{{;&|()]++(?:\{{\}})?|\{{\}}|env"
    r"|sudo|doas|exec|time|g?timeout|\d++[smh]?|nice|nohup|setsid|stdbuf|caffeinate|watch"
    r"|xargs|command|builtin|then|do|else|if|while|until)\s++){0,20}+"
)
_STARTS = re.compile(rf"{_BEFORE_IT}[\"']?(?:[^\s\"']*[/\\])?([\w.+-]+|\[\[?)")
_INSTALLED = re.compile(
    rf"((?:^|[\n;&|(`{{]){_BEFORE_IT})(?:([\"']){IN_QUOTES}\2|{PROGRAM})(?=[\s;&|)]|$)"
)
# Installed programs, as the first ones on a search path, `[[ $a =~ b ]]`, and `</p>`.
_NONE_OF_THEM = re.compile(
    rf"(\bPATH=[\"']?)(?:(?:\$\{{?PATH\}}?|{FOLDER}/?)(?::|(?=[\s\"';&|)]|$)))++|=~(?=\s)"
    r"|</[A-Za-z][\w-]*>"
)
_A_SHELL = re.compile(r"(?:ba|z|da|k|fi)?sh|eval|source|\.|cmd|powershell|pwsh")
# These get patterns and text in quotes.
_OF_TEXT = re.compile(
    r"[ef]?grep|rg|ag|ack|g?sed|[gm]?awk|jq|yq|echo|printf|tr|cut|perl"
)
# These run nothing that they are given. Any other program can, or load it.
_RUNS_NOTHING = re.compile(
    r"\[\[?|test|echo|printf|kill|pkill|killall|gh|curl|wget|xh|https?|[ef]?grep|rg|ag|ack"
    r"|jq|yq|cat|ls|head|tail|wc|mkdir|rmdir|touch|rm|cp|mv|ln|chmod|chown"
    r"|date|sleep|read|g?stat|diff|cmp|sort|uniq|basename|dirname|(?:g?real|read)(?:path|link)"
    r"|tee|tar|zip|unzip|gzip|gunzip|ffmpeg|ffprobe|convert|magick|identify|exiftool|for|case"
    r"|in|esac|fi|done|return|exit|local|declare|typeset|export|unset|set|shift|cd|pushd|popd"
    r"|lsof|ps|du|df|which|type|cut|tr|paste|seq|expr|bc|let|say|pbcopy|redis-cli|scp|rsync"
    r"|trap|wait|file|od|xxd|base64|md5|sha\d*sum|openssl"
)
_ONLY_SETS = re.compile(rf"\s*(?:\w+\+?=(?:{_QUOTED}|[^\s\"'])*+\s*)++")
# These run something only where they are given a setting, or a file with code.
_RUNS_BY_OPTION = {
    "git": re.compile(r"\s-c\s"),
    **dict.fromkeys(("sed", "gsed", "awk", "gawk", "mawk"), re.compile(r"\s-f")),
}
# Where it goes to, or sends a tool to, and what it sets for all that it runs.
_TARGET = rf"((?:{_QUOTED}|[^\s\"'&|;)])++)"
_SETS = re.compile(rf"\b(?:{LOADS})={_TARGET}", re.IGNORECASE)
_GOES_TO = re.compile(
    r"(?:\b(?:cd|chdir|pushd)\s+(?:(?:/d|-\S+)\s+){0,20}+|\s-C\s*|\s--(?:prefix|cwd|chdir|rootdir"
    rf"|directory|work-tree|git-dir|project|manifest-path)[\s=]+){_TARGET}"
)
_GOES_WITH_NO_SPACE = re.compile(rf"\b(?:cd|chdir)(?=[.\\/]){_TARGET}", re.IGNORECASE)
# On macOS and Linux with nothing after it, that is home.
_GOES_HOME = re.compile(
    r"(?:^|[\n;&|(`{\"'])[ \t]*+(?:cd|pushd)[ \t]*+\r?(?=$|[\n;&|)}])"
)


class PathWords:
    """Finds them as they are written on one system."""

    def __init__(self, is_windows: bool) -> None:
        self._is_windows = is_windows
        self._any, self._alone, self._kept = _ON_WINDOWS if is_windows else _ON_POSIX
        self._filled_in = _FILLED_IN[is_windows]

    def in_a_command(self, text: str) -> Iterator[str]:
        """Also what is filled in where a program gets it that can run it or load it."""
        for one, program in _commands_in(text):
            yield from self._in_one(one, program)
            of_it = one if _can_load(program, one) else " ".join(self._set_in(one))
            # What stands in single quotes only another shell fills in.
            if not _A_SHELL.fullmatch(program):
                of_it = _IN_SINGLE_QUOTES.sub(" ", of_it)
            yield from self._filled_in.findall(of_it)

    def all_in(self, text: str) -> Iterator[str]:
        for word in _WORD.findall(text):
            yield from self._listed(without_quotes(word))

    def in_a_file(self, text: str, *, is_for_a_shell: bool) -> Iterator[str]:
        """``is_for_a_shell``: what is in it is written as in a command."""
        if not is_for_a_shell:
            yield from self._found(_without_programs(text), [self._kept] * 3)
            return
        for one, program in _commands_in(text):
            yield from self._in_one(one, program)

    def goes_to(self, text: str) -> Iterator[str]:
        for target in map(without_quotes, _GOES_TO.findall(text)):
            yield "$OLDPWD" if target == "-" else target
        if self._is_windows:
            yield from map(without_quotes, _GOES_WITH_NO_SPACE.findall(text))
        elif _GOES_HOME.search(text):
            yield "~"

    def is_kept(self, place: str) -> bool:
        """Whether it leads to where people keep files."""
        return self._kept.fullmatch(f"{place}/x") is not None

    def _in_one(self, one: str, program: str) -> Iterator[str]:
        alone = self._kept if _OF_TEXT.fullmatch(program) else self._alone
        deep = self._any if _A_SHELL.fullmatch(program) else self._kept
        yield from self._found(one, [self._any, alone, deep])

    def _set_in(self, text: str) -> list[str]:
        """What says what other programs load."""
        return [found[found.lastindex or 0] for found in _SETS.finditer(text)]

    def _found(
        self, text: str, patterns: list[re.Pattern[str]], in_quotes: int = 0
    ) -> Iterator[str]:
        """``patterns``: for a word, for one in quotes, and for one in more than that,
        where that is any path only in what is for a shell."""
        for word in _WORD.findall(text):
            plain = without_quotes(word)
            is_a_command = patterns[2] is self._any and re.search(r"\s", plain)
            is_path = patterns[in_quotes or int(word[0] in "\"'")]
            for each in self._listed(plain) if not is_a_command else ():
                path = found[1] if (found := is_path.fullmatch(each)) else ""
                if path and not _NO_PLACE.fullmatch(path):
                    yield path
            if is_a_command or not self._kept.fullmatch(plain):
                for double, single in _IN_QUOTES.findall(word):
                    inner = _without_programs(double or single)
                    yield from self._found(inner, patterns, 2)

    def _listed(self, word: str) -> list[str]:
        """`/a:/b` lists two, and `${A:-/b}` has one in it. An address does not."""
        word = re.sub(r"^[\w+]*\bfile:/*(?=/|[A-Za-z]:)", "", word)
        if not self._is_windows:
            word = re.sub(r"\$\{\w+:?[-+?]([^{}]*)\}?", r":\1", word)
        parts = [word] if self._is_windows else re.split(r":(?!//)", word)
        return list(map(_without_brackets, parts))


def _commands_in(text: str) -> Iterator[tuple[str, str]]:
    """Each with the program that it starts, or none."""
    for one in _ONE.findall(_without_programs(text)):
        yield one, found[1] if (found := _STARTS.match(one)) else ""


def _without_brackets(part: str) -> str:
    """Those around it, as in `{/tmp/a,b}` or in code."""
    if "${" not in part:
        return part.strip("{}[]")
    is_one_more = part.endswith("}") and part.count("}") > part.count("{")
    return part[:-1] if is_one_more else part


def _can_load(program: str, one: str) -> bool:
    """Whether what the command ``one`` gives its ``program`` can be run or loaded."""
    if by_option := _RUNS_BY_OPTION.get(program):
        return by_option.search(one) is not None
    runs_nothing = not program or _RUNS_NOTHING.fullmatch(program)
    return not (runs_nothing or _ONLY_SETS.fullmatch(one))


def _without_programs(text: str) -> str:
    """An installed one by its name alone, as it is written with no path."""
    return _INSTALLED.sub(_by_its_name, _NONE_OF_THEM.sub(r"\1", text))


def _by_its_name(found: re.Match[str]) -> str:
    name = re.split(r"[/\\]", found[0].rstrip("\"'"))[-1]
    return found[1] + re.sub(r"\.(?:exe|cmd|bat|com)$", "", name, flags=re.IGNORECASE)
