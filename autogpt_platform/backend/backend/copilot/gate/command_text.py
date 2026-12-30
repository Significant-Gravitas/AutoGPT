"""The text of a command, with what it tells of itself put in, for those that go by its words
(``places_outside``). To read one as its shell does is for ``shell_commands``.
"""

import re

# A name that a command sets, to a text that stands there or to more than that, one that it
# uses, and any other word. Not one that it sets only for the program that comes next, as in
# `x=1 make`. What a repetition has it keeps (`++`), or a long text would take minutes.
_NAME = re.compile(
    r"\b(\w+)=(?:\"((?:\$PWD\b|[^\"$`]){0,100}+)\"|'([^']{0,100}+)'"
    r"|((?:\$PWD\b|[^\s\"'$`;&|)]){0,100}+))(?=[ \t]*+(?:[;&|)\n]|$|\w+=))"
    r"|\bfor (\w+) in ([^\s;$`]{1,100}+)(?=[^;\n$`]{0,500}+[;\n])"
    r"|\b(\w+)\+?=|\$(?:(\w+)|\{(\w+)\})|(?<!\$\{)\b(\w+)|([()])"
)
# So much is put in for names in all.
_MOST_PUT_IN = 50_000
_ASKS_WHERE = re.compile(r"\$\(pwd\)|`pwd`")
# That is what comes after it, and nothing where a line ends with it.
_ESCAPED = re.compile(r"\\(?:([\w./~-])|\r?\n)")
# `$'…'` is in quotes too.
_IN_OTHER_QUOTES = re.compile(r"\$(?=[\"'])")
_ENDS_WITH_IT = re.compile(r"\^\r?\n")
# A line with nothing else on it. Not a script's first one, or what C has.
_COMMENT = re.compile(
    r"^[ \t]*#(?!!|[ \t]*(?:include|import|define)\b).*$", re.MULTILINE
)
# A text that is fed to a command, down to a line that ends it, and the file that one is
# written to.
_FED = re.compile(r"(?<!<)<<(?!<)-?\s*([\"']?)([A-Za-z_]\w*)\1")
_WRITES = re.compile(r"\b(?:cat|tee)\b")
_INTO = re.compile(r">>?\s*([^\s|&;<>]+)|\btee\s+(?:-a\s+)?([^\s|&;<>]+)")
# A command whose output stands for it, with no other one in it, and what is put there for
# it. That is a name too, so that it can be a part of a word.
_WORKED_OUT = re.compile(r"\$\(([^()]*+)\)|`([^`]*+)`")
_IN_ITS_PLACE = re.compile(r"\$__(\d+)__")
_MOST_IN_ONE_ANOTHER = 10


def without_comments(text: str) -> str:
    return _COMMENT.sub("", text)


def with_what_it_sets(command: str, is_windows: bool) -> str:
    """``command`` on a line for each, and on macOS and Linux with the text that it sets a
    name to in the place of that name, from there on."""
    if is_windows:
        return _ENDS_WITH_IT.sub("", command)
    told: dict[str, str] = {}
    room, depth = _MOST_PUT_IN, 0

    def put(it: re.Match[str]) -> str:
        nonlocal room, depth
        name, double, single, plain, each, first, *rest = it.groups()
        other, used, in_braces, word, bracket = rest
        if used or in_braces:
            stands_for = told.get(used or in_braces, it[0])
            room -= len(stands_for)
            return stands_for if room > 0 else it[0]
        if bracket:
            depth += 1 if bracket == "(" else -1
        elif other or word or depth > 0:
            # Such as `read x`, which sets it as well, or `(x=1)`, which sets it in there.
            told.pop(other or word or name or each, None)
        else:
            told[name or each] = double or single or plain or first or ""
        return it[0]

    command = _ASKS_WHERE.sub("$PWD", without_comments(command))
    command = _IN_OTHER_QUOTES.sub("", _ESCAPED.sub(lambda it: it[1] or "", command))
    return _NAME.sub(put, command)


def without_quotes(word: str) -> str:
    return word.replace('"', "").replace("'", "")


def apart(command: str) -> tuple[str, list[tuple[str, str]]]:
    """What the shell itself reads, and each text that is fed to something, after the name
    of the file that it is written to, if it is."""
    own: list[str] = []
    fed: list[tuple[str, list[str]]] = []
    ends: list[str] = []
    for line in command.split("\n"):
        if ends and line.strip() == ends[0]:
            ends.pop(0)
        elif ends:
            fed[-1][1].append(line)
        else:
            own.append(line)
            ends = [tag for _, tag in _FED.findall(line)]
            is_written = ends and "|" not in line and _WRITES.search(line)
            into = _INTO.search(line) if is_written else None
            fed.append((without_quotes(into[1] or into[2]) if into else "", []))
    return "\n".join(own), [(path, "\n".join(text)) for path, text in fed if text]


class WorkedOut:
    """The commands in a text whose output stands for them, apart from it."""

    def __init__(self, text: str) -> None:
        # Each as it is written, and without what is around it.
        self._all: list[tuple[str, str]] = []
        text = re.sub(r"\$_+", "$_", text)  # Those names are taken.
        for _ in range(_MOST_IN_ONE_ANOTHER):
            text, count = _WORKED_OUT.subn(self._put_away, text)
            if not count:
                break
        # The text with a name for each.
        self.text = text

    def those_in(self, text: str) -> list[str]:
        """The ones that have their names in ``text``, a part of this one, and those in
        them."""
        found = [self._all[int(n)][1] for n in _IN_ITS_PLACE.findall(text)]
        return found + [more for one in found for more in self.those_in(one)]

    def as_written(self, text: str) -> str:
        while _IN_ITS_PLACE.search(text):
            text = _IN_ITS_PLACE.sub(lambda it: self._all[int(it[1])][0], text)
        return text

    def _put_away(self, it: re.Match[str]) -> str:
        self._all.append((it[0], it[1] or it[2] or ""))
        return f"$__{len(self._all) - 1}__"
