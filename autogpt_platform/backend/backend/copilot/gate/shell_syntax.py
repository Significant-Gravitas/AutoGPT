"""A shell command as bash reads it: its simple commands, and the marks between them
that say which run, and in whose shell.

Quotes, comments, heredocs and arithmetic are told apart from commands. A subshell,
group, loop, condition, function or substitution is read for the commands in it.
"""

import re
from typing import Literal

from pydantic import BaseModel

Mark = Literal[
    "command",
    # What opens a block of commands, up to its "end". A subshell, or a substitution,
    # is a shell of its own. The others run in the shell they are in: a group once, a
    # loop any number of times, one of the branches or none, a function when called.
    "subshell",
    "group",
    "loop",
    "branches",
    "function",
    "end",
    # Among branches: what comes next runs after what came before, a condition or a
    # branch that falls through, and where the next one starts.
    "then",
    "else",
    # How one command follows another; ";" stands for a newline too.
    ";",
    "&",
    "&&",
    "||",
    "|",
]

# After the file descriptor it names. `<(` and `>(` are substitutions.
_REDIRECT = re.compile(r"(\d*)(<<<|<<-?|<>|<&|<(?!\()|>>|>&|>\||>(?!\()|&>>?)")
_OPERATOR = re.compile(r";;&|;;|;&|;|&&|&(?!>)|\|\||\|&|\||\n")
_JOINS: dict[str, Mark] = {"&&": "&&", "||": "||", "|": "|", "|&": "|"}
_BRANCH_ENDS = frozenset({";;", ";&", ";;&"})
# `name() {` or `function name {`, up to the bracket its body opens with.
_FUNCTION = re.compile(
    r"(?:function[ \t]+([\w.:-]++)[ \t]*(?:\([ \t]*\))?|([\w.:-]++)[ \t]*\([ \t]*\))"
    r"\s*([({])"
)
_PLAIN = re.compile(r"[^ \t\n;&|()<>'\"\\$`]+")
_PLAIN_IN_QUOTES = re.compile(r"[^\"\\$`]+|.", re.DOTALL)
_ANSI_QUOTED = re.compile(r"\$'((?:[^'\\]++|\\.)*+)'", re.DOTALL)
_BACKTICKS = re.compile(r"`((?:[^`\\]++|\\.)*+)`", re.DOTALL)
_BRACKET = re.compile(r"[()]")
# How far past a `((` its end is looked for, as a run of them looks at each one.
_MAX_ARITHMETIC_CHARS = 2_000
# What each keyword opens, and the word that closes it.
_BLOCKS: dict[str, tuple[Mark, str]] = {
    "{": ("group", "}"),
    "if": ("branches", "fi"),
    "case": ("branches", "esac"),
    "for": ("loop", "done"),
    "select": ("loop", "done"),
    "while": ("loop", "done"),
    "until": ("loop", "done"),
}
# These, the ones a command comes right after, and the opening of a test.
_KEYWORDS = frozenset({*_BLOCKS, "then", "do", "elif", "else", "!", "[["})


class SimpleCommand(BaseModel):
    # As written, to name a run that cannot be followed.
    text: str
    # Unquoted; what the shell fills in stays as written (``$DIR/x.sh``).
    words: list[str]
    # The files that feed its stdin, None for text in the command itself. Another
    # descriptor stays as written (``<&3``).
    stdin: list[str | None]


class Step(BaseModel):
    mark: Mark
    command: SimpleCommand | None = None
    # The function whose body a "function" opens; empty where that is a subshell, so a
    # call to it leaves the caller's shell alone.
    name: str = ""


class Syntax(BaseModel):
    steps: list[Step]
    # A quote, bracket or block was left open, so the rest could not be read.
    unfinished: bool


def read_syntax(text: str) -> Syntax:
    reader = _Reader(text)
    try:
        reader.read()
    except (_Unfinished, RecursionError):  # The latter: nested too deep to read.
        return Syntax(steps=reader.steps, unfinished=True)
    return Syntax(steps=reader.steps, unfinished=False)


class _Unfinished(Exception):
    pass


class _Heredoc(BaseModel):
    tag: str
    strip_tabs: bool
    # Its tag is quoted, so the shell runs nothing in its body.
    literal: bool


class _Level(BaseModel):
    """The commands up to ``closer``, and the one being read."""

    closer: str
    # Up to this, no word is a command's: the `)` of a `case`'s subject and pattern or
    # of an array, the `]]` of a test.
    skip_to: Literal["", ")", "]]"]
    # Next come a `for`'s own words, not a command.
    header: bool
    # A `&&`, `||` or `|` came last, so a newline does not end the list.
    joined: bool = False
    words: list[str] = []
    stdin: list[str | None] = []
    start: int | None = None
    end: int = 0


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0
        self.steps: list[Step] = []
        # Opened on the line being read; their bodies start on the next one.
        self.heredocs: list[_Heredoc] = []

    def read(self, opener: str = "", closer: str = "") -> None:
        """Every command up to ``closer``, or to the end of the text."""
        level = _Level(
            closer=closer,
            skip_to=")" if opener == "case" else "",
            header=opener in ("for", "select"),
        )
        closed = False
        while not closed and self.at < len(self.text):
            closed = self._skip(level) if level.skip_to else self._step(level)
        if not closed and (closer or level.skip_to):
            raise _Unfinished
        self._end_command(level)

    def _step(self, level: _Level) -> bool:
        """Reads what comes next; True when that closed the level."""
        text, at = self.text, self.at
        if text[at] in " \t":
            self.at += 1
        elif text.startswith("\\\n", at):
            self.at += 2
        elif text[at] == "#":
            self.at = self._line_end()
        elif match := _OPERATOR.match(text, at):
            self.at = match.end()
            self._operator(level, match[0])
        else:
            level.joined = False
            return self._part(level)
        return False

    def _part(self, level: _Level) -> bool:
        """A redirect, a block of commands, a bracket or a word."""
        text, at = self.text, self.at
        if match := _REDIRECT.match(text, at):
            self._redirect(level, match)
        elif level.start is None and (match := _FUNCTION.match(text, at)):
            self.at = match.end()
            name, closer = match[1] or match[2], "}"
            if match[3] == "(":
                name, closer = "", ")"
            self.steps.append(Step(mark="function", name=name))
            self.read(closer=closer)
            self._mark("end")
        elif text[at] == "(" and level.words and text[at - 1] == "=":
            level.skip_to = ")"  # `x=(…)`
        elif text[at] == "(":
            if not (text.startswith("((", at) and self._arithmetic()):
                self.at += 1
                self._subshell()
        elif text[at] == ")":
            if level.closer != ")":
                raise _Unfinished
            self.at += 1
            return True
        else:
            return self._read_word(level)
        return False

    def _skip(self, level: _Level) -> bool:
        """A step towards ``skip_to``; True for a ``case`` that ends instead."""
        char = self.text[self.at]
        if char == "#":
            self.at = self._line_end()
        elif char in " \t\n()|&;<>":
            self.at += 1
            if char == level.skip_to:
                level.skip_to = ""
            elif char == "\n":
                self._skip_heredocs()
        elif level.skip_to == "]]":
            level.skip_to = "" if self._word() == "]]" else "]]"
        else:
            return self._word() == level.closer == "esac"
        return False

    def _read_word(self, level: _Level) -> bool:
        start = self.at
        word = self._word()
        # A keyword is one only unquoted and first, or after `time`, which times a
        # whole block too.
        if word == self.text[start : self.at] and level.words in ([], ["time"]):
            if word == level.closer:
                return True
            if word in _KEYWORDS and not level.header:
                self._keyword(level, word)
                return False
        if level.header and word == "do" and len(level.words) == 1:
            self._end_command(level)  # `for x do`, which goes over the arguments.
            return False
        level.start = start if level.start is None else level.start
        level.words.append(word)
        level.end = self.at
        return False

    def _keyword(self, level: _Level, word: str) -> None:
        if word == "[[":
            level.skip_to = "]]"
        elif word in _BLOCKS:
            mark, closer = _BLOCKS[word]
            self._mark(mark)
            self.read(word, closer)
            self._mark("end")
        elif word in ("elif", "else"):
            self._mark("else")
        elif word == "then":
            self._mark("then")

    def _operator(self, level: _Level, operator: str) -> None:
        if operator == "\n":
            self._skip_heredocs()
            if level.joined:
                return
        self._end_command(level)
        level.joined = operator in _JOINS
        if level.closer == "esac" and operator in _BRANCH_ENDS:
            level.skip_to = ")"
            if operator != ";;":
                self._mark("then")
            self._mark("else")
        else:
            self._mark(_JOINS.get(operator, "&" if operator == "&" else ";"))

    def _end_command(self, level: _Level) -> None:
        if level.words and not level.header:
            command = SimpleCommand(
                text=self.text[level.start : level.end],
                words=level.words,
                stdin=level.stdin,
            )
            self.steps.append(Step(mark="command", command=command))
        level.words, level.stdin, level.start, level.header = [], [], None, False

    def _mark(self, mark: Mark) -> None:
        self.steps.append(Step(mark=mark))

    def _subshell(self) -> None:
        """Commands in a shell of their own, up to its ``)``."""
        self._mark("subshell")
        self.read(closer=")")
        self._mark("end")

    def _redirect(self, level: _Level, match: re.Match[str]) -> None:
        descriptor, operator = match.groups()
        level.start = self.at if level.start is None else level.start
        self.at = match.end()
        while self.text.startswith((" ", "\t"), self.at):
            self.at += 1
        start = self.at
        target = self._word()
        level.end = self.at
        if operator in ("<<", "<<-") and self.at > start:
            literal = target != self.text[start : self.at]
            self.heredocs.append(
                _Heredoc(tag=target, strip_tabs=operator == "<<-", literal=literal)
            )
        if operator.startswith("<") and descriptor in ("", "0"):
            fed_by = {"<": target, "<>": target, "<&": f"<&{target}"}
            level.stdin.append(fed_by.get(operator))

    def _skip_heredocs(self) -> None:
        """Past the bodies of the heredocs opened on the line before."""
        heredocs, self.heredocs = self.heredocs, []
        for heredoc in heredocs:
            start = end = self.at
            while self.at < len(self.text):
                stop = self._line_end()
                line = self.text[self.at : stop]
                self.at = min(stop + 1, len(self.text))
                if (line.lstrip("\t") if heredoc.strip_tabs else line) == heredoc.tag:
                    break
                end = self.at
            if not heredoc.literal:
                self._fill_in(self.text[start:end])

    def _line_end(self) -> int:
        end = self.text.find("\n", self.at)
        return len(self.text) if end < 0 else end

    def _word(self) -> str:
        """One word, unquoted, with what the shell fills in as written."""
        text = self.text
        parts: list[str] = []
        while self.at < len(text):
            char = text[self.at]
            if match := _PLAIN.match(text, self.at):
                self.at = match.end()
                parts.append(match[0])
            elif char == "\\":
                parts.append(text[self.at + 1 : self.at + 2].replace("\n", ""))
                self.at += 2
            elif char == "'":
                end = text.find("'", self.at + 1)
                if end < 0:
                    raise _Unfinished
                parts.append(text[self.at + 1 : end])
                self.at = end + 1
            elif char == '"':
                self.at += 1
                parts.append(self._quoted('"'))
            elif match := _ANSI_QUOTED.match(text, self.at):
                self.at = match.end()
                # With an escape in it, which is not decoded, it stays as written.
                parts.append(match[0] if "\\" in match[1] else match[1])
            elif char in "$`" or text.startswith(("<(", ">("), self.at):
                parts.append(self._filled_in())
            else:
                break
        return "".join(parts)

    def _quoted(self, closer: str) -> str:
        """Text up to ``closer``, where only ``$``, a backtick and ``\\`` are special."""
        text = self.text
        parts: list[str] = []
        while self.at < len(text):
            char = text[self.at]
            if char == closer:
                self.at += 1
                return "".join(parts)
            if char == "\\":
                following = text[self.at + 1 : self.at + 2]
                if following != "\n":
                    parts.append(
                        following if following in '$`"\\' else char + following
                    )
                self.at += 2
            elif char == "`" or text.startswith(("$(", "${"), self.at):
                parts.append(self._filled_in(in_quotes=closer == '"'))
            elif match := _PLAIN_IN_QUOTES.match(text, self.at):
                parts.append(match[0])
                self.at = match.end()
        if closer:
            raise _Unfinished
        return "".join(parts)

    def _filled_in(self, in_quotes: bool = False) -> str:
        """A ``$x``, ``${x}``, ``$((…))``, ``$(…)``, ``<(…)`` or backticks, as written,
        once the commands in it are read."""
        start = self.at
        if self.text[start] == "`":
            self._backticks(in_quotes)
        elif self.text.startswith("${", start):
            self._parameter()
        elif self.text.startswith(("$(", "<(", ">("), start):
            self.at += 1
            if not (self.text.startswith("$((", start) and self._arithmetic()):
                self.at += 1
                self._subshell()
        else:
            self.at += 1
        return self.text[start : self.at]

    def _fill_in(self, text: str) -> None:
        """The commands the shell runs to fill in ``text``."""
        inside = _Reader(text)
        inside._quoted("")
        self.steps += inside.steps

    def _backticks(self, in_quotes: bool) -> None:
        match = _BACKTICKS.match(self.text, self.at)
        if match is None:
            raise _Unfinished
        self.at = match.end()
        escaped = r'\\([$`\\"])' if in_quotes else r"\\([$`\\])"
        inside = _Reader(re.sub(escaped, r"\1", match[1]))
        inside.read()
        self._mark("subshell")
        self.steps += inside.steps
        self._mark("end")

    def _parameter(self) -> None:
        self.at += 2
        while self.at < len(self.text):
            char = self.text[self.at]
            if char == "}":
                self.at += 1
                return
            if char in "$`":
                self._filled_in()
            elif char == '"':
                self.at += 1
                self._quoted('"')
            else:
                self.at += 2 if char == "\\" else 1
        raise _Unfinished

    def _arithmetic(self) -> bool:
        """Past the ``((…))`` here, where ``<<`` and ``#`` are the sum's. False, still
        in place, when its brackets close apart, as two subshells' do."""
        depth = 0
        limit = self.at + _MAX_ARITHMETIC_CHARS
        for bracket in _BRACKET.finditer(self.text, self.at, limit):
            depth += 1 if bracket[0] == "(" else -1
            if depth == 1 and bracket[0] == ")":
                end = bracket.end()
                if not self.text.startswith(")", end):
                    return False
                self._fill_in(self.text[self.at : end])
                self.at = end + 1
                return True
        return False
