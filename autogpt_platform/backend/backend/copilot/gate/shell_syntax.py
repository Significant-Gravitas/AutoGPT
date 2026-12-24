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
    # What runs no command but can fail as one can: a test, a sum, a redirect.
    "check",
    # What opens a block of commands, up to its "end". A subshell is a shell of its own,
    # as is a substitution, which comes before the command it is in. The others run in
    # the shell they are in: a group once, a loop any number of times, one of the
    # branches or none, a function when called.
    "subshell",
    "substitution",
    "group",
    "loop",
    "branches",
    "function",
    "end",
    # Among branches: an `if`'s, whose condition ends at "then", and a `case`'s, where
    # ";&" goes on into the next one. They stand for `elif` and `;;&` too.
    "then",
    "else",
    ";;",
    ";&",
    # What comes next counts as failing when it works, and the other way round.
    "!",
    # How one command follows another; ";" stands for a newline too.
    ";",
    "&",
    "&&",
    "||",
    "|",
]

# After the file descriptor it names, and with the blanks before its target. `<(` and
# `>(` are substitutions.
_REDIRECT = re.compile(
    r"(\d*)(<<<|<<-?|<>|<&|<(?!\()|>>|>&|>\||>(?!\()|&>>?)(?:[ \t]|\\\n)*"
)
_OPERATOR = re.compile(r";;&|;;|;&|;|&&|&(?!>)|\|\||\|&|\||\n")
_JOINS: dict[str, Mark] = {"&&": "&&", "||": "||", "|": "|", "|&": "|"}
_BRANCH_ENDS: dict[str, Mark] = {";;": ";;", ";&": ";&", ";;&": ";&"}
# `name() {` or `function name {`, up to the bracket its body opens with.
_FUNCTION = re.compile(
    r"(?:function[ \t]+([\w.:-]++)[ \t]*(?:\([ \t]*\))?|([\w.:-]++)[ \t]*\([ \t]*\))"
    r"\s*([({])"
)
_PLAIN = re.compile(r"[^ \t\n;&|()<>'\"\\$`]+")
_PLAIN_IN_QUOTES = re.compile(r"[^\"\\$`]+|.", re.DOTALL)
_ANSI_QUOTED = re.compile(r"\$'((?:[^'\\]++|\\.)*+)'", re.DOTALL)
_SINGLE_QUOTED = re.compile(r"\$'(?:[^'\\]++|\\.)*+'|'[^']*'", re.DOTALL)
_BACKTICKS = re.compile(r"`((?:[^`\\]++|\\.)*+)`", re.DOTALL)
# A line, with the ones that a `\` at its end joins to it.
_JOINED_LINES = re.compile(r"(?:\\.|[^\\\n])*+\n", re.DOTALL)
# What opens, closes or quotes in a sum, and what each opens up to.
_NESTING = re.compile(r"\\.|\$?\(|\$\{|\$?'|[)}\"`]", re.DOTALL)
_CLOSERS = {"(": ")", "$(": ")", "${": "}", '"': '"'}
# Not read here: the old arithmetic, and `${ …; }`, whose commands bash 5.3 runs.
_NOT_READ = re.compile(r"\$\[|\$\{(?:\\\n)*[\s|]")
# In a body's `${…}` the quotes go first, and leave a `$(`.
_QUOTED_APART = re.compile(r'\$(?:"|\\\n)++\(')
# How far past a `((` its end is looked for, as a run of them looks at each one.
_MAX_ARITHMETIC_CHARS = 2_000
# What a `\` can split over two lines: the `))` of a sum, and any other operator or its
# like (`&&`, `2>`, `$(`), which is not read then.
_LAST_BRACKET = re.compile(r"(?:\\\n)*\)")
_SPLIT_TOKEN = re.compile(
    r"&(?:\\\n)+[&>]|\|(?:\\\n)+[|&]|;(?:\\\n)+[;&]|<(?:\\\n)+-|[<>(](?:\\\n)+\("
    r"|\$(?:\\\n)+[({\['\"]|\d(?:\\\n)+[<>]"
)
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
# The closer of the block each of these belongs in. The rest close one that is not open,
# or begin what is not read here: a coprocess, a function named in another way.
_ONLY_IN: dict[str, str | None] = {
    **{"then": "fi", "elif": "fi", "else": "fi", "do": "done"},
    **dict.fromkeys(("}", "fi", "esac", "done", "function", "coproc")),
}
# What ends a word, unquoted.
_ENDS_WORD = " \t\n()|&;<>"
# `time` and its options. It times a whole block as well as a command.
_TIME = frozenset({"time", "-p", "--"})
# What a shell takes for the home folder, unquoted, and how that is written.
HOME_FOLDER = re.compile(r"(~|\$HOME|\$\{HOME\})(?=/|$)")
_WRITTEN_HOME = re.compile(r'~(/|$)|"*(\$HOME|\$\{HOME\})')


class SimpleCommand(BaseModel):
    # As written, to name a run that cannot be followed.
    text: str
    # Unquoted; what the shell fills in stays as written (``$DIR/x.sh``). A ``~`` whose
    # quotes make it the name of a folder is ``./~``, and ``$HOME`` likewise.
    words: list[str]
    # Each as the code of a shell that is given it. None for one that is all printed, by a
    # ``$(…)`` or backticks, so it is not here to read.
    as_code: list[str | None]
    # Each as it is written, quotes and all.
    written: list[str]
    # The files that feed its stdin, None for text in the command itself. Another
    # descriptor stays as written (``<&3``).
    stdin: list[str | None]

    def part(self, start: int, end: int | None = None) -> "SimpleCommand":
        """Its words from ``start`` up to ``end``, as a command of their own."""
        lists = {"words": self.words, "as_code": self.as_code, "written": self.written}
        cut = {name: words[start:end] for name, words in lists.items()}
        return self.model_copy(update=cut)


class Step(BaseModel):
    mark: Mark
    command: SimpleCommand | None = None
    # The function whose body a "function" opens, or the variable a "loop" sets.
    name: str = ""
    # The sum that a "check" works out, if it does.
    total: str = ""


class Syntax(BaseModel):
    steps: list[Step]
    # The rest could not be read: something was left open, or stands where bash does not
    # allow it, or is bash that is not read here.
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
    # The steps before the command it feeds, which its body is filled in for.
    steps_before: int


class _Level(BaseModel):
    """The commands up to ``closer``, and the one being read."""

    closer: str
    # Up to this, no word is a command's: the `)` of a `case`'s subject and pattern or
    # of an array, the `]]` of a test.
    skip_to: Literal["", ")", "]]"]
    # Next come a `for`'s own words, not a command.
    header: bool
    # What opened it.
    opener: Step | None
    # A `&&`, `||` or `|` came last, so a newline does not end the list.
    joined: bool = False
    words: list[str] = []
    as_code: list[str | None] = []
    written: list[str] = []
    stdin: list[str | None] = []
    start: int | None = None
    end: int = 0

    @property
    def at_command(self) -> bool:
        """A command, or a block of them, can begin here."""
        return not self.words or (
            self.words[0] == "time" and _TIME.issuperset(self.words)
        )


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0
        self.steps: list[Step] = []
        # Opened on the line being read; their bodies start on the next one.
        self.heredocs: list[_Heredoc] = []
        # How many `((` that are two subshells it is in.
        self.doubled = 0
        # The last `$(…)` or backticks read, as written.
        self.substitution: str | None = None

    def read(self, opener: str = "", closer: str = "") -> None:
        """Every command up to ``closer``, or to the end of the text."""
        if not closer and _SPLIT_TOKEN.search(self.text):
            raise _Unfinished
        level = _Level(
            closer=closer,
            skip_to=")" if opener == "case" else "",
            header=opener in ("for", "select"),
            opener=self.steps[-1] if self.steps else None,
        )
        closed = False
        while not closed and self.at < len(self.text):
            closed = self._skip(level) if level.skip_to else self._step(level)
        if not closed and (closer or level.skip_to):
            raise _Unfinished
        rest = self.text[self.at : self._line_end()] if closer and self.heredocs else ""
        if rest.endswith("\\"):
            raise _Unfinished  # Bash takes the next line for the body, and not to go on.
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
            self.steps.append(Step(mark="function", name=match[1] or match[2]))
            if match[3] == "(":
                self._subshell()
            else:
                self.read(closer="}")
            self._mark("end")
        elif text[at] == "(" and level.words and text[at - 1] == "=":
            level.skip_to = ")"  # `x=(…)`
        elif text[at] == "(":
            if not level.at_command:
                raise _Unfinished  # Also a pattern's group, any part of a name: `x@(1|2)`.
            level.words, level.start = [], None
            double = text.startswith("((", at)
            if double and self._arithmetic():
                level.header = False  # A `for`'s ends here; its `do` may come next.
            else:
                self.at += 1
                self.doubled += double
                self._subshell()
                self.doubled -= double
            after = text[self.at : self.at + 1]
            if text[at - 1 : at] == "!" and after not in _ENDS_WORD:
                raise _Unfinished  # `!(a)/b` is a pattern too.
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
        if self.text.startswith(("<(", ">("), self.at):
            self._filled_in()
        elif char == "#":
            self.at = self._line_end()
        elif char in _ENDS_WORD:
            self.at += 1
            if char == level.skip_to:
                level.skip_to = ""
                if level.words:
                    self._word()  # What is stuck to an array's end is part of it.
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
        written = self._written_since(start)
        # A keyword is one only unquoted.
        if word == written and level.at_command:
            if word == level.closer:
                return True
            if _ONLY_IN.get(word, level.closer) != level.closer:
                raise _Unfinished
            if word in _KEYWORDS and not level.header:
                level.words, level.start = [], None
                self._keyword(level, word)
                return False
        if level.header and word == "do" and len(level.words) == 1:
            self._end_command(level)  # `for x do`, which goes over the arguments.
            return False
        level.start = start if level.start is None else level.start
        is_printed = written.strip('"') == self.substitution
        level.as_code.append(None if is_printed else word)
        level.written.append(written)
        level.words.append(_as_path(word, written))
        level.end = self.at
        return False

    def _keyword(self, level: _Level, word: str) -> None:
        if word == "[[":
            level.skip_to = "]]"
            self._mark("check")
        elif word in _BLOCKS:
            mark, closer = _BLOCKS[word]
            self._mark(mark)
            self.read(word, closer)
            self._mark("end")
        elif word in ("elif", "else"):
            self._mark("else")
        elif word == "then" or word == "!":
            self._mark(word)

    def _operator(self, level: _Level, operator: str) -> None:
        if operator == "\n":
            self._skip_heredocs()
            if level.joined:
                return
        self._end_command(level)
        level.joined = operator in _JOINS
        if level.closer == "esac" and operator in _BRANCH_ENDS:
            level.skip_to = ")"
            self._mark(_BRANCH_ENDS[operator])
        else:
            self._mark(_JOINS.get(operator, "&" if operator == "&" else ";"))

    def _end_command(self, level: _Level) -> None:
        if level.words and not level.header:
            command = SimpleCommand(
                text=self.text[level.start : level.end],
                words=level.words,
                as_code=level.as_code,
                written=level.written,
                stdin=level.stdin,
            )
            self.steps.append(Step(mark="command", command=command))
        elif level.start is not None and not level.header:
            self._mark("check")
        elif level.words and level.opener is not None:
            level.opener.name = level.words[0]
        level.words, level.as_code, level.written, level.stdin = [], [], [], []
        level.start, level.header = None, False

    def _mark(self, mark: Mark) -> None:
        self.steps.append(Step(mark=mark))

    def _subshell(self, mark: Mark = "subshell") -> None:
        """Commands in a shell of their own, up to its ``)``."""
        pending = len(self.heredocs)
        self._mark(mark)
        self.read(closer=")")
        self._mark("end")
        if mark == "substitution" and len(self.heredocs) > pending:
            raise _Unfinished  # Bash 5.1 runs the next lines, and 5.2 has them in it.

    def _redirect(self, level: _Level, match: re.Match[str]) -> None:
        descriptor, operator = match.groups()
        level.start = self.at if level.start is None else level.start
        self.at = start = match.end()
        target = self._word()
        written = self._written_since(start)
        level.end = self.at
        if self.at == start or self.text.startswith("(", self.at):
            raise _Unfinished
        if operator in ("<<", "<<-"):
            if self.doubled:
                raise _Unfinished  # Bash loses the body, and runs its lines.
            self.heredocs.append(
                _Heredoc(
                    tag=target,
                    strip_tabs=operator == "<<-",
                    literal=target != written,
                    steps_before=len(self.steps),
                )
            )
        # `0>&3` does what `0<&3` does.
        feeds = operator.startswith("<") or operator == ">&" and descriptor
        if feeds and not descriptor.strip("0"):
            path, other = _as_path(target, written), f"<&{target}"
            fed_by = {"<": path, "<>": path, "<&": other, ">&": other}
            level.stdin.append(fed_by.get(operator))

    def _skip_heredocs(self) -> None:
        """Past the bodies of the heredocs opened on the line before."""
        heredocs, self.heredocs = self.heredocs, []
        added = 0
        for heredoc in heredocs:
            start = end = self.at
            while self.at < len(self.text):
                stop = self._line_end(joined=not heredoc.literal)
                line = self.text[self.at : stop].replace("\\\n", "")
                self.at = min(stop + 1, len(self.text))
                if (line.lstrip("\t") if heredoc.strip_tabs else line) == heredoc.tag:
                    break
                end = self.at
            if not heredoc.literal:
                steps = _filling_in(self.text[start:end])
                before = heredoc.steps_before + added
                self.steps[before:before] = steps
                added += len(steps)

    def _line_end(self, joined: bool = False) -> int:
        if joined:
            lines = _JOINED_LINES.match(self.text, self.at)
            return lines.end() - 1 if lines else len(self.text)
        end = self.text.find("\n", self.at)
        return len(self.text) if end < 0 else end

    def _written_since(self, start: int) -> str:
        """The text from there on, with the lines joined that end in a ``\\``."""
        return self.text[start : self.at].replace("\\\n", "")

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
                parts.append(self._filled_in(closer))
            elif match := _PLAIN_IN_QUOTES.match(text, self.at):
                parts.append(match[0])
                self.at = match.end()
        if closer:
            raise _Unfinished
        return "".join(parts)

    def _filled_in(self, closer: str | None = None) -> str:
        """A ``$x``, ``${x}``, ``$((…))``, ``$(…)``, ``<(…)`` or backticks, as written,
        once the commands in it are read. ``closer`` is that of the quotes it is in, and
        empty in a body, which has none."""
        start = self.at
        if self.text[start] == "`":
            self._backticks(in_quotes=closer == '"')
        elif _NOT_READ.match(self.text, start):
            raise _Unfinished
        elif self.text.startswith("${", start):
            self._parameter(closer)
        elif self.text.startswith(("$(", "<(", ">("), start):
            self.at += 1
            if not (self.text.startswith("$((", start) and self._arithmetic()):
                self.at += 1
                self._subshell("substitution")
        else:
            self.at += 1
        if self.text.startswith(("$(", "`"), start):
            self.substitution = self._written_since(start)
        return self.text[start : self.at]

    def _backticks(self, in_quotes: bool) -> None:
        match = _BACKTICKS.match(self.text, self.at)
        if match is None:
            raise _Unfinished
        self.at = match.end()
        escaped = r'\\([$`\\"])' if in_quotes else r"\\([$`\\])"
        inside = _Reader(re.sub(escaped, r"\1", match[1]))
        inside.read()
        self._mark("substitution")
        self.steps += inside.steps
        self._mark("end")

    def _parameter(self, closer: str | None) -> None:
        self.at += 2
        while self.at < len(self.text):
            char = self.text[self.at]
            if char == "}":
                self.at += 1
                return
            # A `'` is a quote between double quotes too, but not in a body.
            if closer != "" and (quoted := _SINGLE_QUOTED.match(self.text, self.at)):
                self.at = quoted.end()
                if closer:  # Some of these are filled in all the same.
                    self.steps += _filling_in(quoted[0])
            elif closer != "" and char == "'":
                raise _Unfinished
            elif char in "$`" or (
                closer is None and self.text.startswith(("<(", ">("), self.at)
            ):
                self._filled_in(closer)
            elif char == '"':
                self.at += 1
                self._quoted('"')
            else:
                self.at += 2 if char == "\\" else 1
        raise _Unfinished

    def _arithmetic(self) -> bool:
        """Past the ``((…))`` here, where ``<<`` and ``#`` are the sum's. False, still
        in place, when its brackets close apart, as two subshells' do."""
        end = self._end_of_bracket(self.at + 2)
        last = _LAST_BRACKET.match(self.text, end)
        if last is None:
            return False
        total = self.text[self.at : end].replace("\\\n", "")
        self.steps += [*_filling_in(total), Step(mark="check", total=total)]
        self.at = last.end()
        return True

    def _end_of_bracket(self, at: int) -> int:
        """Past the ``)`` that closes the bracket opened just before ``at``."""
        open_up_to = [")"]
        limit = at + _MAX_ARITHMETIC_CHARS
        while open_up_to and (match := _NESTING.search(self.text, at, limit)):
            mark, at = match[0], match.end()
            in_quotes = open_up_to[-1] == '"'
            if mark == open_up_to[-1]:
                open_up_to.pop()
            elif mark == "$'" and not in_quotes:
                quoted = _ANSI_QUOTED.match(self.text, match.start())
                at = quoted.end() if quoted else limit
            elif mark == "`" or mark == "'" and not in_quotes:
                at = self.text.find(mark, at) + 1 or limit
            elif mark in _CLOSERS and not (in_quotes and mark == "("):
                open_up_to.append(_CLOSERS[mark])
        if open_up_to:
            raise _Unfinished
        return at


def _as_path(word: str, written: str) -> str:
    """``word``, with a ``./`` if its quotes make it only look like the home folder."""
    if HOME_FOLDER.match(word) and not _WRITTEN_HOME.match(written):
        return f"./{word}"
    return word


def _filling_in(body: str) -> list[Step]:
    """The commands the shell runs to fill in a heredoc's body, or the like of it."""
    if "${" in body and _QUOTED_APART.search(body):
        raise _Unfinished
    reader = _Reader(body)
    reader._quoted("")  # Nothing closes it but its end.
    return reader.steps
