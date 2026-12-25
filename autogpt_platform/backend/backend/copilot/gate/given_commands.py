"""The commands a program is given to run in its place: what follows ``xargs``, and each
``-exec`` of ``find``."""

from .program_options import ITEM, ITEMS, XARGS, Option, Unclear, read_options
from .shell_syntax import SimpleCommand

# With these, an item stands wherever the mark is; without, the items come last. The
# last of these and the two kinds after them counts, but for a `-n 1`.
_REPLACES = frozenset({"-I", "-i", "--replace"})
_BY_LINES = frozenset({"-L", "-l", "--max-lines"})
_BY_COUNT = frozenset({"-n", "--max-args"})
_ARG_FILE = frozenset({"-a", "--arg-file"})
# Each of these of `find` runs the words after it for the files found, up to a `;`: the
# first two where `find` runs, the others from the folder of each file.
_EXEC = frozenset({"-exec", "-ok"})
_EXECDIR = frozenset({"-execdir", "-okdir"})


def after_xargs(command: SimpleCommand) -> SimpleCommand | None:
    """The command ``xargs`` is given, with what stands for the items it reads; None
    where it is given none, and prints them."""
    options, words = read_options(command.words[1:], XARGS)
    if not words or any(option.kind == "inline" for option in options):
        return None
    given, mark = command.part(-len(words)), _mark(options)
    if mark:
        # Read as what a shell fills in: a file or a program named with one is unclear.
        given.words = [word.replace(mark, ITEM) for word in given.words]
        given.as_code = [code and code.replace(mark, ITEM) for code in given.as_code]
    else:
        # The items come last: all that there is room for, or one at a time.
        items, code = (ITEM, ITEM) if _one_at_a_time(options) else (ITEMS, None)
        given.words.append(items)
        given.as_code.append(code)
    # It gives the command no stdin, unless it reads the items from a file.
    if not any(option.name in _ARG_FILE for option in options):
        given.stdin = []
    return given


def _mark(options: list[Option]) -> str | None:
    """What stands for an item in the command, if anything does."""
    mark = None
    for option in options:
        if option.name in _REPLACES:
            mark = option.value or ITEM
        elif option.name in _BY_LINES:
            mark = None
        elif option.name in _BY_COUNT and mark:
            if not (option.value or "").isdecimal():
                raise Unclear(option.name)
            mark = mark if _is_one(option) else None
    return mark


def _one_at_a_time(options: list[Option]) -> bool:
    """Whether each command is given one item: the last limit counts, and a line can have
    several."""
    limits = [o for o in options if o.name in _BY_LINES | _BY_COUNT]
    return bool(limits) and limits[-1].name in _BY_COUNT and _is_one(limits[-1])


def _is_one(count: Option) -> bool:
    return (count.value or "").lstrip("0") == "1"


def find_execs(
    command: SimpleCommand,
) -> tuple[list[SimpleCommand], list[SimpleCommand]]:
    """The commands ``find`` runs for the files it finds: those it runs in its own
    folder, and those it runs in the folder of each file."""
    words = command.words
    if ITEMS in words:
        raise Unclear(words[0])  # An item may be an `-exec` of its own.
    in_its_folder: list[SimpleCommand] = []
    elsewhere: list[SimpleCommand] = []
    at = 1
    while at < len(words):
        runs, at = words[at], at + 1
        if runs not in _EXEC | _EXECDIR:
            continue
        end = _end_of_exec(words, at, plus=runs.startswith("-exec"))
        given = command.part(at, end)
        if words[end : end + 1] == ["+"]:
            given.words[-1] = ITEMS  # As many files at once as there is room for.
        (elsewhere if runs in _EXECDIR else in_its_folder).append(given)
        at = end + 1
    return in_its_folder, elsewhere


def _end_of_exec(words: list[str], start: int, plus: bool) -> int:
    """Where the command that starts there ends: at a `;`, or for an `-exec` at a `+`
    that follows a `{}`."""
    for at in range(start, len(words)):
        ends = plus and words[at] == "+" and at > start and ITEM in words[at - 1]
        if words[at] == ";" or ends:
            return at
    return len(words)
