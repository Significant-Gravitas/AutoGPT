"""What makes a command run something other than what was read of it, or run it somewhere
else: a function that takes a name known here, an alias, an option of the shell, and
code that moves the shell it runs in."""

import re

from .executed_files import FILLED_IN
from .program_options import BY_NAME, known_as
from .shell_commands import CDS, ShellCommands, own

# What is known by its name, unless the command makes a function of it.
_BY_NAME = BY_NAME | CDS | {"exit"}
# Options of the shell that change where commands run, or which: these of ``shopt`` and
# of ``set``, and the variables a shell takes them from, or the file a name runs.
_SHOPTS = frozenset({"lastpipe", "expand_aliases", "cdable_vars", "extglob"})
_SET_OPTIONS = re.compile(r"physical|posix|keyword|history|-[A-Za-z]*[Pk][A-Za-z]*")
# The option with which a builtin runs a command it is given, or has a name run one.
_RUN_WITH = {"compgen": "C", "mapfile": "C", "readarray": "C", "hash": "p", "jobs": "x"}
_SWITCHES = frozenset({"alias", "fc", "set", "shopt", *_RUN_WITH})
# The next word is an option that `set` turns off.
_OFF = re.compile(r"\+[A-Za-z]*o[A-Za-z]*")
_OPTION_VARIABLES = re.compile(
    r"(BASHOPTS|SHELLOPTS|POSIXLY_CORRECT)=|BASH_CMDS(\[|\+?=)"
)
# A variable that says where a path, a `cd` or a name leads.
_SETS_WHERE = re.compile(r"(HOME|CDPATH|PATH)\b")


def is_misread(found: ShellCommands) -> bool:
    """Whether what it runs may not be what was read: a function takes a name known here,
    any word may be an alias or run another file, or an option of the shell changes where
    commands run."""
    return (
        not _BY_NAME.isdisjoint(map(known_as, found.functions))
        or any(map(_OPTION_VARIABLES.match, found.assigned))
        or any(_switches(placed.command.words) for placed in found.commands)
    )


def _switches(words: list[str]) -> bool:
    """Whether it says what a name runs, or turns on such an option, or may."""
    name, *args = own(words)
    if name not in _SWITCHES:
        return False
    if name == "set" and "--" in args:
        args = args[: args.index("--")]
    # `fc` runs an earlier command again, whatever it is given.
    if name == "fc" or any(map(FILLED_IN.search, args)):
        return True
    if name == "alias":  # `sh` takes it for what it stands for, as bash can.
        return any("=" in word for word in args)
    if letter := _RUN_WITH.get(name):
        return any(word.startswith("-") and letter in word for word in args)
    if name == "shopt":  # With `-o`, it takes the options of `set`.
        return any(w in _SHOPTS or _SET_OPTIONS.fullmatch(w) for w in args)
    options = zip(["", *args], args)
    return any(
        _SET_OPTIONS.fullmatch(w) and not _OFF.match(last) for last, w in options
    )


def moves_its_shell(found: ShellCommands) -> bool:
    """Whether it may leave the shell that runs it in another folder, or looking for a
    script elsewhere."""
    commands = [own(placed.command.words)[0] for placed in found.commands]
    return not found.shell.movers.isdisjoint(commands) or any(
        map(_SETS_WHERE.match, found.assigned)
    )
