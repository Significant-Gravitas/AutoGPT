"""What one command runs, by its program and that program's options: the file named in
``bash -e x.sh`` or ``node -r ./y.js x.js``, or the shell code in ``bash -c '…'``."""

import posixpath
import re
from itertools import dropwhile
from typing import Literal

from pydantic import BaseModel, Field

from .changed import Changed
from .given_commands import after_xargs, find_execs
from .package_scripts import Package, npm_package
from .program_options import (
    INTERPRETERS,
    ITEM,
    PREFIXES,
    Option,
    ProgramOptions,
    Unclear,
    known_as,
    read_options,
)
from .shell_syntax import SimpleCommand

ASSIGNMENT = re.compile(r"[A-Za-z_]\w*(\[[^\]]*\])?\+?=")
_DECLARES = frozenset({"export", "declare", "typeset", "readonly", "local"})
# A name to declare that may be any of these: `export {HOME,X}=1`.
_IN_BRACES = re.compile(r"[^=$]*\{")
_ANY_NAME = ["HOME=$", "CDPATH=$", "PATH=$"]
# These set the variables they are given by name, or unset them.
_SET_BY_NAME = frozenset({"read", "mapfile", "readarray", "getopts", "unset", "wait"})
# What is set before a `cd` is set for it, and before the others `sh` keeps it.
_KEEP_IT = frozenset(
    "cd : break continue eval return set shift times trap unset".split()
)
# A name in a sum, but for one it has filled in, as `${#X}` and `${!X}` are.
_IN_SUM = re.compile(r"(?<![\w$#{])(?<!\{!)[A-Za-z_]\w*")
# Options with which a shell reads its code in another way.
_READ_OTHERWISE = frozenset("-k -P -O +O --posix keyword physical posix".split())
# Where `env` and its like live, so `/usr/bin/env` is `env`.
_BIN = re.compile(r"^/(usr/)?bin/")
# These set a variable of any name for what they run; sudo runs one that is a path.
_SET_ANY_NAME = {
    "env": re.compile(r"[^=$`{]*="),
    "sudo": re.compile(r"(?![/~])[^=$`{]*="),
}
# A value of a prefix, never the name of a program.
_NUMBER = re.compile(r"\d[\d.]*[smhd]?")
# What the shell fills in or makes other words of, so the word is not the name that
# runs. A `[` alone is a test.
FILLED_IN = re.compile(r"[$`{*?]|\[.")
# A module by its path; any other name is a package's, or built in.
_MODULE_PATH = re.compile(r"[./~$`{]|file:")
# Settings of PHP, each a file to run with the one it is given.
_PHP_FILES = re.compile(r"\s*auto_(ap|pre)pend_file\s*=")
# The shells whose scripts are read here as they read them.
_READ_AS_HERE = frozenset({"bash", "sh", "dash", "source", "."})
# A folder, by its slash: the runner looks for the tests in it, as it does when nothing
# is named.
_TEST_FOLDER = re.compile(r"[^$`*?\[{]*/|\.{1,2}", re.DOTALL)


class RunFiles(BaseModel):
    """What the supervisor is given of the files a call runs, read before it does."""

    # Each file's text by path. None for one that could not be read, which for a script
    # is by its name: it may be in any of the places it is looked for in.
    texts: dict[str, str | None] = {}
    # The files that those run in turn, and npm's packages. They cost no one's answer, so
    # there are none where all of the files would be too much to judge.
    further: dict[str, str] = {}
    # Runs whose file could not be told, as written.
    unclear: list[str] = []
    # Scripts that a command names and that were not found where they were looked for, on
    # a computer where the command cannot be followed (``local_pc_scripts``). They cost
    # no one's answer: the command may be what makes them.
    absent: list[str] = []
    # It runs more scripts than are read, so ``texts`` does not have them all.
    too_many: bool = False
    # One of them is longer than is read, so ``texts`` has only the start of it.
    cut: bool = False
    # The whole text of each, on a computer where a model is shown less of it. For what goes
    # by its words, and never to be written out.
    whole: dict[str, str] = Field(default={}, exclude=True, repr=False)
    # Those that it may load without naming them, for who is shown them.
    changed: Changed | None = None

    @property
    def shown(self) -> dict[str, str | None]:
        return self.texts | self.further

    @property
    def unreadable(self) -> list[str]:
        return [path for path, text in self.texts.items() if text is None]


class Run(BaseModel):
    files: list[str] = []
    # One of them given by its name alone, to a shell, which looks on PATH for it too:
    # `bash` when it is not in its folder, `source` before it looks there.
    on_path: str = ""
    path_first: bool = False
    # What their text is, for the files it runs in turn: code for a shell, or a program
    # that is such code if its first line says so.
    reads: Literal["", "shell", "program"] = ""
    # The package whose scripts it runs, as `npm` does.
    package: Package | None = None
    # Shell code given in the command, read for the files it runs in turn. `eval` runs it
    # in the shell it is in, which a `cd` in it then moves.
    code: str | None = None
    in_this_shell: bool = False
    # The commands it is given to run in its place: what follows `xargs`, and each
    # `-exec` of `find`. Then each `-execdir`, which runs in a folder that cannot be told.
    commands: list[SimpleCommand] = []
    elsewhere: list[SimpleCommand] = []


def run_of(command: SimpleCommand) -> Run:
    """What a simple command runs; raises ``Unclear`` when its options leave that
    uncertain."""
    words = _strip_prefixes(command.words)
    if not words:
        return Run()
    name = known_as(posixpath.basename(words[0]))
    program = INTERPRETERS.get(name)
    if program is not None:
        options, given = read_options(words[1:], program)
        run = _interpreted(words[0], options, given, program, command)
        if name in _READ_AS_HERE and not _reads_otherwise(options):
            run.reads = "shell"
        return run
    if name in _GIVEN:
        given = command.part(-len(words))
        given.words[0] = name
        if _BIN.sub("", words[0]) == name:
            return _GIVEN[name](given)
        # From any other folder, it is a file that runs as well as that program.
        return Run(files=words[:1], reads="program", commands=[given])
    # Sudo takes more options after a variable it sets, and in `timeout $OPTIONS 5 x`
    # a variable stands where the number should.
    if words[0].startswith("-") or _NUMBER.fullmatch(words[0]):
        raise Unclear(words[0])
    # A program named by path is itself the file that runs. One the shell works out
    # (``$PY x.py``) could be anything.
    by_path = "/" in words[0] or FILLED_IN.search(words[0])
    return Run(files=words[:1], reads="program") if by_path else Run()


def _after_xargs(command: SimpleCommand) -> Run:
    given = after_xargs(command)
    return Run(commands=[given] if given else [])


def _find_execs(command: SimpleCommand) -> Run:
    in_its_folder, elsewhere = find_execs(command)
    return Run(commands=in_its_folder, elsewhere=elsewhere)


def _evaled(command: SimpleCommand) -> Run:
    """The code ``eval`` is given, which the shell runs itself. Where a substitution
    prints it, it is not here to read, like code from a pipe."""
    given = command.as_code[2:] if command.words[1:2] == ["--"] else command.as_code[1:]
    code = [word for word in given if word is not None]
    if not code or len(code) < len(given):
        return Run()
    return Run(code=" ".join(code), in_this_shell=True)


def _of_package(command: SimpleCommand) -> Run:
    return Run(package=npm_package(command.words[1:]))


# What each of these runs is in the words it is given, or in a file they stand for.
_GIVEN = {
    "xargs": _after_xargs,
    "find": _find_execs,
    "eval": _evaled,
    "npm": _of_package,
}


def assignments(words: list[str], functions: set[str]) -> list[str]:
    """Where in a command ``X=1`` sets a variable for the shell, or for one it starts:
    anywhere in an ``export``, or before that shell, a ``cd`` or one of ``functions``.
    Before another program it is that program's alone, and elsewhere an argument.
    ``read X`` counts as ``X=$``, which cannot be told."""
    try:
        program = _strip_prefixes(words)
    except Unclear:  # And so is the run it would be set for.
        return []
    name = posixpath.basename(program[0]) if program else "cd"
    if name in _DECLARES:
        return words + _ANY_NAME * any(map(_IN_BRACES.match, words))
    shell = name in INTERPRETERS and INTERPRETERS[name].shell
    kept = shell or name in _KEEP_IT or name in functions
    before = words[: len(words) - len(program)] if kept else []
    return before + [f"{variable}=$" for variable in _named_to(name, program[1:])]


def set_in_sum(text: str) -> list[str]:
    """The variables a sum may set, as ``x = 1`` and ``x++`` do: all that it names."""
    return _IN_SUM.findall(text)


def _named_to(builtin: str, words: list[str]) -> list[str]:
    """The variables among ``words`` that a builtin given them sets, or may."""
    if builtin == "let":
        return set_in_sum(" ".join(words))
    if builtin == "printf":  # Only what its options, `-v X`, name: it prints the rest.
        end = 0
        while end < len(words) and words[end].startswith("-v"):
            end += 2 if words[end] == "-v" else 1
        return [word.removeprefix("-v") for word in words[:end]]
    return words if builtin in _SET_BY_NAME else []


def _strip_prefixes(words: list[str]) -> list[str]:
    while words:
        if ASSIGNMENT.match(words[0]):
            words = words[1:]
            continue
        prefix = _BIN.sub("", words[0])
        if prefix not in PREFIXES:
            return words
        options, words = read_options(words[1:], PREFIXES[prefix])
        if any(option.kind == "inline" for option in options):
            return []
        if prefix == "timeout":
            words = words[1:]  # the duration
        if prefix in _SET_ANY_NAME:
            words = [*dropwhile(_SET_ANY_NAME[prefix].match, words)]
    return words


def _interpreted(
    name: str,
    options: list[Option],
    given: list[str],
    program: ProgramOptions,
    command: SimpleCommand,
) -> Run:
    """What an interpreter runs: what its options load, then what it is given, else
    what feeds its stdin."""
    kinds = {option.kind for option in options}
    if "subcommand" in kinds:
        # That runs its file whatever comes before it: `node -e 1 inspect x.js`.
        kinds -= {"check", "eval"}
    files = [file for option in options for file in _loaded(option, program)]
    script = _spelled_out(given[0], program) if given and "inline" not in kinds else []
    if "check" in kinds and _checks_only(name, given, kinds, program, command):
        return Run(files=files)
    if "interactive" in kinds:
        return Run(files=files + script + _feeding(command.stdin))
    if {"code", "stdin"} <= kinds:
        # Some shells then run what feeds stdin as well.
        raise Unclear("-s")
    if "code" in kinds:
        if _reads_otherwise(options):
            raise Unclear("-c")
        return Run(files=files, code=command.as_code[-len(given)] if given else None)
    if not kinds.isdisjoint(("inline", "eval", "script")):
        return Run(files=files)
    if "tests" in kinds:
        # After a `--`, a word that looks like an option names a file.
        if given and given[0].startswith("-"):
            raise Unclear(given[0])
        named = [word for word in given if not word.startswith("-")]
        files += [word for word in named if not _TEST_FOLDER.fullmatch(word)]
        return Run(files=files)
    if "stdin" in kinds or not given:
        return Run(files=files + _feeding(command.stdin))
    if not program.shell or "/" in given[0]:
        return Run(files=files + script)
    return Run(files=files + script, on_path=given[0], path_first=program.path_first)


def _reads_otherwise(options: list[Option]) -> bool:
    """Whether a shell given these does not read its code as it is read here."""
    return any({option.name, option.value} & _READ_OTHERWISE for option in options)


def _checks_only(
    name: str,
    given: list[str],
    kinds: set[str],
    program: ProgramOptions,
    command: SimpleCommand,
) -> bool:
    """Whether a program told to check a file's syntax runs none of it. An option can have
    something run after all: ``bash -n +o noexec x.sh``, or in the place of the file, ``+n``
    or ``--require=./y.js``, which a word that the shell fills in may be. One item of
    ``xargs`` or ``find`` counts as a file, unless there is code on stdin that would run.
    A ``./bash`` may do more than check."""
    is_item = given[:1] == [ITEM] and not command.stdin
    is_file = not given or is_item or not FILLED_IN.match(given[0])
    is_known = "/" not in _BIN.sub("", name)
    return is_file and is_known and (not program.shell or kinds == {"check"})


def _loaded(option: Option, program: ProgramOptions) -> list[str]:
    """The file an option names, if any, which runs before the rest."""
    name = option.value or ""
    if option.kind in ("file", "script"):
        return [name] if name else []
    if _PHP_FILES.match(name):
        raise Unclear(name)
    if option.kind != "module" or not _MODULE_PATH.match(name):
        return []
    if name.startswith("file:"):
        raise Unclear(name)
    return _spelled_out(name, program)


def _spelled_out(file: str, program: ProgramOptions) -> list[str]:
    """``file``, and what it can stand for: one that is not there is dropped."""
    if posixpath.splitext(file)[1]:
        return [file]
    return [file, *(file + ending for ending in program.endings)]


def _feeding(stdin: list[str | None]) -> list[str]:
    # Redirections apply left to right, so two feeding stdin leave it unclear.
    if len(stdin) > 1:
        raise Unclear("<")
    return [file for file in stdin if file is not None]
