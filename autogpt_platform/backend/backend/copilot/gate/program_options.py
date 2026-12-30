"""The options of the programs that run a file (``bash``, ``node``) or another program
(``sudo``, ``env``), and what each does with the words after it."""

import re
from typing import Literal

from pydantic import BaseModel

OptionKind = Literal[
    "flag",
    # Take a value: the rest of their word, or else the next one.
    "valued",
    # Take the rest of their word, but never the next one (``perl -i.bak``).
    "attached",
    # Take the number that comes next in their word, if any (``perl -0777ne 1``).
    "number",
    # So do these, and run it first where it is a file (``node -r ./x.js``).
    "module",
    # So do these, whatever it looks like (``bash --rcfile x -i``).
    "file",
    # The value is the code to run; more options may come after it.
    "eval",
    # So it is for these, but only in a next word that is no option (``node -p 1``).
    "print",
    # The value is the file to run (``php -f x.php``).
    "script",
    # No file on disk runs: the code is in the command itself, or the option
    # prints a version or help and exits.
    "inline",
    # The first word after the options is shell code, which may run files.
    "code",
    # Read the code from stdin, so the words after the options are its arguments.
    "stdin",
    # Goes on to read more code from stdin (``python3 -i x.py``), and runs a file it is
    # given even when it has code (``node -i -e 1 x.js``).
    "interactive",
    # Every file named after the options runs, as a test.
    "tests",
    # The file is read for its syntax, and none of it runs (``node --check x.js``).
    "check",
    # No option, but a word before the file that is not it (``node inspect x.js``).
    "subcommand",
]
_TAKE_A_VALUE = frozenset({"valued", "module", "file", "eval", "script"})
_TAKE_THE_REST = _TAKE_A_VALUE | {"attached", "inline"}
_LOADS = frozenset({"module", "file", "script"})
# Stands after a command for the words it is given that are not in it: the items that
# `xargs` reads, or files that `find` found. No word a shell reads is this one.
ITEMS = "$\0"
# Stands in a command for one of those.
ITEM = "{}"


class Unclear(Exception):
    """Which file runs cannot be told."""


class Option(BaseModel):
    name: str
    kind: OptionKind
    # None where it takes none.
    value: str | None = None


class ProgramOptions(BaseModel):
    kinds: dict[str, OptionKind] = {}
    # Words before the file that are not it (``tsx watch x.ts``).
    subcommands: frozenset[str] = frozenset()
    # What the file's name may be given without (``node app`` runs app.js).
    endings: tuple[str, ...] = ()
    # A lone ``-`` ends its options too, one of them takes its value from the next word
    # whatever comes with it (``-oe pipefail``), and a file given by its name alone may
    # be one on PATH.
    shell: bool = False
    # It looks there before it looks in its own folder.
    path_first: bool = False


def _opts(
    flags: str = "",
    valued: str = "",
    attached: str = "",
    number: str = "",
    module: str = "",
    file: str = "",
    evals: str = "",
    prints: str = "",
    script: str = "",
    inline: str = "",
    code: str = "",
    stdin: str = "",
    interactive: str = "",
    tests: str = "",
    check: str = "",
    endings: str = "",
    shell: bool = False,
) -> ProgramOptions:
    named: dict[OptionKind, str] = {
        **{"flag": flags, "valued": valued, "attached": attached, "number": number},
        **{"module": module, "file": file},
        **{"eval": evals, "print": prints, "script": script, "inline": inline},
        **{"code": code, "stdin": stdin, "interactive": interactive, "tests": tests},
        **{"check": check},
    }
    return ProgramOptions(
        kinds={name: kind for kind, names in named.items() for name in names.split()},
        endings=tuple(endings.split()),
        shell=shell,
    )


_SHELL = _opts(
    flags="-a -b -e -f -h -i -k -l -m -p -r -t -u -v -x -B -C -E -H -P -T "
    "--login --norc --noprofile --posix --restricted --verbose --noediting",
    valued="-o +o -O +O",
    file="--rcfile --init-file",
    inline="--version --help",
    code="-c",
    stdin="-s",
    check="-n",
    shell=True,
)
# What their `-c` takes is not read as bash does.
_OTHER_SHELL = _SHELL.model_copy(
    update={"kinds": {n: kind for n, kind in _SHELL.kinds.items() if kind != "code"}}
)
_NODE = _opts(
    flags="--inspect --inspect-brk --no-warnings --no-deprecation --enable-source-maps "
    "--trace-warnings --trace-uncaught --throw-deprecation --preserve-symlinks "
    "--expose-gc --abort-on-uncaught-exception --watch --no-addons "
    "--test-only --test-force-exit --test-update-snapshots "
    "--experimental-test-coverage --experimental-test-module-mocks "
    # Printing the help, it still loads its modules.
    "--experimental-strip-types --experimental-vm-modules -h --help "
    "--transpile-only -T --files --swc --esm --skip-project --no-cache",
    valued="--inspect-port --title --env-file --conditions -C --input-type --tsconfig "
    "-P --project -O --compiler-options --test-name-pattern --test-skip-pattern "
    "--test-reporter-destination --test-concurrency --test-timeout --test-shard "
    "--disable-warning",
    module="-r --require --import --loader --experimental-loader --test-reporter",
    file="--test-global-setup --snapshot-blob",
    evals="-e --eval -pe",
    prints="-p --print",
    inline="-v --version",
    stdin="-",
    interactive="-i --interactive",
    tests="--test",
    check="--check -c",
    endings=".js",
)
_TYPESCRIPT = _NODE.model_copy(update={"endings": (".ts", ".tsx", ".js")})
# Its `-p` takes no code, and it loads its compiler by name or path.
_TS_NODE: dict[str, OptionKind] = {
    **dict.fromkeys(("-p", "--print"), "flag"),
    **dict.fromkeys(("-C", "--compiler", "--transpiler"), "module"),
}
INTERPRETERS = {
    **dict.fromkeys(("bash", "sh", "dash"), _SHELL),
    **dict.fromkeys(("zsh", "ksh"), _OTHER_SHELL),
    "node": _NODE.model_copy(update={"subcommands": frozenset({"inspect"})}),
    "tsx": _TYPESCRIPT.model_copy(update={"subcommands": frozenset({"watch"})}),
    "ts-node": _TYPESCRIPT.model_copy(update={"kinds": _NODE.kinds | _TS_NODE}),
    "python": _opts(
        flags="-b -B -d -E -I -O -OO -P -q -s -S -u -v -x",
        valued="-W -X --check-hash-based-pycs",
        inline="-c -m -V -h --version --help",
        stdin="-",
        interactive="-i",
    ),
    "ruby": _opts(
        flags="-a -c -d -l -n -p -s -v -w -W -y --verbose",
        valued="-I -E -F",
        module="-r",
        evals="-e",
        inline="-h --version --help",
        stdin="-",
        endings=".rb",
    ),
    "perl": _opts(
        flags="-a -c -f -n -p -s -t -T -u -U -v -w -W -X",
        valued="-I -M -m",
        attached="-C -D -F -i -x",
        number="-0 -l",
        evals="-e -E",
        inline="-h -V --version --help",
        stdin="-",
    ),
    "php": _opts(
        flags="-a -e -h -H -i -m -n -q -s -v",
        valued="-c -d --define",
        module="-z --zend-extension",
        evals="-r -R -B -E --run --process-code --process-begin --process-end",
        script="-f -F --file --process-file",
        inline="--version --help",
        check="-l",
    ),
    # The file comes first, with no options.
    **dict.fromkeys(
        ("source", "."), _opts(shell=True).model_copy(update={"path_first": True})
    ),
}
# Words that run the rest of the command, with the options each takes.
PREFIXES = {
    "sudo": _opts(flags="-E -H -n -S -b -s -P -k", valued="-u -g -C -h -p -r -t -U -T"),
    "env": _opts(flags="-i -0 -v --ignore-environment", valued="-u --unset"),
    "nohup": _opts(),
    "time": _opts(flags="-p -v -a -q", valued="-o -f"),
    "exec": _opts(flags="-c -l", valued="-a"),
    "builtin": _opts(),
    # `command -v x` prints where x is and runs nothing.
    "command": _opts(flags="-p", inline="-v -V"),
    "nice": _opts(valued="-n --adjustment"),
    "stdbuf": _opts(valued="-i -o -e"),
    "setsid": _opts(flags="-f -w -c"),
    "timeout": _opts(
        flags="--preserve-status --foreground -v", valued="-s --signal -k --kill-after"
    ),
}
# It runs the words after its options as a command, with the items it reads after them.
XARGS = _opts(
    flags="-0 -e -i -l -o -p -r -t -x --null --eof --replace --max-lines --open-tty "
    "--interactive --no-run-if-empty --verbose --exit --show-limits",
    valued="-a -d -E -I -L -n -P -s --arg-file --delimiter --max-args --max-procs "
    "--max-chars --process-slot-var",
    inline="--help --version",
)
# What is known here by its name, unless the command makes a function of it.
BY_NAME = frozenset({*INTERPRETERS, *PREFIXES, "eval", "find", "npm", "xargs"})
# A long option with its value attached takes no other word, but these run the rest in
# another folder, or run something else.
_ELSEWHERE = frozenset(
    "--chdir --chroot --cwd --dir --split-string --run --server --build-snapshot-config "
    "--experimental-config-file --experimental-sea-config".split()
)
_PYTHON_NAME = re.compile(r"python(\d+(\.\d+)*)?")
# In octal. What perl's `-0` takes in hexadecimal goes to its `-x` here, to the same effect.
_NUMBER = re.compile(r"[0-7]+")


def known_as(program: str) -> str:
    return "python" if _PYTHON_NAME.fullmatch(program) else program


def read_options(
    words: list[str], program: ProgramOptions
) -> tuple[list[Option], list[str]]:
    """The options that ``words`` start with, and the words after them. Raises
    ``Unclear`` at one that is not listed, as it may take the next word."""
    options: list[Option] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word == ITEMS:
            has_code = any(option.kind == "eval" for option in options)
            if has_code and _LOADS.isdisjoint(program.kinds.values()):
                break  # They are for the code: none of its options runs a file.
            raise Unclear(word)  # An item may be an option, with what that takes.
        if word in program.subcommands:
            options.append(Option(name=word, kind="subcommand"))
            index += 1
            continue
        if not word.startswith(("-", "+")):
            break
        index += 1
        if word == "--" or (word == "-" and program.shell):
            if program.subcommands.isdisjoint(words[index : index + 1]):
                break
            continue
        for option in _options_in(word, program):
            following = words[index] if index < len(words) else ""
            if option.kind == "print":
                # Node ignores a value attached to it.
                option.value = None
                option.kind = "flag" if following[:1] in ("", "-") else "eval"
            if option.kind in _TAKE_A_VALUE and option.value is None:
                option.value = following
                index += 1
            # An item would be its value, or all of the code that it is given.
            code = {"eval": option.value, "inline": following}.get(option.kind)
            if ITEMS in (option.value, code) or code == ITEM:
                raise Unclear(word)
            options.append(option)
        # What follows these is no option, unless it follows a shell's `-s`.
        last = options[-1].kind if options else "flag"
        if last in ("inline", "script") or (last == "stdin" and not program.shell):
            break
    return options, words[index:]


def _options_in(word: str, program: ProgramOptions) -> list[Option]:
    """The options in one word, each with the value attached to it: ``-uWignore`` is
    ``-u``, and ``-W`` with ``ignore``."""
    if program.shell and f"-{word}" in program.kinds:
        word = f"-{word}"  # `bash -norc` is `bash --norc`.
    name, attached, value = word.partition("=")
    kind = program.kinds.get(name)
    if kind is None and attached and word.startswith("--"):
        # Many programs take the start of a long option's name for all of it.
        if not any(known.startswith(name) for known in (*_ELSEWHERE, *program.kinds)):
            kind = "flag"
    if kind is not None:
        return [Option(name=name, kind=kind, value=value if attached else None)]
    if word.startswith("--"):
        raise Unclear(word)
    options: list[Option] = []
    at = 1
    while at < len(word):
        name, at = word[0] + word[at], at + 1
        kind = program.kinds.get(name)
        if kind is None:
            raise Unclear(word)
        if kind == "number" and (number := _NUMBER.match(word, at)):
            at = number.end()
        if at < len(word) and not program.shell and kind in _TAKE_THE_REST:
            return [*options, Option(name=name, kind=kind, value=word[at:])]
        options.append(Option(name=name, kind=kind))
    return options
