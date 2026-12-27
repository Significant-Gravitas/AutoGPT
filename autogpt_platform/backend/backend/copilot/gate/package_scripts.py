"""What ``npm`` runs of the package it is in: the scripts in its ``package.json``, which
``npm run``, ``npm test`` and ``npm install`` run.

Which package that is has to be certain, as its file is what the supervisor is shown:
where it is not, none is named. Which of its scripts run is told only for the commands
listed here, and decides only what is read on from them. All as npm 11.17 has it."""

import json
import re

from pydantic import BaseModel

# Options that name the folder of the package, each of them with one dash or two.
_FOLDER = frozenset({"prefix", "C"})
# Options that run it for another package, or for several: the shortest form npm takes
# of `--prefix`, and a workspace. And `--script-shell` in any form, which has a program of
# its choosing run the scripts.
_ELSEWHERE = re.compile(r"prefi|workspaces?|scr.*")
# Its options of one letter, which may be given together: `-sC app`. Those of `C` and `w`
# are the ones above.
_LETTERS = frozenset("acfgLlmpCSBDEOP?Hhvwydqsn")
# Options that take no word after them, as does any that starts with `no-`. After any
# other, a word may be its value and not the command, or the script to run.
_FLAGS = frozenset(
    "s silent q quiet d dd ddd verbose if-present ignore-scripts foreground-scripts "
    "g global f force y yes json offline legacy-peer-deps".split()
)
# Commands that run no script of the package. Only as the first word: after an option,
# one of these may be that option's value (`--loglevel info`).
_RUN_NONE = frozenset(
    "access audit bin c cache completion config docs doctor edit exec explain explore "
    "fund get help info la list ll ls outdated pkg prefix query root s search set show v "
    "view whoami why x".split()
)


# Commands that run the script named after them, that run one of their own name, and
# that install. Each script runs with the ones named `pre…` and `post…` for it.
_RUN = frozenset({"run", "run-script", "rum", "urn"})
_OWN = {"test": ["test"], "tst": ["test"], "t": ["test"], "start": ["start"]}
_OWN |= {"stop": ["stop"], "restart": ["restart", "stop", "start"]}
_INSTALL = frozenset("install i add ci clean-install install-test it cit".split())
_ON_INSTALL = ("preinstall", "install", "postinstall", "prepublish", "preprepare")
_ON_INSTALL += ("prepare", "postprepare")


class Package(BaseModel):
    # Its folder as written. None for the one npm runs in, or else the nearest above it
    # that has a ``package.json``.
    folder: str | None = None
    # The scripts of it that the command runs, by name, as far as that can be told.
    scripts: tuple[str, ...] = ()


def npm_package(words: list[str]) -> Package | None:
    """The package whose scripts ``npm`` may run, given the ``words`` after it; None
    where they name no command, so that it runs none, or a package not told here. A word
    that the shell or ``xargs`` fills in is taken for no option."""
    if words[:1] and words[0] in _RUN_NONE:
        return None
    package, given, at = Package(), [], 0
    may_be_a_value = False
    while at < len(words) and words[at] != "--":
        word, at = words[at], at + 1
        if not word.startswith("-"):
            # Which of the words is the command cannot be told then, so none of them is.
            given.append("" if may_be_a_value else word)
            continue
        name, attached, value = word.lstrip("-").partition("=")
        if name in _FOLDER:
            package.folder = value if attached else "".join(words[at : at + 1])
            at += not attached
            if not package.folder:
                return None
        elif _ELSEWHERE.fullmatch(name):
            return None
        elif _LETTERS.issuperset(name) and {*name} & {*"Cw"}:
            return None
        else:
            flag = attached or name in _FLAGS or name.startswith("no-")
            may_be_a_value = not flag
    # After a `--`, every word is one of the command's.
    given += words[at + 1 :]
    package.scripts = _scripts(given)
    return package if given else None


def _scripts(given: list[str]) -> tuple[str, ...]:
    """The scripts that a command of npm runs, when it is one of those listed here.
    An empty word may be the value of an option, so what it names is not told."""
    command, *rest = given or [""]
    names = rest[:1] if command in _RUN and rest[:1] != [""] else _OWN.get(command, [])
    scripts = [f"{when}{name}" for name in names for when in ("pre", "", "post")]
    if command in _INSTALL:
        scripts += _ON_INSTALL
    if command in ("install-test", "it", "cit"):
        scripts += ["pretest", "test", "posttest"]
    return tuple(scripts)


def scripts_code(text: str, names: tuple[str, ...]) -> list[str]:
    """The code of the scripts of those names in a ``package.json``, each of which npm
    gives to a shell of its own. None of them for a file npm could not read either."""
    try:
        scripts = json.loads(text).get("scripts", {})
        codes = [scripts[name] for name in names if name in scripts]
    except (ValueError, AttributeError, TypeError, RecursionError):
        return []
    # Without a script to start it, npm runs a package's server.
    if "start" in names and "start" not in scripts:
        codes.append("node server.js")
    return [code for code in codes if isinstance(code, str)]
