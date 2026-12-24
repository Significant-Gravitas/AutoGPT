"""What ``npm`` runs of the package it is in: the scripts in its ``package.json``, which
``npm run``, ``npm test`` and ``npm install`` run."""

from pydantic import BaseModel

from .program_options import ITEMS, Unclear

# Options that name the folder of the package, each of them with one dash or two.
_FOLDER = frozenset({"prefix", "C"})
# Options that run it for another package, or for several: the shortest forms npm takes
# for `--prefix`, and a workspace.
_ELSEWHERE = frozenset({"prefi", "workspace", "workspaces"})
# Its options of one letter, which may be given together: `-sC app`. Those of `C` and `w`
# are the ones above.
_LETTERS = frozenset("acfgLlmpCSBDEOP?Hhvwydqsn")
# Commands that run no script of the package. Only as the first word: after an option,
# one of these may be that option's value (`--loglevel info`).
_RUN_NONE = frozenset(
    "access audit bin c cache completion config docs doctor exec explain fund get help "
    "info la list ll ls outdated pkg prefix query root s search set show v view whoami "
    "why x".split()
)


class Package(BaseModel):
    # Its folder as written. None for the one npm runs in, or else the nearest above it
    # that has a ``package.json``.
    folder: str | None = None


def npm_package(words: list[str]) -> Package | None:
    """The package whose scripts ``npm`` may run, given the ``words`` after it; None
    where they name no command, so that it runs none."""
    if words[:1] and words[0] in _RUN_NONE:
        return None
    package, given, at = Package(), False, 0
    while at < len(words) and words[at] != "--":
        word, at = words[at], at + 1
        if word == ITEMS:
            raise Unclear(word)  # An item may be an option that names another package.
        if not word.startswith("-"):
            given = True
            continue
        name, attached, value = word.lstrip("-").partition("=")
        if name in _FOLDER:
            package.folder = value if attached else "".join(words[at : at + 1])
            at += not attached
            if not package.folder:
                raise Unclear(word)
        elif name in _ELSEWHERE or _LETTERS.issuperset(name) and {*name} & {*"Cw"}:
            raise Unclear(word)
    # After a `--`, every word is one of the command's.
    return package if given or words[at + 1 :] else None
