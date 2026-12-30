"""What a command for cmd.exe or PowerShell says of files, as far as its words tell.

Nothing here reads those shells as they read a command, so these are the names in it that
look like a file's: one that it only lists or moves is among them.
"""

import ntpath
import re

_SCRIPT = re.compile(
    r"\.(py|ps1|bat|cmd|js|mjs|cjs|ts|vbs|wsf|sh|rb|pl|php)$", re.IGNORECASE
)
_BETWEEN_WORDS = re.compile(r"[\s\"'&|;,()<>^=]+")
_WORD = re.compile(r'"([^"]*)"|\'([^\']*)\'|[^\s"\'&|;,()<>^=]+')
# No name of one file, and an address.
_NO_FILE = re.compile(r"[*?]|://")
# What the shell fills in, so that the file cannot be told here.
_FILLED_IN = re.compile(r"[%$]|^~")
_PACKAGE_RUNNER = re.compile(r"(npm|npx|pnpm|yarn|bun)(\.cmd|\.exe)?", re.IGNORECASE)
_BETWEEN_COMMANDS = re.compile(r"[&|;\n]+")
_INTO = re.compile(r">>?\s*(\"[^\"]+\"|[^\s&|<>\"]+)")
# These put a file where the last name in them says.
_PUTS_LAST = re.compile(
    r"\b(copy|xcopy|move|ren|rename|cp|mv|copy-item|move-item|rename-item)\b",
    re.IGNORECASE,
)
# And these, where any of them does.
_PUTS_ANY = re.compile(
    r"\b(tee|curl|wget|iwr|invoke-webrequest|(set|add)-content|out-file|new-item"
    r"|tee-object|writealltext)\b",
    re.IGNORECASE,
)
# Each of its names can be in any folder that it goes to, so there is an end to both.
_MOST_NAMES, _MOST_FOLDERS = 500, 20
_FOLDER = re.compile(r"\b(?:cd|chdir|pushd)\s+(?:/d\s+)?(\"[^\"]+\"|[^\s&|;]+)", re.I)


def scripts_named(command: str) -> list[list[str]]:
    """Each script by what its name may be: in quotes that can have spaces, or be a word
    of a command."""
    scripts = [
        [name for name in script if _SCRIPT.search(name) and not _NO_FILE.search(name)]
        for script in _names(command)
    ]
    return [script for script in scripts if script]


def is_filled_in(name: str) -> bool:
    return _FILLED_IN.search(name) is not None


def runs_packages(command: str) -> bool:
    return any(map(_PACKAGE_RUNNER.fullmatch, _BETWEEN_WORDS.split(command)))


def names_written(command: str) -> list[str]:
    """What it writes to, from the folder it starts in, and from each that it goes to."""
    names: list[str] = []
    for part in _BETWEEN_COMMANDS.split(command):
        names += [into.strip('"') for into in _INTO.findall(part)]
        there = _names(part)
        if _PUTS_LAST.search(part):
            # In quotes, the name itself or a whole command, which has it at its end.
            names += [there[-1][0], there[-1][-1]]
        elif _PUTS_ANY.search(part):
            names += [name for word in there for name in word]
    names = list(dict.fromkeys(names))[:_MOST_NAMES]
    went_to = [folder.strip('"') for folder in _FOLDER.findall(command)]
    folders = list(dict.fromkeys(["", *went_to]))[:_MOST_FOLDERS]
    return [ntpath.join(folder, name) for name in names for folder in folders]


def _names(command: str) -> list[list[str]]:
    """Each word of it. One in quotes is that text, and the words in it."""
    words: list[list[str]] = []
    for word in _WORD.finditer(command):
        text = word[1] or word[2]
        inner = [name for name in _BETWEEN_WORDS.split(text or "") if name]
        words.append([text, *inner] if text else [word[0]])
    return words
