"""The names a folder made from the folder chooser may have.

A person types the name in the chooser; this computer judges it, by its own
system's rules, and answers a name it won't take with a sentence the chooser
shows as it is. So each sentence here is read by a person.

It is one name, never a path: the platform says which folder the new one
goes in by a reference this computer handed out, and nothing in the name
can point anywhere else.
"""

from __future__ import annotations

from .hidden_characters import has_hidden_character
from .path_jail import _is_windows_device_name

# What every file system the shim meets allows one name: 255 bytes on Linux
# and macOS, 255 UTF-16 units on Windows.
MAX_NAME_UNITS = 255

EMPTY = "Give the folder a name."
SEPARATOR = "A folder name can't contain / or \\."
DOTS = "A folder can't be named “.” or “..”."
HIDDEN_CHARACTER = "That name has a character that can't be shown."
LEADING_DOT = "A folder name can't begin with a dot."
COLON = "A folder name can't contain a colon."
WINDOWS = "Windows doesn't allow that name."
TOO_LONG = "That name is too long."

_WINDOWS_CHARACTERS = frozenset('<>:"|?*')


def tidied(name: str) -> str:
    """The name as it would be made: without the spaces around it, which a
    person rarely means and can't see."""
    return name.strip()


def refusal(name: str, platform_name: str) -> str | None:
    """Why a tidied `name` can't be a new folder's name on this system, as a
    sentence for the person who typed it, or None for a name that can.

    Each system by its own way. A name that begins with a dot is refused on
    a Mac, as Finder refuses it, and so is a colon, which Finder shows as a
    slash; Linux and Windows take both a leading dot and, on Linux, a colon.
    Windows refuses its device names, the characters it keeps for itself and
    a name that ends in a dot, which it would silently drop.

    Everywhere: a separator, since the name is one name and no path, and a
    character that shows as nothing or reorders what is shown, since a
    listing leaves a folder of such a name out and the new one would vanish.
    """
    if not name:
        return EMPTY
    if "/" in name or "\\" in name:
        return SEPARATOR
    if name in {".", ".."}:
        return DOTS
    if has_hidden_character(name) or not _encodes(name):
        return HIDDEN_CHARACTER
    if platform_name == "darwin":
        if name.startswith("."):
            return LEADING_DOT
        if ":" in name:
            return COLON
    if platform_name == "windows" and (
        _WINDOWS_CHARACTERS.intersection(name)
        or name.endswith(".")
        or _is_windows_device_name(name)
    ):
        return WINDOWS
    if _units(name, platform_name) > MAX_NAME_UNITS:
        return TOO_LONG
    return None


def _encodes(name: str) -> bool:
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _units(name: str, platform_name: str) -> int:
    if platform_name == "windows":
        return len(name.encode("utf-16-le")) // 2
    return len(name.encode("utf-8"))


__all__ = [
    "COLON",
    "DOTS",
    "EMPTY",
    "HIDDEN_CHARACTER",
    "LEADING_DOT",
    "MAX_NAME_UNITS",
    "SEPARATOR",
    "TOO_LONG",
    "WINDOWS",
    "refusal",
    "tidied",
]
