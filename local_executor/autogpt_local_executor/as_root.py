"""A run as root goes by root's own home.

sudo can be set to hand a command the environment of whoever ran it: a Mac's
keeps HOME, and `sudo -E` keeps all of it. The program run as root then
installed, signed in and wrote its entry in that person's own folders, as
root. Their files were root's afterwards, and their next run, without sudo,
failed on them.

So where the program runs as root and its environment names a folder that
belongs to another account, it does not go by that folder (go_by_roots_own):

- HOME becomes root's own home, as the account database has it (`/root`,
  `/var/root` on a Mac).
- Each folder the environment names for an account (FOLDERS) is left to
  its default, which is under that home.

Nothing is done about the address of the session's message bus
(DBUS_SESSION_BUS_ADDRESS), which `sudo -E` keeps as well: another
account's bus turns root away by itself, so the keychain and the service
manager behind it are not reached either way, and the run says so.

A home folder that root owns, root's own or one it was given on purpose, is
left as it is, and so is everything of an account that is not root. Nothing
is said for it: what a run writes, it names with the folder it is in.

`cli.main` does this before anything else, for every command, since each
reads what another wrote: a command `connect` prints for the person to run
next looks where `connect` wrote. What a person names themselves is theirs
to name, and is gone by as it is: a config file (`--config`), a folder for
a chat, AUTOGPT_SHIM_FALLBACK_DIR.

install.sh does the same for the folders it reads, before it reads them.

On a Mac, root's own home has no keychain unless somebody made one, and a
keychain is where the sign-in is kept. macOS then asks on the screen, once
there is a sign-in to keep ("Keychain Not Found", with Cancel and Reset To
Defaults), and waits for an answer for as long as it takes: after the
person has signed in, with nothing said in the terminal.
has_no_keychain_on_a_mac says so beforehand, so that `connect` can say what
it says of any keychain it can't reach, before the sign-in.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path

# The folders an environment names for an account, besides its home: the
# XDG base directories. Whatever the program, or anything it loads or
# starts (the keychain's library, computer use's driver, a chat's
# command), would read or write under one is left to that folder's default
# under HOME.
FOLDERS = (
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
)


# What macOS answers an account that has no keychain to keep anything in
# (errSecNoDefaultKeychain).
_NO_DEFAULT_KEYCHAIN = -25307


def effective_user() -> int | None:
    """The ID of the account this run acts as. None on Windows, which has
    no such ID, and has the app in this command's place."""
    asked = getattr(os, "geteuid", None)
    return None if asked is None else asked()


def go_by_roots_own(environ: MutableMapping[str, str]) -> None:
    """Change `environ` so that a run as root goes by none of another
    account's folders. Nothing is changed for any other account, or where
    every folder it names is root's."""
    if effective_user() != 0:
        return
    home = environ.get("HOME")
    if home and _belongs_to_another(home):
        own = _roots_own_home()
        if own:
            environ["HOME"] = own
    for name in FOLDERS:
        folder = environ.get(name)
        if folder and _belongs_to_another(folder):
            del environ[name]


def _belongs_to_another(folder: str) -> bool:
    """Whether `folder` belongs to another account than root. Where
    nothing can be learned of it, it belongs to nobody else."""
    owner = _owner_of(folder)
    return owner is not None and owner != 0


def _owner_of(folder: str) -> int | None:
    """The ID of the account `folder` belongs to: the folder itself, or,
    where it is not there yet, the nearest one above it that is, which is
    where it would be made. None where that can't be read."""
    asked = Path(os.path.abspath(folder))
    for there in (asked, *asked.parents):
        try:
            return os.stat(there).st_uid
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            return None
    return None


def _roots_own_home() -> str | None:
    """Root's home folder as the account database has it, whatever the
    environment says. None where there is no such database to ask, or no
    such account in it."""
    try:
        import pwd

        return pwd.getpwuid(0).pw_dir or None
    except (ImportError, KeyError):
        return None


def has_no_keychain_on_a_mac(platform: str) -> bool:
    """Whether this run is root's, on a Mac, and root has no keychain
    there to keep a sign-in in. Asked of macOS itself, which answers at
    once and asks nobody anything."""
    return (
        platform == "darwin"
        and effective_user() == 0
        and _default_keychain_status() == _NO_DEFAULT_KEYCHAIN
    )


def _default_keychain_status() -> int | None:
    """What macOS answers when it is asked for the account's default
    keychain (SecKeychainCopyDefault): 0 where there is one. None where it
    can't be asked, as on a computer that is no Mac."""
    import ctypes

    try:
        security = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
        # The keychain itself is not used, and the one reference to it is
        # left to the end of the process.
        keychain = ctypes.c_void_p()
        return int(security.SecKeychainCopyDefault(ctypes.byref(keychain)))
    except (OSError, AttributeError):
        return None
