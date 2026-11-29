"""The shim's own ID for the computer it runs on.

HELLO carries `machine_id`, and so do every audit record and every folder
grant. The platform knows a computer by it: a chat is bound to it, and a
second connection under the same ID takes the first one's place for good
(`another_shim_connected`). It was the operating system's own identifier
for the installation, as read (IOPlatformUUID, /etc/machine-id,
MachineGuid), which other software on the computer reads too, and which
machine-id(5) asks applications to hash with a key of their own before it
goes over a network. Where none could be read it was the hostname and a
random UUID.

The ID is now derived from two things together, neither of which is sent,
logged or printed:

- The operating system's identifier, when one can be read
  (platform_info.os_machine_identifier). It tells apart two computers that
  share a home folder, and so the value below.
- A random value the shim makes at the first start that needs an ID, and
  keeps in its own folder (seed_path). It tells apart two computers whose
  operating systems hold the same identifier (made from one image), and
  two accounts on one computer, and it makes the ID something nobody can
  work out from the operating system's identifier.

With no identifier to read, the ID comes from the stored value alone, never
from the hostname. An identifier that is there and couldn't be read this
once is another matter: the ID without it would be another computer's, so
that start stops and the next one reads it again (OsIdentifierUnreadable).

So is a Linux identifier whose file this account could read at one start
and may not read at the next (its mode changed, or the shim now runs in a
sandbox). A file the account may not read counts as no identifier, which
is right for one it never could read and would make this computer a new
one here. A start that reads the identifier from a file therefore keeps,
beside the stored value, the ID it derived and what stat says of that file
(kept_path), and a start that finds the very same file shut to it goes on
under that ID. The identifier itself is never stored.

So a computer keeps its ID from one start to the next, and when the program
is reinstalled or upgraded, for as long as the shim's folder is kept and
the operating system's identifier stays the same. Deleting the stored value
gives the computer a new ID.

A `machine_id` the person sets themselves is sent as given, and none of
this runs (daemon.resolve_machine_id).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

from . import platform_info
from .audit import _fallback_path
from .fsops import rename_no_replace_in_one_step, temporary_sibling

logger = logging.getLogger(__name__)

# The stored value's file, in the shim's own folder.
SEED_FILE_NAME = "machine-id-seed"
# Beside it, the IDs kept for the identifier files they were derived from
# (kept_path), and how many: one for each computer that shares the folder,
# and a few more for files that were written again since.
KEPT_FILE_NAME = "machine-id-kept"
_KEPT_FILES = 8
# More than that many entries take, many times over. A file past it is not
# one this wrote, and isn't read to its end to find that out.
_KEPT_BYTES = 64 * 1024
_KEPT = b"autogpt-local-executor machine_id kept v1"
_SEED_BYTES = 32
_HEX_DIGITS = frozenset("0123456789abcdef")
# How long a start waits for a value another start is still writing under
# the name (_place's last way), and how often it looks.
_BEING_WRITTEN_SECONDS = 2.0
_BEING_WRITTEN_POLL_SECONDS = 0.02

# The derivation below, and the form its inputs take, can't change once
# computers are registered under it: the platform knows a computer by this
# ID and binds each chat to it, so another derivation would cut every chat
# off from its computer. tests/test_machine_identity.py pins it with known
# inputs and outputs. A new one would need a new label and a way to carry
# every computer over.
_DERIVATION = b"autogpt-local-executor machine_id v1"


class MachineIdError(Exception):
    """The value the machine ID is derived from can't be read, made or
    kept. `error` is the storage error behind it, or None for a file that
    doesn't hold a value."""

    def __init__(self, description: str, error: OSError | None = None) -> None:
        super().__init__(f"{description} ({error})" if error is not None else description)
        self.description = description
        self.error = error


class OsIdentifierUnreadable(MachineIdError):
    """The operating system's identifier is there and couldn't be read at
    this start (platform_info.MachineIdentifierUnreadable). The ID derived
    without it would differ from the one every other start derives."""


def canonical_os_identifier(identifier: str | None) -> str | None:
    """`identifier` in the one form the derivation takes: 32 hex digits in
    lower case, without the space around them, braces or dashes, so that one
    computer can't get two IDs from how its identifier is written. Each
    source holds 128 bits; anything else (an empty file, systemd's
    `uninitialized` while a first boot isn't done) is None, no identifier."""
    if identifier is None:
        return None
    text = identifier.strip().strip("{}").replace("-", "").lower()
    if len(text) != 32 or not _HEX_DIGITS.issuperset(text):
        return None
    return text


def derive_machine_id(os_identifier: str | None, seed: bytes) -> str:
    """The machine ID for an operating system's identifier, in any spelling,
    or None for none, and the shim's stored value: a keyed hash of the
    identifier under the stored value (HMAC-SHA256, as
    sd_id128_get_machine_app_specific does with an application's key),
    written as a UUID. Pinned: see _DERIVATION."""
    canonical = canonical_os_identifier(os_identifier) or ""
    message = _DERIVATION + b"\0" + canonical.encode("ascii")
    digest = hmac.new(seed, message, hashlib.sha256).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def seed_path() -> Path:
    """Where the stored value is kept: the shim's own folder under the home
    folder, AUTOGPT_SHIM_FALLBACK_DIR (~/.autogpt-local-executor).

    That folder is the one every shim of an account uses whatever its
    config file and audit log: it holds the lock a new audit key is made
    under, the stored sign-in's locks, and the audit key itself where there
    is no keychain. So an account's shims share one ID however they are
    set up, which the platform's one connection for each computer goes by,
    and the ID sits with the key that signs the folder grants that name it.
    Beside the audit log it would follow `audit_log_path`, and a second
    config would look like a second computer. The setting that moves the
    folder, for a home that can't hold it, moves this with it.

    Not the keychain, where the audit key usually is: Windows' credential
    store can follow an account from one of a domain's computers to another,
    a locked keychain would hold up the ID, and a file can be made in a way
    that lets only one of two starts' values stand.

    The folder is in the home folder, so computers that share one (an NFS
    home, a roaming Windows profile) share the value; their operating
    systems' identifiers tell them apart."""
    return _fallback_path().with_name(SEED_FILE_NAME)


def stored_seed() -> bytes:
    """The shim's stored value, made now if there is none. A write: only a
    start calls this.

    Made once. A new value is written whole to a file of its own (owner-only
    from its creation, synced) and only then given the value's name, in a
    way that fails if the name is taken, always in one step (_place): two
    starts that each found none both go on with the one that got the name
    first. So a file under that name is a whole value, or on a filesystem
    where the name has to be made first, one another start is writing this
    moment, which is waited for (_read_whole). One that stays short of a
    value, or holds anything else, was not written here: it raises
    MachineIdError rather than be read as a value or replaced.

    A storage error raises MachineIdError too. A value made and not kept
    would be another at the next start, and the platform would see a new
    computer each time."""
    path = seed_path()
    seed = _read_whole(path)
    if seed is not None:
        return seed
    temp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with os.fdopen(os.open(temp, flags, 0o600), "wb") as handle:
                handle.write(secrets.token_bytes(_SEED_BYTES).hex().encode("ascii") + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            with contextlib.suppress(FileExistsError):
                # Another start's value has the name: its, not this one's.
                _place(temp, path)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(temp)
    except OSError as exc:
        raise MachineIdError(
            f"The value the machine ID is derived from couldn't be kept at {path}", exc
        ) from exc
    seed = _read_whole(path)
    if seed is None:
        raise MachineIdError(
            f"The value the machine ID is derived from was removed from {path} as it was made"
        )
    return seed


def _place(temp: Path, path: Path) -> None:
    """Give the value in the file at `temp` the name `path`, unless
    something has that name already: FileExistsError then, and what has it
    is left alone. In one step, whichever way it takes, so that two starts
    can't both find the name free and one replace the other's value after
    that start has read it.

    - A hard link, where there are hard links: it fails if the name exists,
      on every POSIX filesystem, NFS included.
    - Else a rename that refuses to replace, where the system has one in one
      step: Windows' rename, Linux's and macOS's with their flag for it
      (fsops.rename_no_replace_in_one_step).
    - Else (no links, and a kernel or a filesystem without that flag: FAT
      and exFAT, an SMB share without links, sshfs) the name is made new and
      the value written under it. Making a name new fails if it exists
      everywhere. The value isn't under the name from the first moment
      then, which is why a start waits for one still being written
      (_read_whole).

    Not a look for the name followed by a rename, which those last
    filesystems would otherwise need: another start's value could take the
    name between the two."""
    if os.name != "nt":
        try:
            os.link(temp, path)
            return
        except FileExistsError:
            raise
        except OSError:
            pass
    if rename_no_replace_in_one_step(temp, path):
        return
    _write_under_a_new_name(temp.read_bytes(), path)


def _write_under_a_new_name(value: bytes, path: Path) -> None:
    """Make the name `path`, which fails if something has it, and write
    `value` under it. A write that fails part way takes the name away
    again: this start made it, and it holds no whole value.

    Once a whole value is under the name, it stays, even if the write or
    the sync then fails: another start may have read it by then and gone on
    under its ID, and with the file removed the next start would make
    another value. The failure is still raised, and this start stops.

    Whole is what a start that reads the file takes for the value (_read),
    which is the digits with or without their line ending. So a write that
    got the digits to the disk and failed on the line ending leaves the
    file too. It used to be removed, as anything short of the whole write
    was, after another start could have read it."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags, 0o600)
    written = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            written = True
            os.fsync(handle.fileno())
    except BaseException:
        # All of it written is whole without a look, which a disk that just
        # failed might not give.
        if not written and not _holds_a_value(path):
            with contextlib.suppress(OSError):
                os.unlink(path)
        raise


def _holds_a_value(path: Path) -> bool:
    """Whether a start that read the file at `path` now would take what it
    holds for the value. Not for a file that can't be read."""
    try:
        return _read(path) is not None
    except MachineIdError:
        return False


class _StillBeingWritten(Exception):
    """The file holds the start of a value and nothing else: another start
    may be writing it this moment (_write_under_a_new_name)."""


def _read_whole(path: Path) -> bytes | None:
    """`_read`, waiting a short while for a value another start is still
    writing. One that is still short of a value after that is no value."""
    give_up = time.monotonic() + _BEING_WRITTEN_SECONDS
    while True:
        try:
            return _read(path, may_be_unfinished=time.monotonic() < give_up)
        except _StillBeingWritten:
            time.sleep(_BEING_WRITTEN_POLL_SECONDS)


def _read(path: Path, *, may_be_unfinished: bool = False) -> bytes | None:
    """The value in the file at `path`: None when there is no file,
    MachineIdError when it can't be read or doesn't hold a whole value.
    With `may_be_unfinished`, _StillBeingWritten for a file that holds only
    the start of a value."""
    try:
        with open(path, "rb") as handle:
            # One byte more than a value with its line ending, to tell a
            # longer file from a value.
            data = handle.read(2 * _SEED_BYTES + 3)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MachineIdError(
            f"The value the machine ID is derived from couldn't be read from {path}", exc
        ) from exc
    text = data.decode("ascii", "replace").removesuffix("\n").removesuffix("\r")
    if len(text) != 2 * _SEED_BYTES or not _HEX_DIGITS.issuperset(text):
        if may_be_unfinished and len(data) < 2 * _SEED_BYTES and _HEX_DIGITS.issuperset(text):
            raise _StillBeingWritten
        raise MachineIdError(
            f"{path} doesn't hold the value the machine ID is derived from, which the shim "
            "writes whole or not at all. The shim won't replace it: this computer would get "
            "a new machine ID, and each chat bound to the old one would ask for its computer "
            "and folder again. Move the file aside to start under a new ID"
        )
    return bytes.fromhex(text)


def own_machine_id() -> str:
    """This computer's machine ID, for this account's shim, making the
    stored value if there is none (stored_seed): MachineIdError when it
    can't be read or kept, and OsIdentifierUnreadable when the operating
    system's identifier couldn't be read this once. The identifier comes
    first: a start that stops there has made no value.

    A start that reads the identifier from a file keeps its ID for that
    file, and one that has no identifier because the file is now shut to
    this account goes on under the ID kept for it (kept_path). So does one
    that reads an identifier from a file looked in later, because the one
    it read before is now shut."""
    try:
        identifier = platform_info.os_machine_identifier()
    except platform_info.MachineIdentifierUnreadable as exc:
        raise OsIdentifierUnreadable(
            f"The operating system's identifier for this computer couldn't be read ({exc})"
        ) from exc
    seed = stored_seed()
    canonical = canonical_os_identifier(identifier)
    # Linux keeps the identifier in more than one file, and they can hold
    # two. The ID is from the first one read, so a later file's identifier
    # doesn't take its place while that first file is only shut.
    kept = _kept_for_a_file_shut_since(seed)
    if kept is not None:
        return kept
    if canonical is None:
        return derive_machine_id(None, seed)
    machine_id = derive_machine_id(canonical, seed)
    _keep_for_its_file(canonical, machine_id, seed)
    return machine_id


# ── The ID kept for the file its identifier was read from ────────────────────


def kept_path() -> Path:
    """Where the IDs derived from an identifier's file are kept, beside the
    stored value: for each such file, what stat said of it when it was read
    (its inode, when it was last written, its size), the ID, and a check of
    the two under the stored value.

    It answers one question for a later start: this file, which the account
    may not read now, is it the one an earlier start read, as it was then?
    Changing a file's permissions leaves those three as they were, and
    writing it again or replacing it doesn't. If so, the identifier in it
    is the one the kept ID was derived from, and the computer is the same
    one. Without that, a file that was readable at one start and isn't at
    the next gave the computer the ID it has with no identifier at all:
    a new computer to the platform.

    Going by the file, and not by there being a kept ID, is what keeps two
    computers that share this folder (an NFS home) apart: one that could
    never read its own identifier finds a file of its own, which nothing
    was kept for, and has the ID from the stored value alone, as before.

    The check binds an entry to the stored value it was made under, so a
    new value (the old one deleted, for a new ID) takes up none of the old
    one's entries. The identifier is not in the file, in any form: the ID
    is what the platform is sent anyway."""
    return seed_path().with_name(KEPT_FILE_NAME)


def _entry(
    file: platform_info.MachineIdentifierFile, machine_id: str, seed: bytes
) -> dict[str, Any]:
    """What is kept for `file`, which must have what stat says of it."""
    assert file.written is not None
    inode, written_ns, size = file.written
    told = [file.path, inode, written_ns, size, machine_id]
    message = _KEPT + b"\0" + json.dumps(told, ensure_ascii=True).encode("ascii")
    return {
        "path": file.path,
        "inode": inode,
        "written_ns": written_ns,
        "size": size,
        "machine_id": machine_id,
        "check": hmac.new(seed, message, hashlib.sha256).hexdigest(),
    }


def _kept_entries(seed: bytes) -> list[dict[str, Any]]:
    """The entries kept under `seed`, oldest first. There are none for no
    file, one that can't be read, or one that isn't what this writes; an
    entry made under another stored value, or changed since, is left out.

    Whatever the file holds, a start goes on without it: brackets nested
    past what the parser will follow are a RecursionError, not a
    ValueError, and stopped every start until the file was deleted."""
    try:
        with open(kept_path(), "rb") as handle:
            data = handle.read(_KEPT_BYTES + 1)
        if len(data) > _KEPT_BYTES:
            return []
        kept = json.loads(data)
    except (OSError, ValueError, RecursionError):
        return []
    entries = kept.get("files") if isinstance(kept, dict) else None
    if not isinstance(entries, list):
        return []
    whole = []
    for entry in entries:
        try:
            file = platform_info.MachineIdentifierFile(
                entry["path"], None, (entry["inode"], entry["written_ns"], entry["size"])
            )
            sound = (
                isinstance(file.path, str)
                and all(type(number) is int for number in file.written or ())
                and isinstance(entry["machine_id"], str)
                and isinstance(entry["check"], str)
                and hmac.compare_digest(
                    entry["check"], _entry(file, entry["machine_id"], seed)["check"]
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
        if sound:
            whole.append(_entry(file, entry["machine_id"], seed))
    return whole


def _same_file(entry: dict[str, Any], file: platform_info.MachineIdentifierFile) -> bool:
    return (entry["path"], (entry["inode"], entry["written_ns"], entry["size"])) == (
        file.path,
        file.written,
    )


def _keep_for_its_file(canonical: str, machine_id: str, seed: bytes) -> None:
    """Keep `machine_id` for the file the identifier `canonical` was read
    from, if it was read from one (Linux), unless it is kept already: most
    starts write nothing.

    For a later start's sake. This one has its ID, so nothing that goes
    wrong here stops it; the next start that reads the identifier tries
    again."""
    try:
        file = next(
            (file for file in platform_info.machine_identifier_files() if file.content), None
        )
        # The file the identifier came from, or nothing is kept: a read
        # that gives another answer now is not the one the ID is from.
        if file is None or file.written is None:
            return
        if canonical_os_identifier(file.content) != canonical:
            return
        entries = _kept_entries(seed)
        mine = _entry(file, machine_id, seed)
        if mine in entries:
            return
        others = [entry for entry in entries if not _same_file(entry, file)]
        kept = {"version": 1, "files": [*others[-(_KEPT_FILES - 1) :], mine]}
        path = kept_path()
        temp = temporary_sibling(path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        try:
            with os.fdopen(os.open(temp, flags, 0o600), "wb") as handle:
                handle.write(json.dumps(kept, indent=1).encode("ascii") + b"\n")
            # Whole or not at all, and the last of two starts' stands:
            # each writes what it found and its own.
            os.replace(temp, path)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(temp)
    except OSError as exc:
        logger.debug("The machine ID couldn't be kept for its identifier's file: %s", exc)


def _kept_for_a_file_shut_since(seed: bytes) -> str | None:
    """The ID kept for an identifier file that is there, that this account
    may not read, and that is as it was when an earlier start read it. None
    when there is no such file, which is every start on macOS and Windows,
    and on Linux every start whose identifier files are absent, readable,
    or were never read.

    Only for a file looked in before the one this start's read stopped at:
    the first that can be read and holds anything, an identifier or not
    (systemd's `uninitialized`). A shut file that comes after that one is
    not where this start's answer came from, so what becomes of it changes
    nothing."""
    try:
        shut = []
        for file in platform_info.machine_identifier_files():
            if file.content:
                break
            if file.content is None and file.written is not None:
                shut.append(file)
    except OSError:
        return None
    if not shut:
        return None
    entries = _kept_entries(seed)
    for file in shut:
        for entry in entries:
            if _same_file(entry, file):
                logger.warning(
                    "This account may no longer read %s, which holds the operating system's "
                    "identifier for this computer. The file is as it was when the shim last "
                    "read it, so this computer keeps its machine ID. Make the file readable "
                    "again (it is world-readable by default): if it is written again while "
                    "the shim can't read it, the platform will see a new computer.",
                    file.path,
                )
                return str(entry["machine_id"])
    return None


__all__ = [
    "KEPT_FILE_NAME",
    "SEED_FILE_NAME",
    "MachineIdError",
    "OsIdentifierUnreadable",
    "canonical_os_identifier",
    "derive_machine_id",
    "kept_path",
    "own_machine_id",
    "seed_path",
    "stored_seed",
]
