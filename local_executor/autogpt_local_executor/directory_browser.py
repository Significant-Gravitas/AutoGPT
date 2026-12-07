"""Bounded, reference-based host directory browsing for the control channel."""

from __future__ import annotations

import errno
import os
import re
import secrets
import stat
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from . import folder_names, fsops, platform_info
from .hidden_characters import has_hidden_character

MAX_DIRECTORY_ENTRIES = 200
MAX_SCANNED_ENTRIES = 1000
MAX_BROWSE_SESSIONS = 8
MAX_REFS_PER_BROWSE = 1200
MAX_CURSORS_PER_BROWSE = 32
BROWSE_TTL_SECONDS = 5 * 60
# How many folders one open folder chooser may make. A person makes one or
# two; the limit is for a platform at fault, which could otherwise fill a
# disk with them through the one request that changes anything on it.
MAX_FOLDERS_MADE_PER_BROWSE = 20

# Sentences the folder chooser shows as they are (folder_names has the ones
# for a name).
CANNOT_MAKE_FOLDERS_HERE = "This account can't make folders here."
FOLDER_CANNOT_BE_OPENED = "This folder can't be opened any more. Go back and choose another one."
COULD_NOT_MAKE_FOLDER = "The folder could not be made here."
TOO_MANY_FOLDERS_MADE = (
    "Too many folders were made from this window. Close it and open it again to make more."
)

# How a folder on the way to another is opened: to pass through it, with no
# need to read it, where the system has such a way (Linux; macOS from 12).
_TO_PASS_THROUGH = getattr(os, "O_PATH", 0) or getattr(os, "O_SEARCH", 0) or os.O_RDONLY
# macOS: the system itself refuses a link in any part of a path it opens.
_NO_LINK_IN_ANY_PART = getattr(os, "O_NOFOLLOW_ANY", 0)

# Windows' own folders, left out of a listing of a drive's top folder
# (`C:\\`), which is where they are the system's. Further down, a folder of
# one of these names is the person's: `windows` in a Flutter project, a
# folder called Recovery or ProgramData. Left out at every depth, those
# couldn't be opened or chosen.
_WINDOWS_SPECIAL_AT_A_DRIVE_TOP = frozenset(
    {
        "documents and settings",
        "program files",
        "program files (x86)",
        "programdata",
        "recovery",
        "windows",
    }
)
# The two the system keeps on every volume, and so wherever a volume's top
# folder is, one mounted in a folder included: the recycle bin, and the
# volume's restore points and indexes. Left out everywhere.
_WINDOWS_SPECIAL_ANYWHERE = frozenset({"$recycle.bin", "system volume information"})


class DirectoryBrowseError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DirectoryReference:
    directory_ref: str
    name: str
    path: str
    # Whether the computer's own file manager leaves the folder out until
    # asked to show hidden ones. A root never is, nor the folder listed.
    hidden: bool = False


@dataclass(frozen=True)
class DirectoryListing:
    browse_id: str
    current: DirectoryReference | None
    parent_ref: str | None
    entries: tuple[DirectoryReference, ...]
    next_cursor: str | None
    truncated: bool
    expires_at: float
    # Among the roots, the person's home folder: where a folder chooser
    # starts. None in a listing of a folder, and where the home folder is
    # not among the roots.
    home_ref: str | None = None


@dataclass
class _ReferenceTarget:
    path: Path
    parent_ref: str | None


@dataclass(frozen=True)
class _PageCursor:
    directory_ref: str
    offset: int


@dataclass
class _BrowseSession:
    expires_at: float
    refs: dict[str, _ReferenceTarget] = field(default_factory=dict)
    # The ref already minted for each (path, parent_ref), so listing a
    # directory again reuses its children's refs instead of spending the
    # MAX_REFS_PER_BROWSE budget on duplicates. Keyed by the path's text: a
    # Windows path compares without case, but a folder can hold both `Foo`
    # and `foo` (case-sensitive folders, as WSL uses).
    ref_by_target: dict[tuple[str, str | None], str] = field(default_factory=dict)
    cursors: OrderedDict[str, _PageCursor] = field(default_factory=OrderedDict)
    folders_made: int = 0


class DirectoryBrowser:
    """Expose directories through short-lived opaque references.

    The platform never supplies a host path. Initial listing returns a virtual
    set of safe roots; every subsequent navigation and selection must use a
    reference minted on this process and control connection.

    So the path jail's refusal of a path by its name has nothing to apply to
    here: every path looked at is one this browser listed itself, under a
    root it found.
    """

    def __init__(
        self,
        *,
        platform_name: str | None = None,
        home: Path | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.platform_name = platform_name or platform_info.detect_platform()
        self.home = home or Path.home()
        self._now = now
        self._sessions: OrderedDict[str, _BrowseSession] = OrderedDict()

    def reset(self) -> None:
        """Invalidate every reference, including on a control-WS reconnect."""
        self._sessions.clear()

    def fresh(self) -> DirectoryBrowser:
        """A browser like this one with no browse under way: what takes
        this one's place when a look it started is given up on. That look
        may still be in here, in its thread, so this one isn't entered
        again."""
        return DirectoryBrowser(platform_name=self.platform_name, home=self.home, now=self._now)

    def path_for(self, browse_id: str | None, directory_ref: str | None) -> Path | None:
        """The folder a reference stands for, as it was listed, with no
        look at the disk; None for no reference, or one that isn't known."""
        if browse_id is None or directory_ref is None:
            return None
        session = self._sessions.get(browse_id)
        target = session.refs.get(directory_ref) if session is not None else None
        return target.path if target is not None else None

    def list_directories(
        self,
        browse_id: str | None,
        directory_ref: str | None,
        cursor: str | None = None,
    ) -> DirectoryListing:
        if (browse_id is None) != (directory_ref is None):
            raise DirectoryBrowseError(
                "DIRECTORY_REFERENCE_INVALID",
                "browse_id and directory_ref must both be null or both be set",
            )
        if cursor is not None and browse_id is None:
            raise DirectoryBrowseError(
                "DIRECTORY_REFERENCE_INVALID",
                "A page cursor requires a directory reference",
            )
        self._evict_expired()
        if browse_id is None:
            return self._start()
        assert directory_ref is not None
        session = self._get_session(browse_id)
        target = session.refs.get(directory_ref)
        if target is None:
            raise DirectoryBrowseError(
                "DIRECTORY_REFERENCE_INVALID",
                "The directory reference is invalid or expired",
            )
        offset = 0
        if cursor is not None:
            page = session.cursors.get(cursor)
            if page is None or page.directory_ref != directory_ref:
                raise DirectoryBrowseError(
                    "DIRECTORY_REFERENCE_INVALID",
                    "The directory page cursor is invalid or expired",
                )
            offset = page.offset
            session.cursors.move_to_end(cursor)
        current_path = self._canonical_accessible_directory(target.path)
        current = DirectoryReference(
            directory_ref=directory_ref,
            name=self._display_name(current_path),
            path=str(current_path),
        )
        entries, truncated, next_offset = self._list_children(
            session,
            current_path,
            directory_ref,
            offset,
        )
        next_cursor = (
            self._add_cursor(session, directory_ref, next_offset)
            if next_offset is not None
            else None
        )
        self._sessions.move_to_end(browse_id)
        return DirectoryListing(
            browse_id=browse_id,
            current=current,
            parent_ref=target.parent_ref,
            entries=tuple(entries),
            next_cursor=next_cursor,
            truncated=truncated,
            expires_at=session.expires_at,
        )

    def create_directory(self, browse_id: str, directory_ref: str, name: str) -> DirectoryReference:
        """Make one new folder, `name`, in the folder a reference stands for,
        and answer with the new folder's own entry, which the same browse can
        open and choose.

        The only thing this browser changes on a disk, so it is held to this:

        - Where: in a folder this browser listed itself, named by its
          reference. Nothing the caller sends is a path, and the computer's
          top level, which has no reference, can't be asked for. The folder
          is looked at again first: still there, still at the path it was
          listed at with no link put in place of it or of a folder above
          it, and one the account can write to. Then no link is followed on
          the way to it at the moment of making either (_make_one_folder,
          which says what is left of that on Windows).
        - What: exactly one folder, one level down, of one name. A name with
          a separator in it, `.` or `..` is refused before the disk is
          touched (folder_names), so nothing is made anywhere else, and no
          folder on the way is made for it.
        - Nothing is overwritten or taken over: a name already there, as a
          folder, a file or a link, is refused, and whatever the link points
          at is left alone.
        - How many: MAX_FOLDERS_MADE_PER_BROWSE in one browse.

        A folder that was made is answered as made, whatever happens next:
        the look at it afterwards only finds its real place, and where that
        look fails the folder is answered by the path it was made at.
        """
        self._evict_expired()
        session = self._get_session(browse_id)
        target = session.refs.get(directory_ref)
        if target is None:
            raise DirectoryBrowseError(
                "DIRECTORY_REFERENCE_INVALID",
                "The directory reference is invalid or expired",
            )
        name = folder_names.tidied(name)
        refused = folder_names.refusal(name, self.platform_name)
        if refused is not None:
            raise DirectoryBrowseError("DIRECTORY_NAME_INVALID", refused)
        if (
            session.folders_made >= MAX_FOLDERS_MADE_PER_BROWSE
            or len(session.refs) >= MAX_REFS_PER_BROWSE
        ):
            raise DirectoryBrowseError("DIRECTORY_CREATE_LIMIT", TOO_MANY_FOLDERS_MADE)
        try:
            parent = self._canonical_accessible_directory(target.path)
        except DirectoryBrowseError as exc:
            # Gone, or a link put in its place, since it was listed.
            raise DirectoryBrowseError(exc.code, FOLDER_CANNOT_BE_OPENED) from exc
        if not _same_place(parent, target.path):
            # A link put in place of a folder above it: the path it was
            # listed at now leads somewhere else.
            raise DirectoryBrowseError("DIRECTORY_UNAVAILABLE", FOLDER_CANNOT_BE_OPENED)
        if not fsops.can_write_folder(parent):
            raise DirectoryBrowseError("DIRECTORY_UNAVAILABLE", CANNOT_MAKE_FOLDERS_HERE)
        _make_one_folder(parent, name)
        session.folders_made += 1
        made = parent / name
        try:
            made = self._canonical_accessible_directory(made)
        except DirectoryBrowseError:
            # Made all the same. Its reference is looked at again when it
            # is opened or chosen, like any other.
            pass
        self._sessions.move_to_end(browse_id)
        return DirectoryReference(
            directory_ref=self._add_ref(session, made, parent_ref=directory_ref),
            name=self._display_name(made),
            path=str(made),
            # A folder just made has no hidden attribute or flag: only its
            # name can hide it, where a name does.
            hidden=self.platform_name != "windows" and name.startswith("."),
        )

    def resolve(self, browse_id: str, directory_ref: str) -> Path:
        """The folder a reference stands for, as one to share with a chat:
        the person has to be able to write to it, not only open it."""
        self._evict_expired()
        session = self._get_session(browse_id)
        target = session.refs.get(directory_ref)
        if target is None:
            raise DirectoryBrowseError(
                "DIRECTORY_REFERENCE_INVALID",
                "The directory reference is invalid or expired",
            )
        return self._canonical_accessible_directory(target.path, to_share=True)

    def resolve_and_consume(self, browse_id: str, directory_ref: str) -> Path:
        """Resolve one selected reference and invalidate its whole browse session."""
        resolved = self.resolve(browse_id, directory_ref)
        self.consume(browse_id)
        return resolved

    def consume(self, browse_id: str) -> None:
        self._sessions.pop(browse_id, None)

    def _start(self) -> DirectoryListing:
        while len(self._sessions) >= MAX_BROWSE_SESSIONS:
            self._sessions.popitem(last=False)
        browse_id = secrets.token_urlsafe(24)
        session = _BrowseSession(expires_at=self._now() + BROWSE_TTL_SECONDS)
        entries: list[DirectoryReference] = []
        home = Path(os.path.realpath(self.home))
        home_ref: str | None = None
        for root in self._discover_roots():
            ref = self._add_ref(session, root, parent_ref=None)
            if root == home:
                home_ref = ref
            entries.append(
                DirectoryReference(
                    directory_ref=ref,
                    name=self._display_name(root),
                    path=str(root),
                )
            )
        self._sessions[browse_id] = session
        return DirectoryListing(
            browse_id=browse_id,
            current=None,
            parent_ref=None,
            entries=tuple(entries),
            next_cursor=None,
            truncated=False,
            expires_at=session.expires_at,
            home_ref=home_ref,
        )

    def _get_session(self, browse_id: str) -> _BrowseSession:
        session = self._sessions.get(browse_id)
        if session is None or session.expires_at <= self._now():
            self._sessions.pop(browse_id, None)
            raise DirectoryBrowseError(
                "DIRECTORY_REFERENCE_INVALID",
                "The directory reference is invalid or expired",
            )
        return session

    def _evict_expired(self) -> None:
        now = self._now()
        expired = [key for key, session in self._sessions.items() if session.expires_at <= now]
        for key in expired:
            self._sessions.pop(key, None)

    def _list_children(
        self,
        session: _BrowseSession,
        current: Path,
        current_ref: str,
        offset: int,
    ) -> tuple[list[DirectoryReference], bool, int | None]:
        candidates: list[tuple[Path, bool]] = []
        scanned = 0
        hard_truncated = False
        at_drive_top = self.platform_name == "windows" and _is_drive_top(current)
        try:
            with os.scandir(current) as iterator:
                for entry in iterator:
                    scanned += 1
                    if scanned > MAX_SCANNED_ENTRIES:
                        hard_truncated = True
                        break
                    if not self._safe_directory_entry(entry, at_drive_top=at_drive_top):
                        continue
                    try:
                        child = self._canonical_accessible_directory(Path(entry.path))
                    except DirectoryBrowseError:
                        continue
                    candidates.append((child, self._hidden(entry)))
        except OSError as exc:
            raise DirectoryBrowseError(
                "DIRECTORY_UNAVAILABLE",
                "The selected directory is not accessible",
            ) from exc
        candidates.sort(key=lambda found: self._display_name(found[0]).casefold())
        page = candidates[offset : offset + MAX_DIRECTORY_ENTRIES]
        next_offset = (
            offset + MAX_DIRECTORY_ENTRIES
            if len(candidates) > offset + MAX_DIRECTORY_ENTRIES
            else None
        )
        entries: list[DirectoryReference] = []
        for child, hidden in page:
            known = (str(child), current_ref) in session.ref_by_target
            if not known and len(session.refs) >= MAX_REFS_PER_BROWSE:
                hard_truncated = True
                next_offset = None
                break
            ref = self._add_ref(session, child, parent_ref=current_ref)
            entries.append(
                DirectoryReference(
                    directory_ref=ref,
                    name=self._display_name(child),
                    path=str(child),
                    hidden=hidden,
                )
            )
        return entries, hard_truncated, next_offset

    @staticmethod
    def _add_cursor(
        session: _BrowseSession,
        directory_ref: str,
        offset: int,
    ) -> str:
        for token, page in session.cursors.items():
            if page.directory_ref == directory_ref and page.offset == offset:
                session.cursors.move_to_end(token)
                return token
        while len(session.cursors) >= MAX_CURSORS_PER_BROWSE:
            session.cursors.popitem(last=False)
        token = secrets.token_urlsafe(24)
        session.cursors[token] = _PageCursor(
            directory_ref=directory_ref,
            offset=offset,
        )
        return token

    def _safe_directory_entry(self, entry: os.DirEntry[str], *, at_drive_top: bool) -> bool:
        try:
            if (
                entry.is_symlink()
                or _is_reparse_point(Path(entry.path))
                or not entry.is_dir(follow_symlinks=False)
            ):
                return False
        except OSError:
            return False
        if self.platform_name == "windows":
            name = entry.name.casefold()
            if name in _WINDOWS_SPECIAL_ANYWHERE:
                return False
            if at_drive_top and name in _WINDOWS_SPECIAL_AT_A_DRIVE_TOP:
                return False
        return _valid_wire_name(entry.name)

    def _hidden(self, entry: os.DirEntry[str]) -> bool:
        """Whether this system's own file manager hides the folder until it
        is asked to show hidden ones: on Windows the hidden attribute, which
        is what Explorer goes by (a name that begins with a dot is an
        ordinary name there); everywhere else a name that begins with a dot,
        and on macOS also the `hidden` flag Finder goes by, which `~/Library`
        carries. It is said of the folder alone: one inside a hidden folder
        is not hidden for that.

        The mark is read from the scan's own entry, with no further look at
        the folder. On Windows the scan already holds each folder's
        attributes, so a listing of a thousand folders on a share asks the
        share nothing more for them; on macOS the entry reads the folder's
        status once."""
        if self.platform_name == "windows":
            return _entry_has(entry, "st_file_attributes", stat.FILE_ATTRIBUTE_HIDDEN)
        if entry.name.startswith("."):
            return True
        return self.platform_name == "darwin" and _entry_has(entry, "st_flags", stat.UF_HIDDEN)

    def _canonical_accessible_directory(self, path: Path, *, to_share: bool = False) -> Path:
        """`path` as a folder the person can open: not a link, and one their
        account can read and search (fsops.can_open_folder). That is what
        listing it and opening it take.

        With `to_share`, also one they can write to (fsops.can_write_folder):
        what choosing it for a chat takes, since every file operation in it
        would fail otherwise. Asked of every folder on the way too, as it
        was, a writable folder under a read-only one couldn't be reached,
        and a removable disk whose top folder is root's (ext4 and xfs, as
        udisks mounts them) wasn't among the roots at all."""
        try:
            if path.is_symlink() or _is_reparse_point(path):
                raise DirectoryBrowseError(
                    "DIRECTORY_UNAVAILABLE",
                    "Symbolic links and reparse points cannot be browsed",
                )
            resolved = Path(os.path.realpath(path, strict=True))
            if not resolved.is_dir() or not fsops.can_open_folder(resolved):
                raise DirectoryBrowseError(
                    "DIRECTORY_UNAVAILABLE",
                    "The selected directory is not accessible",
                )
            if to_share and not fsops.can_write_folder(resolved):
                raise DirectoryBrowseError(
                    "DIRECTORY_UNAVAILABLE",
                    "This folder can be opened but not shared with a chat: this account "
                    "can't write to it. Choose a folder it can write to.",
                )
            return resolved
        except DirectoryBrowseError:
            raise
        except (OSError, RuntimeError) as exc:
            raise DirectoryBrowseError(
                "DIRECTORY_UNAVAILABLE",
                "The selected directory is not accessible",
            ) from exc

    def _discover_roots(self) -> tuple[Path, ...]:
        # The home folder by its real place. Where it is itself a link
        # (`/home/u -> /data/u`), the refusal of links below, which is for
        # the links a folder holds, dropped it from the roots altogether.
        raw_roots = [Path(os.path.realpath(self.home))]
        if self.platform_name == "darwin":
            raw_roots.extend(self._children_of(Path("/Volumes")))
        elif self.platform_name == "windows":
            raw_roots.extend(_windows_drive_roots())
        elif self.platform_name == "wsl2":
            raw_roots.extend(self._wsl_drive_roots())
            raw_roots.extend(self._linux_user_mounts())
        elif self.platform_name == "linux":
            raw_roots.extend(self._linux_user_mounts())
        roots: list[Path] = []
        seen: set[str] = set()
        for raw in raw_roots:
            try:
                root = self._canonical_accessible_directory(raw)
            except DirectoryBrowseError:
                continue
            normalized = os.path.normcase(str(root))
            if normalized in seen or self._special_root(root):
                continue
            seen.add(normalized)
            roots.append(root)
            if len(roots) >= MAX_DIRECTORY_ENTRIES:
                break
        return tuple(roots)

    def _linux_user_mounts(self) -> list[Path]:
        """The person's removable disks: what is mounted in the folder
        udisks keeps for their account, `/media/<login name>` or
        `/run/media/<login name>` as the distribution has it.

        By the login name first. The home folder's name was used alone,
        and the two differ for a home like `/home/kris@corp` and where HOME
        is overridden: no disk showed then. It is still looked under, where
        it is another name."""
        names = dict.fromkeys(name for name in (_login_name(), self.home.name) if name)
        return [
            child
            for name in names
            for parent in (Path("/media") / name, Path("/run/media") / name)
            for child in self._children_of(parent)
        ]

    def _wsl_drive_roots(self) -> list[Path]:
        return [
            path for path in self._children_of(Path("/mnt")) if re.fullmatch(r"[A-Za-z]", path.name)
        ]

    @staticmethod
    def _children_of(parent: Path) -> list[Path]:
        children: list[Path] = []
        try:
            with os.scandir(parent) as iterator:
                for scanned, entry in enumerate(iterator, start=1):
                    if scanned > MAX_SCANNED_ENTRIES or len(children) >= MAX_DIRECTORY_ENTRIES:
                        break
                    try:
                        if (
                            entry.is_symlink()
                            or _is_reparse_point(Path(entry.path))
                            or not entry.is_dir(follow_symlinks=False)
                            or not _valid_wire_name(entry.name)
                        ):
                            continue
                    except OSError:
                        continue
                    children.append(Path(entry.path))
            return children
        except OSError:
            return []

    def _special_root(self, path: Path) -> bool:
        if self.platform_name in {"linux", "wsl2"}:
            return path in {Path("/dev"), Path("/proc"), Path("/sys"), Path("/run")}
        if self.platform_name == "darwin":
            return path in {Path("/System"), Path("/private")}
        return False

    @staticmethod
    def _add_ref(session: _BrowseSession, path: Path, parent_ref: str | None) -> str:
        """The ref for `path` under `parent_ref`: the one this browse already
        minted, or a new one."""
        key = (str(path), parent_ref)
        existing = session.ref_by_target.get(key)
        if existing is not None:
            return existing
        ref = secrets.token_urlsafe(24)
        session.refs[ref] = _ReferenceTarget(path=path, parent_ref=parent_ref)
        session.ref_by_target[key] = ref
        return ref

    @staticmethod
    def _display_name(path: Path) -> str:
        return path.name or str(path)


def _login_name() -> str | None:
    """The account's login name, from the user database. None where it has
    no entry for the account, or the OS has no such database."""
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError, AttributeError):
        return None


def _make_one_folder(parent: Path, name: str) -> None:
    """`name` in `parent`, as one new folder and nothing else: no folder on
    the way to it, and never one that was there (os.mkdir fails for a name
    that is taken, a link's included, and does not follow the link).

    On macOS and Linux no link is followed on the way to it. `parent` is
    opened with every part of its path refused if it is a link, and the
    folder is made in that opened folder: a link put in place of `parent`
    or of any folder above it, even in the instant after it was last looked
    at, makes nothing where the link points.

    Windows has no way to make a folder in an opened folder, so there the
    folder is made by its path. `parent` was found, a moment before, to be
    at the path it was listed at with no link or junction in any part
    (create_directory). What is left: a program already running on that
    computer, which can write to a folder above `parent`, could put a
    junction in a part of the path in that moment, and the empty folder
    would be made where the junction points if the account can write
    there. The answer then names the folder's real place, and so does the
    audit log."""
    try:
        if os.mkdir in os.supports_dir_fd:
            folder = _open_with_no_link_on_the_way(parent)
            try:
                os.mkdir(name, dir_fd=folder)
            finally:
                os.close(folder)
        else:
            os.mkdir(parent / name)
    except FileExistsError as exc:
        raise DirectoryBrowseError("DIRECTORY_EXISTS", _taken(parent / name, name)) from exc
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG or getattr(exc, "winerror", None) == 206:
            raise DirectoryBrowseError("DIRECTORY_NAME_INVALID", folder_names.TOO_LONG) from exc
        raise DirectoryBrowseError("DIRECTORY_UNAVAILABLE", COULD_NOT_MAKE_FOLDER) from exc


def _open_with_no_link_on_the_way(folder: Path) -> int:
    """`folder`, opened for a folder to be made in it, with a link refused
    in every part of its path. The caller closes it.

    macOS refuses one itself (O_NOFOLLOW_ANY). Elsewhere each part is opened
    in turn inside the one before it, from the top of the disk, and none of
    them through a link."""
    if _NO_LINK_IN_ANY_PART:
        return os.open(folder, os.O_RDONLY | os.O_DIRECTORY | _NO_LINK_IN_ANY_PART)
    how = _TO_PASS_THROUGH | os.O_DIRECTORY | os.O_NOFOLLOW
    at = os.open(folder.anchor, how)
    try:
        for part in folder.parts[1:]:
            below = os.open(part, how, dir_fd=at)
            os.close(at)
            at = below
    except BaseException:
        os.close(at)
        raise
    return at


def _same_place(found: Path, listed: Path) -> bool:
    """Whether a folder, looked at again, is still at the path it was listed
    at: the look resolves every link and junction on the way, so a path that
    comes back different has one in it now."""
    return os.path.normcase(str(found)) == os.path.normcase(str(listed))


def _taken(path: Path, name: str) -> str:
    """The sentence for a name that is taken, by what holds it. A link is
    called neither a folder nor a file, whatever it points at or whether
    that is there."""
    if os.path.islink(path) or _is_reparse_point(path):
        what = "Something"
    elif os.path.isdir(path):
        what = "A folder"
    elif os.path.isfile(path):
        what = "A file"
    else:
        what = "Something"
    return f"{what} named “{name}” is already here."


def _entry_has(entry: os.DirEntry[str], field: str, bit: int) -> bool:
    """Whether a scanned folder itself (never what a link points at) has
    `bit` set in a field of its status that only some systems have. False
    where the system has no such field, or the status can't be read: the
    folder is then shown like any other."""
    try:
        return bool(getattr(entry.stat(follow_symlinks=False), field, 0) & bit)
    except OSError:
        return False


def _is_drive_top(path: PurePath) -> bool:
    """Whether `path` is a volume's top folder: `C:\\`, or a share's
    (`\\\\server\\share\\`). It is its own parent."""
    return path.parent == path


def _valid_wire_name(name: str) -> bool:
    """Whether a folder's name goes into a listing: one that JSON can carry
    and that shows as what it is. A name with a control, a bidi control or a
    zero-width character in it is left out, since it could read as another
    folder's; a joiner or non-joiner where its script uses one (a Persian
    word, an emoji sequence) is part of the name (hidden_characters)."""
    if not name or has_hidden_character(name):
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_reparse_point(path: Path) -> bool:
    """Detect Windows junctions/reparse points, including on Python 3.11."""
    native = getattr(os.path, "isjunction", None)
    if native is not None:
        try:
            if native(path):
                return True
        except OSError:
            return True
    if os.name != "nt":
        return False
    try:
        info = os.lstat(path)
    except OSError:
        return True
    file_attribute_reparse_point = 0x0400
    if not getattr(info, "st_file_attributes", 0) & file_attribute_reparse_point:
        return False
    return _reparse_tag_redirects(getattr(info, "st_reparse_tag", 0))


def _reparse_tag_redirects(tag: int) -> bool:
    """Whether a reparse point sends the path somewhere else. Symlinks and
    junctions carry the name-surrogate bit; OneDrive's cloud placeholders and
    other storage tags don't, and stay browsable."""
    name_surrogate = 0x20000000
    return bool(tag & name_surrogate)


def _windows_drive_roots() -> list[Path]:
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        mask = int(kernel32.GetLogicalDrives())
        roots: list[Path] = []
        for index in range(26):
            if not mask & (1 << index):
                continue
            root = f"{chr(ord('A') + index)}:\\"
            drive_type = int(kernel32.GetDriveTypeW(root))
            if drive_type in {2, 3}:
                roots.append(Path(root))
        return roots
    except (AttributeError, OSError, TypeError, ValueError):
        return []


__all__ = [
    "BROWSE_TTL_SECONDS",
    "CANNOT_MAKE_FOLDERS_HERE",
    "FOLDER_CANNOT_BE_OPENED",
    "COULD_NOT_MAKE_FOLDER",
    "DirectoryBrowseError",
    "DirectoryBrowser",
    "DirectoryListing",
    "DirectoryReference",
    "MAX_BROWSE_SESSIONS",
    "MAX_DIRECTORY_ENTRIES",
    "MAX_FOLDERS_MADE_PER_BROWSE",
    "MAX_REFS_PER_BROWSE",
    "MAX_SCANNED_ENTRIES",
    "TOO_MANY_FOLDERS_MADE",
]
