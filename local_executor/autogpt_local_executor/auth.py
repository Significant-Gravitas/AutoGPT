"""
OAuth authentication for the shim.

Uses AutoGPT's existing OAuth 2.0 provider with:
- Authorization Code + PKCE flow
- Localhost callback server on port 41899
- Token storage in OS keychain via the `keyring` library
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import errno
import hashlib
import io
import json
import logging
import os
import secrets
import selectors
import socket
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import IO, Any

import httpx
import keyring

from . import keychain, sign_in_pages
from .audit import _fallback_path
from .config import ShimConfig, _canonical_endpoint
from .keychain import EARLIER_SERVICE
from .keychain import SERVICE as KEYCHAIN_SERVICE

logger = logging.getLogger(__name__)

# How long a read that finds no sign-in under the name people read waits
# for the stored sign-in's turn, to move one an earlier version kept
# (KeychainTokenStore._carried_over). Past it the earlier one is read where
# it is, and moved by a later read.
CARRY_OVER_TURN_SECONDS = 5.0
# How long a start's own look at the sign-in stands in for the read its
# first connection makes, counted from when the start's reads of the
# keychain are done (KeychainTokenStore.look_for_a_start).
START_LOOK_SECONDS = 30.0
# How long a token exchange, or a sign-out's revocations, may take in all.
# The stored sign-in's turn (KeychainTokenStore.turn) is held across them, so
# an endpoint that took a request and then went quiet would otherwise hold
# every other process's sign-in, sign-out and refresh for as long.
EXCHANGE_SECONDS = 30.0
# How long a sign-in, a sign-out or a refresh waits for the stored sign-in's
# turn: longer than a refresh or a sign-out holds it, so one that waits
# behind another goes on when that one is done.
TURN_WAIT_SECONDS = 60.0
# How often a wait for the turn tries again.
_TURN_POLL_SECONDS = 0.05
# How long `autogpt-shim auth` waits for the browser to come back.
CALLBACK_TIMEOUT_SECONDS = 300.0
# The redirect ports the OAuth app registers (41899-41910).
CALLBACK_FIRST_PORT = 41899
CALLBACK_LAST_PORT = 41910
# How long the callback server waits for one connection's request. It takes
# one connection at a time, so without this a connection that never sends
# (a browser preconnect, say) would hold off the real redirect.
CALLBACK_READ_TIMEOUT_SECONDS = 10.0
# How long one request may take to arrive in full. The timeout above bounds
# each read, so a client sending a byte every few seconds would otherwise
# hold the server, and keep the sign-in waiting past its deadline.
CALLBACK_REQUEST_SECONDS = 20.0


class _DeadlineReader(io.RawIOBase):
    """A socket's incoming bytes, read with a deadline for all of them: each
    read waits at most `per_read` seconds and never past `total` seconds from
    the start, then raises TimeoutError, which http.server answers by
    dropping the connection."""

    def __init__(self, sock: socket.socket, *, per_read: float, total: float) -> None:
        super().__init__()
        self._sock = sock
        self._per_read = per_read
        self._deadline = time.monotonic() + total

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the request took too long to arrive")
        self._sock.settimeout(min(self._per_read, remaining))
        return self._sock.recv_into(buffer)


class _CallbackServer(HTTPServer):
    """The OAuth callback's server. On Windows it takes its port
    exclusively: there SO_REUSEADDR, which HTTPServer sets, binds a port
    another socket is already listening on, so the fallback to the next
    port never ran and the redirect could reach the other listener.
    Elsewhere SO_REUSEADDR stays; it only lets a new sign-in bind over the
    last one's closed connections.

    The redirect URI says `localhost`, which a browser may try as ::1 before
    127.0.0.1, so where the machine has IPv6 the server has a companion on
    ::1 and the same port, closed with it."""

    companion: _CallbackServer | None = None
    # Never SO_REUSEPORT, which Python 3.14's first betas had HTTPServer set:
    # another program of the same user could listen on the port too and take
    # the redirect.
    allow_reuse_port = False

    def server_bind(self) -> None:
        if sys.platform == "win32":
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def server_close(self) -> None:
        super().server_close()
        if self.companion is not None:
            self.companion.server_close()


class _CallbackServer6(_CallbackServer):
    address_family = socket.AF_INET6


# What binding ::1 fails with on a machine without IPv6 loopback.
_NO_IPV6_LOOPBACK = frozenset(
    {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT, getattr(errno, "EPROTONOSUPPORT", errno.EAFNOSUPPORT)}
)


class CredentialScopeError(ValueError):
    """Stored credentials cannot be used with the configured destinations."""


class OAuthDenied(ValueError):
    """The sign-in redirect came back with an error instead of a code. Its
    text is the provider's error and reason, kept to printable text: safe to
    show, unlike other failures, whose text can hold a token."""


class SignInTimedOut(ValueError):
    """Nobody finished the sign-in in the browser within the time the
    callback waits (CALLBACK_TIMEOUT_SECONDS)."""


class CallbackPortsBusy(RuntimeError):
    """Every port the sign-in may come back to on this computer is taken:
    `first` to `last`, the ones that were tried."""

    def __init__(self, first: int, last: int) -> None:
        super().__init__(f"Could not bind OAuth callback on ports {first}-{last}")
        self.first = first
        self.last = last


@dataclass(frozen=True)
class CredentialScope:
    backend_url: str
    authorize_url: str
    token_url: str
    revoke_url: str
    websocket_url: str
    client_id: str

    @classmethod
    def from_config(cls, config: ShimConfig) -> CredentialScope:
        return cls(
            backend_url=_canonical_endpoint(config._platform_base()),
            authorize_url=_canonical_endpoint(config.derived_oauth_url.rstrip("/") + "/authorize"),
            token_url=_canonical_endpoint(config.derived_oauth_token_url),
            revoke_url=_canonical_endpoint(config.derived_oauth_revoke_url),
            websocket_url=_canonical_endpoint(config.derived_ws_url.rstrip("/")),
            client_id=config.oauth_client_id,
        )

    def ensure_matches(self, config: ShimConfig) -> None:
        if self != self.from_config(config):
            raise CredentialScopeError(
                "OAuth configuration has changed. Restart and run `autogpt-shim auth` "
                "with the intended deployment configuration before connecting."
            )


@dataclass(frozen=True)
class KeptSignIn:
    """Where a deployment's sign-in is kept on this computer, and where
    AutoGPT is asked to end it: what ends the sign-in later with no
    configuration to load (end_kept_sign_in). The Windows app writes one
    down for each address it is started for, and its removal ends each
    (tray/hooks.py): the config file that named the address may be gone by
    then, or name another."""

    # The keychain's entry: its service and the name the record is under.
    service: str
    entry: str
    revoke_url: str
    client_id: str


@dataclass(frozen=True)
class RefreshedTokens:
    """The pair a refresh exchange returned, and the refresh token it used up."""

    used_refresh_token: str
    access_token: str
    refresh_token: str


class SignInBusyError(RuntimeError):
    """Another use of this deployment's stored sign-in, most likely another
    process's, kept its turn (KeychainTokenStore.turn) for as long as this
    one could wait. Its text is safe to show."""


class RefreshNotSentError(RuntimeError):
    """A refresh's caller said, at the last step before the request, that
    nothing is to be sent (OAuthFlow's `may_send`, refresh_token). Nothing
    was: the stored sign-in is as it was."""


class ExchangeTimeoutError(TimeoutError):
    """A token exchange, or a sign-out's revocations, took longer than
    EXCHANGE_SECONDS in all."""


_BUSY = (
    "Another AutoGPT Local PC process on this computer is still changing or refreshing "
    "this deployment's stored sign-in. Try again shortly; if this goes on, stop that "
    "process first."
)

# This process's own lock for each record's turn, by its lock file's name.
# The lock file alone doesn't serve inside one process everywhere: where
# flock is emulated with POSIX record locks (Linux on NFS), a process's second
# handle takes a lock its first one holds, and closing either lets go of both.
_process_turns: dict[str, threading.Lock] = {}
# The lock files this process has said it can't use, to say each once.
_unusable_lock_files: set[str] = set()
_process_turns_guard = threading.Lock()
# The records whose turn the running task holds. What it does inside one
# (revoke_tokens' clear_tokens, the refresh the daemon wraps in the turn) is
# part of that turn and doesn't wait for it again. A thread or a task it
# starts there gets a copy, as part of the same work.
_turns_held: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "stored_sign_in_turns_held", default=frozenset()
)


def _lock_file(record_key: str) -> Path:
    """Where a record's lock file is: `.<record key>.lock` beside the audit
    key's lock, in AUTOGPT_SHIM_FALLBACK_DIR (the person's own
    ~/.autogpt-local-executor unless it is set).

    Every process of the account that uses a record has to take the same
    file, so it can't sit by the audit log or the config file, which two
    processes for one deployment can each have their own of. It is named for
    the record, so deployments don't wait for one another. And it is the
    person's own, in their folder and created 0600: another account that
    could open it could hold it, and every sign-in and refresh would wait.
    AUTOGPT_SHIM_FALLBACK_DIR moves it with the audit key's lock, for a home
    without file locks."""
    return _fallback_path().with_name(f".{record_key}.lock")


def _lock_without_waiting(handle: IO[bytes]) -> bool:
    """Take an exclusive lock on an open lock file, the lock audit._file_lock
    takes, without waiting for it: False while another handle holds it, this
    process's or another's. Any other failure is raised: the file can't be
    locked at all."""
    if sys.platform == "win32":
        import msvcrt

        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            # EACCES while another handle holds the lock, as in _file_lock.
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
    else:
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def _unlock(handle: IO[bytes]) -> None:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_UN)


class _Turn:
    """One hold of a stored sign-in's turn: this process's lock for the
    record, and an exclusive lock on the record's lock file (_lock_file),
    which every process takes.

    take() tries for both, again and again until its deadline, and waits in
    no blocking call: a worker thread left in one would keep `asyncio.run`
    from returning, and with it the exit the shim's supervisor restarts it
    after. release() lets go, from any thread, and ends a take() under way.

    A lock file that can't be made or locked at all (a read-only folder, a
    filesystem without file locks) is said once and done without: the turn
    is then this process's alone, and between processes what is left is the
    refresh's own look at the keychain before it writes
    (KeychainTokenStore.store_refreshed)."""

    def __init__(self, record_key: str) -> None:
        self._path: Path | None
        try:
            self._path = _lock_file(record_key)
        except RuntimeError:
            # No home folder to keep it in (Path.home).
            self._path = None
        self._name = str(self._path) if self._path is not None else f".{record_key}.lock"
        with _process_turns_guard:
            self._in_process = _process_turns.setdefault(self._name, threading.Lock())
        # Guards _held against a release() during a take().
        self._state = threading.Lock()
        self._held = False
        self._over = threading.Event()
        self._handle: IO[bytes] | None = None
        self._file_locked = False
        self._without_file = False

    def take(self, wait: float) -> None:
        """Take the turn within `wait` seconds, else raise SignInBusyError."""
        deadline = time.monotonic() + wait
        taken = said = False
        try:
            while not self._try():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._over.is_set():
                    raise SignInBusyError(_BUSY)
                if not said:
                    said = True
                    logger.info(
                        "Waiting for another use of this deployment's stored sign-in to "
                        "finish: a sign-in, a sign-out or a token refresh, most likely in "
                        "another AutoGPT Local PC process."
                    )
                self._over.wait(min(_TURN_POLL_SECONDS, remaining))
            taken = True
        finally:
            if not taken:
                self._close_file()

    def release(self) -> None:
        """Let go of the turn, or give up on a take() still under way."""
        with self._state:
            self._over.set()
            held, self._held = self._held, False
        if held:
            self._close_file()
            self._in_process.release()

    def _try(self) -> bool:
        if not self._in_process.acquire(blocking=False):
            return False
        taken = False
        try:
            if self._lock_file_now():
                with self._state:
                    # Given up on meanwhile (release): not taken after all.
                    taken = self._held = not self._over.is_set()
        finally:
            if not taken:
                self._unlock_file()
                self._in_process.release()
        return taken

    def _lock_file_now(self) -> bool:
        """Lock the record's lock file without waiting: False while another
        handle holds it, True once it is locked or is done without."""
        if self._without_file:
            return True
        try:
            if self._handle is None:
                if self._path is None:
                    raise FileNotFoundError("no home folder to keep it in")
                self._path.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
                self._handle = os.fdopen(os.open(self._path, flags, 0o600), "a+b")
            self._file_locked = _lock_without_waiting(self._handle)
        except OSError as exc:
            self._do_without_the_file(exc)
            return True
        return self._file_locked

    def _do_without_the_file(self, exc: OSError) -> None:
        self._close_file()
        self._without_file = True
        with _process_turns_guard:
            said = self._name in _unusable_lock_files
            _unusable_lock_files.add(self._name)
        if not said:
            logger.warning(
                "The stored sign-in's lock file %s can't be used (%s). Going on without it: "
                "two AutoGPT Local PC processes for this deployment that refresh the sign-in "
                "at the same moment can end it. Run one process for the deployment, or set "
                "AUTOGPT_SHIM_FALLBACK_DIR to a folder that takes file locks.",
                self._name,
                exc,
            )

    def _unlock_file(self) -> None:
        if self._file_locked and self._handle is not None:
            self._file_locked = False
            with contextlib.suppress(OSError):
                _unlock(self._handle)

    def _close_file(self) -> None:
        self._unlock_file()
        handle, self._handle = self._handle, None
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.close()


async def _let_go(turn: _Turn) -> None:
    """Release `turn` in a worker thread, as it was taken (unlocking and
    closing its file is file work too), and to the end even if the caller is
    cancelled meanwhile."""
    await asyncio.shield(asyncio.to_thread(turn.release))


async def _to_its_end(change: Callable[[], None], then: Callable[[], None]) -> None:
    """Make a change to the keychain in a worker thread, call `then` once it
    has gone through, and return only when it is over, even if the caller is
    cancelled meanwhile: the cancellation is raised then, and a change that
    failed raises its own failure otherwise.

    For a caller that holds the record's turn (KeychainTokenStore.turn).
    Cancelling the wait for a worker thread doesn't stop the thread: a
    sign-in or a sign-out cancelled during its keychain call (Ctrl+C while
    the keychain asks the person) let go of the turn with the call still
    under way. Another process's sign-in then went ahead, and the call,
    landing after it, replaced or removed it. A refresh cancelled while its
    new pair was being written kept the turn for the store instead, whose
    next sign-out then went ahead of the write. The process couldn't have
    exited sooner in any case: asyncio.run waits for the thread."""
    loop = asyncio.get_running_loop()
    # Held only here, and waited for only through a shield, so nothing
    # cancels it: it is done when the thread is.
    doing = loop.run_in_executor(None, contextvars.copy_context().run, change)
    cancelled: asyncio.CancelledError | None = None
    while not doing.done():
        try:
            await asyncio.shield(doing)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            # The change's own failure, read below.
            break
    failure = doing.exception()
    if failure is None:
        then()
    if cancelled is not None:
        raise cancelled
    if failure is not None:
        raise failure


@contextlib.asynccontextmanager
async def _within_exchange_time() -> AsyncIterator[None]:
    """Give the block EXCHANGE_SECONDS in all, then ExchangeTimeoutError: the
    stored sign-in's turn is held while it runs."""
    limit = asyncio.timeout(EXCHANGE_SECONDS)
    try:
        async with limit:
            yield
    except TimeoutError:
        if limit.expired():
            raise ExchangeTimeoutError(
                f"The platform took longer than {EXCHANGE_SECONDS:g} s to answer."
            ) from None
        raise


class KeychainTokenStore:
    """
    Stores OAuth tokens in the OS keychain using the `keyring` library.

    Backends by platform:
        macOS   → Keychain Services
        Linux   → Secret Service (GNOME Keyring / KWallet)
        Windows → Windows Credential Manager

    Every shim process of the account shares a deployment's record: a second
    daemon, `autogpt-shim auth`, `autogpt-shim revoke`. What changes it takes
    the record's turn (turn), across processes.
    """

    # The clock a start's look is timed by (look_for_a_start).
    _clock = staticmethod(time.monotonic)

    def __init__(self, config: ShimConfig) -> None:
        self.scope = CredentialScope.from_config(config)
        identity = json.dumps(asdict(self.scope), sort_keys=True, separators=(",", ":"))
        self._record_key = "oauth_v1_" + hashlib.sha256(identity.encode()).hexdigest()
        # A refreshed pair not stored yet (OAuthFlow.refresh_token), kept for
        # every session of this process: they share the store.
        self.unsaved_refresh: RefreshedTokens | None = None
        # The turn kept with it (turn), so that no other process sends the
        # refresh token its exchange used up.
        self._kept_turn: _Turn | None = None
        # What a start read of the sign-in, and when the time it is good
        # for began (look_for_a_start, start_reads_done).
        self._start_look: tuple[dict[str, str], float] | None = None

    @contextlib.asynccontextmanager
    async def turn(self) -> AsyncIterator[None]:
        """Hold this record's turn while the block runs. One sign-in,
        sign-out or refresh at a time has the stored sign-in, in whatever
        process, from its first read to its last write: two refreshes at
        once would each send the same refresh token, which the platform
        takes for reuse, and a sign-in or sign-out could land between a
        refresh's look at the keychain and its write.

        The turn is this process's lock for the record and an exclusive lock
        on the record's lock file (_Turn, _lock_file). It is waited for at
        most TURN_WAIT_SECONDS, in a worker thread that tries again and
        again rather than block; past that, SignInBusyError, and the caller
        has changed nothing. What the running task does inside its own turn
        doesn't wait for it again.

        While a refreshed pair isn't stored yet (unsaved_refresh), the store
        keeps the turn when the block ends, and the next block goes on with
        it: the keychain still holds the refresh token that exchange used
        up, which another process would otherwise read and send. So until
        the pair is stored, or this process ends, another process's refresh
        fails as busy, and so do its sign-in and sign-out."""
        if self._record_key in _turns_held.get():
            yield
            return
        turn, self._kept_turn = self._kept_turn, None
        if turn is None:
            turn = _Turn(self._record_key)
            try:
                await asyncio.to_thread(turn.take, TURN_WAIT_SECONDS)
            except BaseException:
                # Cancelled while it waited, say: the wait ends, and a turn
                # it took just then is let go.
                await _let_go(turn)
                raise
        held = _turns_held.set(_turns_held.get() | {self._record_key})
        try:
            yield
        finally:
            _turns_held.reset(held)
            if self.unsaved_refresh is not None:
                self._kept_turn = turn
            else:
                await _let_go(turn)

    def kept(self) -> KeptSignIn:
        """Where this deployment's sign-in is kept and revoked, to be
        written down."""
        return KeptSignIn(
            service=KEYCHAIN_SERVICE,
            entry=self._record_key,
            revoke_url=self.scope.revoke_url,
            client_id=self.scope.client_id,
        )

    def signed_in(self) -> bool:
        """Whether a sign-in for this deployment is kept on this computer,
        read in the caller's own thread. A record that can't be verified
        is none: a new sign-in replaces it.

        Not a coroutine like the reads below, for `connect`, which reads
        it in a thread it can stop waiting for: a keychain that waits to
        be unlocked holds the read, and a thread of the event loop's is one
        the program's end waits for."""
        try:
            return self._read_record() is not None
        except CredentialScopeError:
            return False

    def look_for_a_start(self) -> bool:
        """Whether a sign-in for this deployment is kept, read once in the
        caller's own thread, for a daemon that is starting: with none it
        has nothing to connect with, and ends before it reads the audit
        log's key, which a start with no sign-in has no use for.

        What it read is handed to the next get_access_token, which is the
        read the daemon's first connection makes: the one item is then
        read once at a start and not twice. On macOS every read of an item
        another build wrote is asked about again unless the person chose
        Always Allow.

        Only for START_LOOK_SECONDS, counted from when the start has made
        its last read of the keychain (start_reads_done). The read of the
        audit log's key comes after this one, and on macOS a person may
        take any time over the question about it: counted from this read,
        that time used the look up, and the connection's own read was one
        more question. Past START_LOOK_SECONDS the connection reads for
        itself, as every later one does: a daemon that is paused before it
        connects does so much later, and by then another program may have
        signed this computer out. A sign-out another program makes while
        the look waits is not seen: AutoGPT then refuses the connection,
        and the start ends as one whose sign-in was not taken.

        A record that can't be read or verified raises as _read_record
        does, and nothing is kept."""
        self._start_look = None
        record = self._read_record()
        if record is not None:
            self._start_look = (record, self._clock())
        return record is not None

    def start_reads_done(self) -> None:
        """Count the time a start's look is good for from now: the start
        has made its last read of the keychain (look_for_a_start)."""
        if self._start_look is not None:
            self._start_look = (self._start_look[0], self._clock())

    async def get_access_token(self) -> str | None:
        look, self._start_look = self._start_look, None
        if look is not None and self._clock() - look[1] <= START_LOOK_SECONDS:
            return look[0]["access_token"]
        record = await asyncio.to_thread(self._read_record)
        return record["access_token"] if record is not None else None

    async def get_tokens(self) -> tuple[str | None, str | None]:
        """The access token and the refresh token, from one read of the
        keychain: for a sign-out, which sends both. Read one after the
        other they were two reads of one item, and on macOS two questions
        about an item another build wrote."""
        record = await asyncio.to_thread(self._read_record)
        if record is None:
            return None, None
        return record["access_token"], record["refresh_token"]

    async def store_tokens(self, access_token: str, refresh_token: str) -> None:
        """Persist one versioned, deployment-bound token pair atomically, in
        the record's turn (turn): a sign-in waits for a refresh or a
        sign-out under way in any process, and replaces a refreshed pair
        this store still keeps unsaved. The turn is held until the keychain
        call is over, even if the caller is cancelled meanwhile
        (_to_its_end)."""
        record = self._record(access_token, refresh_token)
        async with self.turn():
            # To its end, cancelled or not: the turn isn't let go under it.
            await _to_its_end(lambda: self._store(record), self._the_stored_sign_in_changed)

    def _store(self, record: str) -> None:
        """Store a new sign-in under the name people read, and take away
        one an earlier version kept under its own name: left there, an
        older version started again would find it and send its refresh
        token, which this sign-in's first refresh makes a used-up one."""
        keychain.write(keyring, KEYCHAIN_SERVICE, self._record_key, record)
        self._forget_the_earlier_one()

    def _forget_the_earlier_one(self) -> None:
        """Take away the sign-in an earlier version kept, after the one
        under the name people read was stored, and say so in the log where
        it is still there afterwards (keychain.forget). The stored one is
        the one read from now on, so nothing more fails for it here: a
        sign-out, which leaves nothing under the first name, is what must
        not leave this one (_delete_record)."""
        try:
            gone = keychain.forget(keyring, EARLIER_SERVICE, self._record_key)
        except Exception as exc:
            # Its kind and not its text, as for every keychain failure.
            why = type(exc).__name__
        else:
            if gone:
                return
            why = "it is still there"
        logger.warning("The sign-in an earlier version kept could not be removed (%s)", why)

    def _the_stored_sign_in_changed(self) -> None:
        """Forget what this store kept from before a change to the stored
        sign-in went through: a refreshed pair that waited to be stored,
        and what a start read (look_for_a_start), which the next
        get_access_token would otherwise hand on in the changed sign-in's
        place. Every write and delete of the record ends with it
        (_to_its_end), and a new one must too."""
        self.unsaved_refresh = None
        self._start_look = None

    async def store_refreshed(self, tokens: RefreshedTokens) -> bool:
        """Store a refreshed pair while the keychain still holds the refresh
        token its exchange used up, and say whether it did. Otherwise the
        keychain is left as it is: a sign-in stored since (`autogpt-shim
        auth`) is newer, and a record removed since (`autogpt-shim revoke`)
        signed this computer out.

        For a caller that holds the record's turn (turn), as
        OAuthFlow.refresh_token does: no other process's sign-in, sign-out
        or refresh then lands between this look at the keychain and the
        write. The look stays for where the lock file can't be used. The
        keychain can't compare and replace in one step, so there the read
        and the write run back to back in one thread, and a sign-in stored
        between those two calls is still replaced.

        Like a sign-in and a sign-out, it returns only when its keychain
        calls are over, even if the caller is cancelled meanwhile
        (_to_its_end): the caller's turn isn't left with the write still
        under way, for this store's next sign-out to go ahead of it. Once
        they are over the pair is no longer unsaved, stored or set aside,
        so a cancelled caller doesn't keep the turn for it."""
        record = self._record(tokens.access_token, tokens.refresh_token)
        stored: list[bool] = []

        def store_if_unchanged() -> None:
            current = self._read_record()
            if current is None or current["refresh_token"] != tokens.used_refresh_token:
                stored.append(False)
                return
            keychain.write(keyring, KEYCHAIN_SERVICE, self._record_key, record)
            stored.append(True)

        await _to_its_end(store_if_unchanged, self._the_stored_sign_in_changed)
        return stored[0]

    def _record(self, access_token: str, refresh_token: str) -> str:
        if not isinstance(access_token, str) or not access_token:
            raise CredentialScopeError("OAuth response did not contain a valid access token.")
        if not isinstance(refresh_token, str) or not refresh_token:
            raise CredentialScopeError("OAuth response did not contain a valid refresh token.")
        return json.dumps(
            {
                "version": 1,
                "scope": asdict(self.scope),
                "access_token": access_token,
                "refresh_token": refresh_token,
            },
            separators=(",", ":"),
        )

    async def clear_tokens(self) -> None:
        """Remove only this deployment's record, in the record's turn (turn),
        and with it a refreshed pair this store still keeps unsaved. The
        turn is held until the keychain call is over, even if the caller is
        cancelled meanwhile (_to_its_end)."""
        async with self.turn():
            await _to_its_end(self._delete_record, self._the_stored_sign_in_changed)

    def _delete_record(self) -> None:
        """Under both names: one an earlier version kept is this
        deployment's sign-in too, which a read would otherwise find again
        and carry over.

        Each of the two is tried, and where either is still there
        afterwards (keychain.forget) the sign-out fails, as it does where
        the keychain refuses a delete outright. Said to be done with the
        earlier one left, the sign-out was undone by the next read: the
        computer read as signed in, with a sign-in AutoGPT had ended."""
        gone = [
            keychain.forget(keyring, service, self._record_key)
            for service in (KEYCHAIN_SERVICE, EARLIER_SERVICE)
        ]
        if not all(gone):
            raise keyring.errors.PasswordDeleteError(
                "The stored sign-in could not be removed from the keychain"
            )

    async def get_refresh_token(self) -> str | None:
        record = await asyncio.to_thread(self._read_record)
        return record["refresh_token"] if record is not None else None

    def _read_record(self) -> dict[str, str] | None:
        stored = keyring.get_password(KEYCHAIN_SERVICE, self._record_key)
        if stored is None:
            stored = self._carried_over()
        if stored is None:
            return None
        try:
            record = json.loads(stored)
            if (
                not isinstance(record, dict)
                or record.get("version") != 1
                or record.get("scope") != asdict(self.scope)
                or not isinstance(record.get("access_token"), str)
                or not record["access_token"]
                or not isinstance(record.get("refresh_token"), str)
                or not record["refresh_token"]
            ):
                raise ValueError
        except (ValueError, TypeError):
            raise CredentialScopeError(
                "Stored credentials could not be verified for this deployment. "
                "Run `autogpt-shim auth` with the intended deployment configuration."
            ) from None
        return {"access_token": record["access_token"], "refresh_token": record["refresh_token"]}

    def _carried_over(self) -> str | None:
        """The sign-in a version before keychain.SERVICE kept under its own
        name, moved to the name people read, or None where there is none.
        For a read that found nothing under that name.

        Moved, and not copied: the platform replaces the refresh token at
        every refresh, so a copy left under the earlier name would hold a
        used-up one from the first refresh on, and an older version started
        again would send it, which the platform answers by ending the
        sign-in. With the earlier item gone that version finds no sign-in,
        and asks for one.

        In the record's turn, which an earlier version takes under the
        same name: one look at the earlier item and the write that follows
        it are one step for every process, so no refresh, sign-in or
        sign-out of another lands between them. That look is the only read
        of the earlier item: on macOS it is the one a person is asked
        about, and from the move on the item is this build's own. Where the
        turn is another's for longer than CARRY_OVER_TURN_SECONDS, the
        earlier item is read where it is and moved by a later read.

        So the turn is held while a person answers that question, and
        another process's sign-in, sign-out or refresh for this record
        waits meanwhile, and past TURN_WAIT_SECONDS says it is busy,
        having changed nothing. Reading the earlier item before the turn
        is taken would not spare that: what was read then could be gone or
        used up by the time the turn is had (an earlier version's sign-out
        or refresh, which nothing but the turn keeps out), so it would
        have to be read again inside the turn, and a second read is a
        second question for whoever chose Allow and not Always Allow,
        asked with the turn held all the same."""
        if self._record_key in _turns_held.get():
            return self._move_the_earlier_one()
        turn = _Turn(self._record_key)
        try:
            if not _took(turn, CARRY_OVER_TURN_SECONDS):
                return keyring.get_password(EARLIER_SERVICE, self._record_key)
            return self._move_the_earlier_one()
        finally:
            turn.release()

    def _move_the_earlier_one(self) -> str | None:
        """With the record's turn held: what is under the name people read
        by now, or else the earlier version's sign-in, moved there."""
        stored = keyring.get_password(KEYCHAIN_SERVICE, self._record_key)
        if stored is not None:
            # Another process moved it, or signed in, while this one waited.
            return stored
        earlier = keyring.get_password(EARLIER_SERVICE, self._record_key)
        if earlier is None:
            return None
        try:
            keychain.write(keyring, KEYCHAIN_SERVICE, self._record_key, earlier)
        except Exception as exc:
            # Read all the same: it is the sign-in, and a later read moves it.
            logger.warning(
                "The sign-in an earlier version kept could not be moved to the name this "
                "one keeps it under (%s). It is used where it is.",
                type(exc).__name__,
            )
            return earlier
        self._forget_the_earlier_one()
        return earlier


def _revocation(token: str, token_type_hint: str, client_id: str) -> dict[str, str]:
    """What AutoGPT is sent to revoke one token. The desktop shim is a
    public client, so it sends the well-known client id with an empty
    secret."""
    return {
        "token": token,
        "token_type_hint": token_type_hint,
        "client_id": client_id,
        "client_secret": "",
    }


# How long the end of a kept sign-in waits for the stored sign-in's turn
# before it goes on without it: AutoGPT is asked to end what is kept at
# once either way, and removal doesn't put that off for another process's
# refresh.
_END_TURN_SECONDS = 3.0
# The least time AutoGPT is given to answer about a sign-in, whatever is
# left of the time for all of them, counted from the moment it is asked:
# after the wait for the sign-in's turn and the read of the keychain,
# either of which can have used up what there was. With none left, an
# entry was deleted with AutoGPT never asked, and nothing was left on this
# computer to ask it with.
_ASK_SECONDS_AT_LEAST = 3.0


@dataclass(frozen=True)
class Ended:
    """What ending a kept sign-in came to (end_kept_sign_in)."""

    # "none" where no sign-in was kept there, "revoked" where AutoGPT took
    # the revocations, and "deleted" where only this computer's copy is
    # gone (AutoGPT goes on accepting that sign-in until it runs out).
    # Without the turn nothing is deleted: "revoked" then too, or "kept"
    # where AutoGPT did not take them. "kept" in the turn as well, where
    # AutoGPT did not take them and this computer's copy could not be
    # deleted either: never "deleted" of what is still there.
    said: str
    # Whether it was done in the stored sign-in's turn. Where not, another
    # process had the turn, between its look at the keychain and its
    # write: this computer's copy is still there, and what that process
    # stores will be. The keychain is looked at again, and the entry
    # deleted, once the turn is had (end_what_was_stored_since).
    in_turn: bool


def end_kept_sign_in(kept: KeptSignIn, *, seconds: float) -> Ended:
    """End the sign-in `kept` names, with no configuration loaded: read
    what the keychain holds for it, ask AutoGPT to revoke that within
    `seconds`, and delete the entry whether or not AutoGPT answered. For
    when the program is being removed: a sign-in left in the keychain
    would outlive it, with nothing on the computer to show or delete it.

    In the stored sign-in's turn where that is had within
    _END_TURN_SECONDS, so that a refresh under way in another process (an
    install the command made, for the same account) ends first, and the
    pair revoked is the one it stored. Where it is not had, AutoGPT is
    asked to end what is kept all the same, at once, and the answer says
    so (Ended.in_turn). The entry is then not deleted here. The process
    that has the turn is between its look at the keychain and its write,
    and the keychain can't compare and delete in one step: a pair it
    stored a moment before the delete went unread, and nobody asked
    AutoGPT to end it. Nothing is written to the keychain outside the
    turn. The entry goes at the look that follows, in the turn
    (end_what_was_stored_since).

    The tokens are sent to `kept.revoke_url` only where the stored sign-in
    itself names that address and that client. The entry binds a sign-in to
    the deployment it was made with, and a note of where to revoke that
    says otherwise is not followed: the entry is deleted, and nothing is
    sent."""
    give_up = time.monotonic() + max(seconds, 0.0)
    turn = _Turn(kept.entry)
    try:
        in_turn = _took(turn, min(max(seconds, 0.0), _END_TURN_SECONDS))
        return Ended(_end_what_is_kept(kept, give_up, in_turn=in_turn), in_turn)
    finally:
        turn.release()


def end_what_was_stored_since(kept: KeptSignIn, *, seconds: float) -> str | None:
    """Wait for the stored sign-in's turn, for `seconds` at most, and end
    what the keychain holds for `kept` by then, as end_kept_sign_in does:
    what that came to, or None where the turn was another process's for
    all of that time, and nothing more was looked at.

    For a sign-in that AutoGPT was asked to end without its turn, whose
    entry is still there. The process that had the turn was between its
    look at the keychain and its write (a refresh whose exchange was
    under way, a sign-in being stored), and may have stored another pair
    since, which nobody asked AutoGPT to end. Once the turn is had here,
    that write is over, and a refresh that waits behind this one stores
    nothing: the token it would use up is gone (store_refreshed)."""
    give_up = time.monotonic() + max(seconds, 0.0)
    turn = _Turn(kept.entry)
    try:
        if not _took(turn, max(seconds, 0.0)):
            return None
        return _end_what_is_kept(kept, give_up, in_turn=True)
    finally:
        turn.release()


def _took(turn: _Turn, wait: float) -> bool:
    """Take `turn` within `wait` seconds, and say whether it was had."""
    try:
        turn.take(wait)
    except SignInBusyError:
        return False
    return True


def _end_what_is_kept(kept: KeptSignIn, give_up: float, *, in_turn: bool) -> str:
    """Read what the keychain holds for `kept`, ask AutoGPT to revoke it
    until `give_up` (time.monotonic), and, in the stored sign-in's turn,
    delete the entry whether or not AutoGPT answered: "none", "revoked" or
    "deleted" (Ended.said).

    Without the turn (`in_turn` false) the entry is left where it is:
    "revoked" where AutoGPT took the revocations, and "kept" where it did
    not. It is deleted by the look that follows, in the turn
    (end_kept_sign_in says why).

    AutoGPT is asked before an entry goes, and at once where the turn is
    another program's: for _ASK_SECONDS_AT_LEAST where `give_up` is sooner
    than that, counted from once the keychain has been read.

    A sign-in is looked for under the name people read and under the one
    an earlier version kept it under (_names_of), whichever of the two was
    written down: it is moved from one to the other at its first read, and
    a note of it may be from before the move or after.

    An entry that is still there after its delete (keychain.forget) is
    said in the log, and as "kept" where AutoGPT did not take the
    revocations."""
    names = _names_of(kept.service)
    stored = None
    for service in names:
        try:
            stored = keyring.get_password(service, kept.entry)
        except Exception as exc:
            # Not readable (a keychain that is locked): there is nothing to
            # send, and in the turn the entry is still deleted where it can be.
            logger.warning("A kept sign-in could not be read: %s", type(exc).__name__)
            stored = ""
        if stored is not None:
            break
    if stored is None:
        return "none"
    give_up = max(give_up, time.monotonic() + _ASK_SECONDS_AT_LEAST)
    revoked = False
    gone = True
    try:
        revoked = _ask_to_revoke(kept, stored, give_up)
    finally:
        if in_turn:
            gone = all([keychain.forget(keyring, service, kept.entry) for service in names])
    if not gone:
        logger.warning("A kept sign-in could not be deleted from this computer's keychain")
    if not in_turn or not gone:
        return "revoked" if revoked else "kept"
    return "revoked" if revoked else "deleted"


def _names_of(service: str) -> tuple[str, ...]:
    """The keychain names a sign-in written down under `service` may be
    kept under: both of AutoGPT's for either of them, the one people read
    first, and any other name alone."""
    ours = (KEYCHAIN_SERVICE, EARLIER_SERVICE)
    return ours if service in ours else (service,)


def _ask_to_revoke(kept: KeptSignIn, stored: str, give_up: float) -> bool:
    """Ask AutoGPT to revoke the tokens `stored` holds, until `give_up`
    (time.monotonic): whether it took them all."""
    try:
        record = json.loads(stored)
        scope = record["scope"]
        its_own = (scope["revoke_url"], scope["client_id"]) == (kept.revoke_url, kept.client_id)
        tokens = [(record[hint], hint) for hint in ("access_token", "refresh_token")]
        if not all(isinstance(token, str) and token for token, _hint in tokens):
            raise ValueError
    except (ValueError, TypeError, KeyError):
        logger.warning("What the keychain holds is not a sign-in that can be revoked")
        return False
    if not its_own:
        logger.warning("The kept sign-in is for another address than was written down for it")
        return False
    left = give_up - time.monotonic()
    if left <= 0:
        logger.warning("No time left to ask AutoGPT to end a sign-in")
        return False
    took: list[str] = []

    def ask(token: str, hint: str) -> None:
        try:
            with httpx.Client(timeout=left) as client:
                answer = client.post(kept.revoke_url, json=_revocation(token, hint, kept.client_id))
                answer.raise_for_status()
        except Exception as exc:
            # Its kind and not its text, which can hold a token.
            logger.warning("AutoGPT was not asked to end a sign-in: %s", type(exc).__name__)
        else:
            took.append(hint)

    # Each of the two in a thread of its own, and neither waits for the
    # other: this computer's copy is deleted next, and a refresh token
    # that was not sent, because the access token's request had failed or
    # was still waiting for its answer, could never be sent again. AutoGPT
    # ends the access tokens of a refresh token it revokes, so that
    # request alone still ends the sign-in.
    #
    # And in threads that the wait is given up on: a timeout of the
    # client's is for each read, and an address that answers a byte at a
    # time would hold the removal for as long as it liked.
    asking = [
        threading.Thread(target=ask, args=one, name="ends-a-sign-in", daemon=True) for one in tokens
    ]
    for thread in asking:
        thread.start()
    for thread in asking:
        thread.join(max(give_up - time.monotonic(), 0.0))
    if any(thread.is_alive() for thread in asking):
        logger.warning("AutoGPT gave no answer in time when asked to end a sign-in")
    return len(took) == len(tokens)


# The longest reason from a denied sign-in the terminal shows.
_OAUTH_ERROR_CHARS = 300


def _oauth_error_text(params: dict[str, list[str]]) -> str:
    """A denied sign-in's error code and, when the redirect gives one, its
    reason ("Local PC isn't available for this account yet."), kept to
    printable text, since the terminal shows it."""
    error = params["error"][0]
    reason = (params.get("error_description") or [""])[0]
    text = f"{error}: {reason}" if reason else error
    return "".join(char for char in text if char.isprintable())[:_OAUTH_ERROR_CHARS]


class OAuthFlow:
    """
    Runs the Authorization Code + PKCE flow against the AutoGPT OAuth provider.
    """

    # Only what a Local PC connection needs; USE_TOOLS also covers web search
    # and fetch through the External API.
    SCOPES = ["CONNECT_LOCAL_EXECUTOR"]

    def __init__(
        self,
        config: ShimConfig,
        token_store: KeychainTokenStore,
        *,
        may_send: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.token_store = token_store
        # Whether a refresh may still send its request, asked at the last
        # step before it does (refresh_token). None: it always may.
        self._may_send = may_send
        self._scope = CredentialScope.from_config(config)
        self._ensure_scope()

    def _ensure_scope(self) -> None:
        self._scope.ensure_matches(self.config)
        if (
            isinstance(self.token_store, KeychainTokenStore)
            and self.token_store.scope != self._scope
        ):
            raise CredentialScopeError(
                "Stored credentials belong to different OAuth configuration. "
                "Run `autogpt-shim auth` with the intended deployment configuration."
            )

    def run(self, *, ask: Callable[[str, int], None] | None = None) -> None:
        """Execute the full auth flow interactively.

        `ask` sends the person to the sign-in page in the caller's own
        way and words: it is given the page's address, and the port on
        this computer the sign-in comes back to. With one, nothing is
        printed here and no browser is opened (`connect`, which opens none
        where there is no screen to open it on). Without, as `auth` does
        it: the address is printed and a browser opened on it."""
        code_verifier, code_challenge = self._generate_pkce_pair()
        state = secrets.token_urlsafe(32)
        server, auth_code, oauth_error, callback_port = self._bind_callback_server(
            expected_state=state
        )
        auth_url = self._build_auth_url(
            code_challenge,
            state=state,
            redirect_port=callback_port,
        )

        if ask is None:
            print("\nOpening browser for AutoGPT authentication...")
            print(f"If it doesn't open automatically, visit:\n  {auth_url}\n")
            webbrowser.open(auth_url)
        else:
            try:
                ask(auth_url, callback_port)
            except BaseException:
                # The wait below is what closes the port otherwise.
                server.server_close()
                raise

        code = self._wait_for_callback(server, auth_code, oauth_error)
        tokens = asyncio.run(self._exchange_code(code, code_verifier, redirect_port=callback_port))
        self._ensure_scope()
        asyncio.run(self.token_store.store_tokens(tokens["access_token"], tokens["refresh_token"]))
        if ask is None:
            print("Authentication successful. Tokens stored in OS keychain.")

    async def refresh_token(self) -> None:
        """Use the stored refresh token to obtain a new access token.

        The flow's `may_send`, where it was given one, is asked immediately
        before the exchange, with the record's turn held and the stored
        token read: the last point at which nothing has been sent, however
        long the waits before it took. Where it says no,
        RefreshNotSentError is raised and nothing is exchanged. A pair that
        an earlier exchange brought and that waits to be stored is stored
        whatever it says: nothing is sent for it.

        The platform rotates the refresh token on every exchange, so once one
        goes through the token the keychain holds is used up, and sending it
        again ends the sign-in. So the whole refresh, from reading the
        stored token to storing the new pair, runs in the record's turn
        (KeychainTokenStore.turn): another process's refresh, sign-in or
        sign-out waits for it, and one that can't have its turn in time
        raises SignInBusyError without exchanging. The exchange itself ends
        within EXCHANGE_SECONDS (ExchangeTimeoutError past that).

        A new pair the keychain then fails to store (locked meanwhile, say)
        is kept on the token store, the turn with it, until a later refresh
        stores it without exchanging again: no other process can read the
        used-up token and send it meanwhile. A restart loses the pair, so
        the daemon retries in the same process. The pair is stored only
        while the keychain still holds the token its exchange used up
        (store_refreshed): the turn keeps other processes' changes out, and
        where the lock file can't be used that look keeps a sign-in stored,
        or a sign-out made, while the exchange ran."""
        self._ensure_scope()
        async with self.token_store.turn():
            refresh = await self.token_store.get_refresh_token()
            tokens = self.token_store.unsaved_refresh
            if tokens is not None and tokens.used_refresh_token != refresh:
                tokens = self.token_store.unsaved_refresh = None
            if tokens is None:
                if not refresh:
                    raise ValueError("No refresh token stored. Run `autogpt-shim auth` first.")
                if self._may_send is not None and not self._may_send():
                    raise RefreshNotSentError
                tokens = await self._exchange_refresh_token(refresh)
                self.token_store.unsaved_refresh = tokens
            self._ensure_scope()
            if not await self.token_store.store_refreshed(tokens):
                logger.info(
                    "The stored sign-in changed during the token refresh; keeping it, "
                    "not the refreshed pair."
                )
            self.token_store.unsaved_refresh = None

    async def _exchange_refresh_token(self, refresh: str) -> RefreshedTokens:
        async with _within_exchange_time(), httpx.AsyncClient() as client:
            self._ensure_scope()
            resp = await client.post(
                self._scope.token_url,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh,
                    "client_id": self._scope.client_id,
                },
            )
            resp.raise_for_status()
            tokens = resp.json()
        return RefreshedTokens(
            used_refresh_token=refresh,
            access_token=tokens["access_token"],
            refresh_token=tokens.get("refresh_token", refresh),
        )

    async def revoke_tokens(self) -> bool:
        """Revoke both token types remotely before deleting local credentials.
        Says whether there was a sign-in to revoke: with none kept for this
        deployment nothing is sent, and the caller must not say that a
        sign-in was revoked.

        The desktop shim is a public client, so it sends the well-known client
        id with an empty secret. Any HTTP or keychain read error aborts before
        local deletion, leaving the credentials available for a retry.

        From reading the tokens to deleting them, it holds the record's turn
        (KeychainTokenStore.turn): a refresh under way in another process
        ends first, so the pair revoked is the one it stored, and none
        starts until the record is gone. The revocations end within
        EXCHANGE_SECONDS in all (ExchangeTimeoutError past that), as the turn
        is held meanwhile.
        """
        self._ensure_scope()
        async with self.token_store.turn():
            if isinstance(self.token_store, KeychainTokenStore):
                access, refresh = await self.token_store.get_tokens()
            else:
                access = await self.token_store.get_access_token()
                refresh = await self.token_store.get_refresh_token()
            tokens = (
                (access, "access_token"),
                (refresh, "refresh_token"),
            )
            async with _within_exchange_time(), httpx.AsyncClient() as client:
                for token, token_type_hint in tokens:
                    if not token:
                        continue
                    self._ensure_scope()
                    resp = await client.post(
                        self._scope.revoke_url,
                        json=_revocation(token, token_type_hint, self._scope.client_id),
                    )
                    resp.raise_for_status()
            self._ensure_scope()
            await self.token_store.clear_tokens()
            return bool(access or refresh)

    @staticmethod
    def _generate_pkce_pair() -> tuple[str, str]:
        code_verifier = secrets.token_urlsafe(64)
        digest = hashlib.sha256(code_verifier.encode()).digest()
        code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        return code_verifier, code_challenge

    def _build_auth_url(
        self,
        code_challenge: str,
        *,
        state: str | None = None,
        redirect_port: int | None = None,
    ) -> str:
        self._ensure_scope()
        port = redirect_port or self.config.oauth_redirect_port
        params = {
            "response_type": "code",
            "client_id": self._scope.client_id,
            "redirect_uri": f"http://localhost:{port}/callback",
            "scope": " ".join(self.SCOPES),
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            "state": state or secrets.token_urlsafe(32),
        }
        return self._scope.authorize_url + "?" + urllib.parse.urlencode(params)

    def _bind_callback_server(
        self, *, expected_state: str
    ) -> tuple[_CallbackServer, list[str], list[str], int]:
        auth_code: list[str] = []
        oauth_error: list[str] = []
        autogpt = sign_in_pages.autogpt_address(self._scope.authorize_url)

        class CallbackHandler(BaseHTTPRequestHandler):
            timeout = CALLBACK_READ_TIMEOUT_SECONDS

            def setup(self) -> None:
                super().setup()
                self.rfile.close()
                self.rfile = io.BufferedReader(
                    _DeadlineReader(
                        self.connection,
                        per_read=CALLBACK_READ_TIMEOUT_SECONDS,
                        total=CALLBACK_REQUEST_SECONDS,
                    )
                )

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                state = params.get("state", [""])[0]
                if parsed.path != "/callback":
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b"Not found")
                    return
                if not secrets.compare_digest(state.encode(), expected_state.encode()):
                    # Not this sign-in's redirect: a tab left from an earlier
                    # attempt, or any page the browser loaded requesting this
                    # URL. Refused, and the wait goes on, so neither can end
                    # the sign-in.
                    page = sign_in_pages.NOT_THIS_SIGN_IN
                elif "error" in params:
                    oauth_error.append(_oauth_error_text(params))
                    page = sign_in_pages.REFUSED
                elif "code" in params and params["code"][0]:
                    auth_code.append(params["code"][0])
                    page = sign_in_pages.APPROVED
                else:
                    oauth_error.append("No authorization code received")
                    page = sign_in_pages.UNFINISHED
                body = sign_in_pages.render(page, autogpt)
                self.send_response(page.status)
                for header, value in sign_in_pages.HEADERS:
                    self.send_header(header, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        first_port = self.config.oauth_redirect_port
        # The OAuth app lists 41899-41910 as redirect URIs; a port past that is
        # rejected on the redirect. A configured port outside the range is the
        # only one known to be registered.
        in_range = CALLBACK_FIRST_PORT <= first_port <= CALLBACK_LAST_PORT
        last_port = CALLBACK_LAST_PORT if in_range else first_port
        for port in range(first_port, last_port + 1):
            try:
                server = _CallbackServer(("127.0.0.1", port), CallbackHandler)
            except OSError:
                continue
            try:
                server.companion = _CallbackServer6(("::1", port), CallbackHandler)
            except OSError as exc:
                if exc.errno not in _NO_IPV6_LOOPBACK:
                    # Another program listens on ::1 there (or on every
                    # address, dual-stack): a browser trying ::1 first
                    # would take it the code.
                    server.server_close()
                    continue
            return server, auth_code, oauth_error, port
        raise CallbackPortsBusy(first_port, last_port)

    @staticmethod
    def _wait_for_callback(
        server: _CallbackServer,
        auth_code: list[str],
        oauth_error: list[str],
        *,
        timeout: float = CALLBACK_TIMEOUT_SECONDS,
    ) -> str:
        """Serve requests until the redirect to /callback arrives or `timeout`
        passes. A request for another path, such as a browser fetching
        /favicon.ico, does not end the wait."""
        deadline = time.monotonic() + timeout
        servers = [server] if server.companion is None else [server, server.companion]
        try:
            with selectors.DefaultSelector() as selector:
                for each in servers:
                    selector.register(each, selectors.EVENT_READ)
                while not auth_code and not oauth_error:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    for key, _events in selector.select(remaining):
                        ready = key.fileobj
                        assert isinstance(ready, _CallbackServer)
                        # It has a connection waiting: take it without waiting.
                        ready.timeout = 0
                        ready.handle_request()
                        if auth_code or oauth_error:
                            break
        finally:
            server.server_close()

        if not auth_code:
            if oauth_error:
                raise OAuthDenied(oauth_error[0])
            raise SignInTimedOut("OAuth callback timed out")
        return auth_code[0]

    async def _exchange_code(
        self,
        auth_code: str,
        code_verifier: str,
        *,
        redirect_port: int | None = None,
    ) -> dict:
        self._ensure_scope()
        port = redirect_port or self.config.oauth_redirect_port
        async with httpx.AsyncClient() as client:
            self._ensure_scope()
            resp = await client.post(
                self._scope.token_url,
                data={
                    "grant_type": "authorization_code",
                    "code": auth_code,
                    "redirect_uri": f"http://localhost:{port}/callback",
                    "client_id": self._scope.client_id,
                    "code_verifier": code_verifier,
                },
            )
            resp.raise_for_status()
            return resp.json()
