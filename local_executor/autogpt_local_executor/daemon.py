"""
ShimDaemon — the main event loop.

Connects to the AutoGPT platform over WebSocket, sends HELLO with
detected capabilities, consumes HELLO_ACK (which may revise concurrency
and timeout limits), then pumps inbound messages through handlers.

Concurrency model: one task per inbound request, capped by a semaphore
sized from HELLO_ACK.max_concurrent (default 4). Commands have a line of
their own instead, which every chat on the computer shares (work_limits).
PING is handled inline on the main loop (not via the semaphore) so a
saturated handler queue can't starve keepalive.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import errno
import ipaddress
import json
import logging
import math
import os
import random
import secrets
import ssl
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Never, TypeVar, cast

import httpx
import keyring.errors
import websockets
from pydantic import BaseModel, ValidationError
from websockets.asyncio.client import connect

from . import handlers, machine_identity, platform_info
from .audit import (
    AuditKeyStorageError,
    AuditKeyUnavailableError,
    AuditLogCorruptError,
    AuditWriter,
    SessionAuditWriter,
    get_or_create_audit_key,
)
from .auth import (
    EXCHANGE_SECONDS,
    CredentialScope,
    CredentialScopeError,
    ExchangeTimeoutError,
    KeychainTokenStore,
    RefreshNotSentError,
    SignInBusyError,
)
from .computer_use import DriverUnavailable
from .computer_use.driver import (
    COMPUTER_USE_INSTALL,
    DriverSnapshot,
    display_followed,
    without_the_driver,
)
from .computer_use.mcp_client import McpError
from .config import ShimConfig
from .directory_browser import DirectoryBrowseError, DirectoryBrowser, DirectoryListing
from .folder_checks import FOLDER_CHECK_SECONDS, FolderChecks, FolderCheckTimeout
from .handlers import (
    CommandHandler,
    ComputerUseHandler,
    FileHandler,
    InSlot,
    LetGo,
    LocalLLMHandler,
    RecordingHandler,
)
from .local_state import (
    CONNECTED,
    CONNECTING,
    FIRST_LOOKS,
    KEYCHAIN_SAID_AFTER_SECONDS,
    PAUSED,
    STOPPED,
    TICK_SECONDS,
    Asked,
    DaemonState,
    IdleStop,
)
from .protocol import (
    MAX_WEBSOCKET_MESSAGE_BYTES,
    AckMessage,
    ActivateSessionMessage,
    ApplyRecordingReviewMessage,
    Arch,
    AttachSessionMessage,
    CancelCommandMessage,
    ComputerToolCallMessage,
    ComputerToolsRequestMessage,
    DetachSessionMessage,
    DirectoryListRequestMessage,
    DirectoryListResponseMessage,
    DirectoryListResponsePayload,
    DirectoryReferencePayload,
    ErrorCode,
    ErrorMessage,
    ExecuteCommandMessage,
    FileDeleteMessage,
    FileListMessage,
    FileMoveMessage,
    FileReadMessage,
    FileStatMessage,
    FileWriteMessage,
    HelloAckMessage,
    HelloMessage,
    HelloPayload,
    LocalLLMCompletionMessage,
    PingMessage,
    Platform,
    ProtocolVersionMismatch,
    RecordingFetchMessage,
    RequestRecordingConsentMessage,
    RestoreSessionMessage,
    SessionActivatedMessage,
    SessionActivatedPayload,
    SessionAttachedMessage,
    SessionAttachedPayload,
    SessionRestoredMessage,
    SessionRestoredPayload,
    SessionRevokedMessage,
    StartRecordingMessage,
    StatusMessage,
    StatusPayload,
    StopRecordingMessage,
    describe_parse_failure,
    dump_message,
    make_ack,
    make_error,
    make_pong,
    make_reauth,
    negotiate_version,
    new_id,
    now_ts,
    parse_message,
    same_major,
)
from .protocol import (
    VERSION as PROTOCOL_VERSION,
)
from .session_grants import RootBinding, RootGrantError, RootGrantSigner
from .task_ends import cancel_and_wait

_T = TypeVar("_T")

# How often the shim unprompted-emits a STATUS frame (backpressure / health).
# Also emitted on the full → not-full capacity transition edge.
STATUS_INTERVAL_SECONDS: float = 30.0

# The platform ends a connection the moment its access token runs out, so the
# shim sends the new token on the open connection (REAUTH) before then. It
# starts this long before the token's end, less a random share of the spread
# so that a fleet signed in together does not refresh together.
REAUTH_LEAD_SECONDS: float = 300.0
REAUTH_SPREAD_SECONDS: float = 60.0
# How long the platform has to answer a REAUTH, and how far apart tries at a
# renewal are, each counted from when the last began: when the new token could
# not be had (a locked keychain, the token endpoint out of reach), no answer
# came, or the platform could not check the token.
REAUTH_ANSWER_SECONDS: float = 30.0
REAUTH_RETRY_SECONDS: float = 30.0

# WebSocket close codes the platform may use to signal structured failures.
# Mirrors docs/PROTOCOL.md → Close codes. Application-range (4000-4999).
WS_CLOSE_PROTOCOL_VERSION_MISMATCH = 4426
WS_CLOSE_SESSION_TAKEN_OVER = 4427
WS_CLOSE_SESSION_REVOKED = 4428
WS_CLOSE_PLATFORM_SHUTDOWN = 4429
# The access token ran out: expected about once an hour on a platform that
# does not take a renewal on the open connection, and no failure.
WS_CLOSE_ACCESS_TOKEN_EXPIRED = 4401

# Close codes the shim treats as fatal: after receiving them on the WS,
# the shim MUST NOT auto-reconnect. Operator must restart. A platform going
# down gracefully (4429) isn't one: it comes back, so the shim reconnects
# with its backoff, as for any other disconnect.
_FATAL_CLOSE_CODES: frozenset[int] = frozenset(
    {
        WS_CLOSE_PROTOCOL_VERSION_MISMATCH,
        WS_CLOSE_SESSION_TAKEN_OVER,
        WS_CLOSE_SESSION_REVOKED,
    }
)

_CLOSE_CODE_LABELS: dict[int, str] = {
    WS_CLOSE_PROTOCOL_VERSION_MISMATCH: "PROTOCOL_VERSION_MISMATCH",
    WS_CLOSE_SESSION_TAKEN_OVER: "SESSION_TAKEN_OVER",
    WS_CLOSE_SESSION_REVOKED: "SESSION_REVOKED",
    WS_CLOSE_PLATFORM_SHUTDOWN: "PLATFORM_SHUTDOWN",
    WS_CLOSE_ACCESS_TOKEN_EXPIRED: "ACCESS_TOKEN_EXPIRED",
}
# Why a fatal close ended the connection, as local_state.WHY words it for
# the person at this computer.
_ENDED_WHY: dict[int, str] = {
    WS_CLOSE_PROTOCOL_VERSION_MISMATCH: "outdated",
    WS_CLOSE_SESSION_TAKEN_OVER: "replaced",
    WS_CLOSE_SESSION_REVOKED: "revoked",
}


# How long cua-driver gets to report its macOS permissions at startup.
PERMISSION_CHECK_SECONDS = 30.0
# How long the machine's start waits for the look for cua-driver before it
# goes on to connect without the rest of the computer-use preflight
# (_preflight_computer_use): a stalled mount on PATH or sys.path holds the
# look as long as it stalls, and file and shell work wait for the connection.
DRIVER_PREFLIGHT_SECONDS = 5.0


class DaemonPreflightError(RuntimeError):
    """Raised when the daemon refuses to start: a setting it can't run
    with, storage it can't do without. `start` exits with EX_CONFIG (78).

    Not for computer use that can't work (no driver, a grant macOS has not
    given): that is on unless a person turned it off, and a computer where
    it can't work connects without it (_preflight_computer_use).

    `permanent` marks a failure no relaunch can fix (a preview that is
    turned on, an audit log that fails verification): a
    supervised `start` then stops instead. `transient` marks one that can
    clear on its own (audit storage that is full or not mounted yet, a
    keychain still locked): `start` exits 75 (EX_TEMPFAIL), which systemd and
    launchd both restart, and the shim's own supervisor under the Windows
    task (supervise).
    """

    def __init__(self, message: str, *, permanent: bool = False, transient: bool = False) -> None:
        if permanent and transient:
            raise ValueError("a preflight failure can't be both permanent and transient")
        super().__init__(message)
        self.permanent = permanent
        self.transient = transient


# What the log says where computer use is turned on, the driver is there, and
# there is no desktop it can drive.
_NO_DISPLAY = "this session has no display cua-driver can drive"
# The macOS grants a check can find missing, by the word the state has for
# each finding (local_state.NO_COMPUTER_USE), as the log names them.
_GRANTS = {
    "accessibility": "Accessibility",
    "screen_recording": "Screen Recording",
    "accessibility+screen_recording": "Accessibility and Screen Recording",
}


# What the log says where the look for the driver was still under way when
# HELLO had to go.
_LOOK_TOOK_TOO_LONG = (
    "looking for cua-driver took too long: a folder on PATH, or one Python imports from, "
    "may be on a mount that isn't answering"
)


class _Until(Enum):
    """What a HELLO that left computer use out waits for, where the reason
    can change by itself (_LeftOut.until)."""

    # The look for the driver, still under way when HELLO had to go.
    THE_LOOK = "the look for the driver"
    # The desktop's display, which a Linux service that started before the
    # desktop takes from the user manager once it is exported.
    A_DISPLAY = "the desktop's display"
    # A macOS grant: a check that is still under way, one the machine's
    # start never made, or one that found a grant missing which a later
    # check may find given.
    THE_GRANTS = "the macOS permissions"
    # The driver's start, still under way when HELLO had to go.
    THE_START = "the driver's start"


@dataclass(frozen=True)
class _LeftOut:
    """Why a HELLO left computer use out, where it is turned on: the one
    result of asking whether it can be offered (_computer_use_for_hello).

    `problem` and `detail` are what `_computer_use_works` takes: the word
    for this computer's other programs, and what the log says. `until` is
    what it waits for, or None where nothing more will come by itself (no
    driver, no desktop for this process, a driver that did not start).

    The session watches from this alone: for as long as `until` names
    something, something is waiting for it, and it stops only once
    computer use is offered or `until` is None
    (_hello_again_once_computer_use_can_be_offered). The watches were
    decided from flags set here and there on the way through HELLO, and
    from second looks at what a first look had found; each way one of them
    could be left unset was a connection with computer use off for as
    long as it lasted."""

    problem: str
    detail: str
    until: _Until | None = None


def _no_driver() -> str:
    """What the log says where computer use is turned on and cua-driver
    isn't installed: how to add it, for the kind of install this is."""
    return (
        "cua-driver is not installed. "
        + without_the_driver(
            f"Add computer use's packages to this install with `{COMPUTER_USE_INSTALL}`"
        )
        + ", then run `autogpt-shim doctor`."
    )


def _audit_storage_failure(message: str, exc: OSError) -> DaemonPreflightError:
    """A preflight failure for an audit storage error, permanent when no
    restart can fix it and transient otherwise."""
    permanent = exc.errno in _PERMANENT_STORAGE_ERRNOS
    return DaemonPreflightError(
        f"{message} ({exc}); refusing to run without a mandatory audit log",
        permanent=permanent,
        transient=not permanent,
    )


def resolve_machine_id(config: ShimConfig) -> str:
    """The machine ID `config` runs under, set on it: the one the person
    set, as given, else the shim's own for this computer
    (machine_identity), which makes the value it is derived from at the
    first start that needs one. A start calls this, and nothing else does:
    a command that only reads never makes that value.

    DaemonPreflightError when the value can't be read or kept. The shim
    doesn't go on under an ID made for this start alone: the platform would
    see a new computer at every start, and no chat would find its computer
    again. Permanent when no restart can fix it (no permission, a read-only
    disk, a file that isn't a value), transient otherwise (a full disk, a
    share that is away). The folder is the one the audit key's lock is in,
    which a first start needs as well, and the setting that moves that one
    moves this.

    Transient too when the operating system's identifier couldn't be read
    this once: the ID without it would be another computer's for this
    start."""
    if config.machine_id is None:
        try:
            config.machine_id = machine_identity.own_machine_id()
        except machine_identity.OsIdentifierUnreadable as exc:
            # One read that failed (macOS's `ioreg` not answering at a busy
            # login): the next start reads it again.
            raise DaemonPreflightError(
                f"{exc}; refusing to run under the machine ID this computer would have "
                "without it, which is another one: each chat bound to this computer "
                "would find it gone. The next start reads it again. To run without the "
                "operating system's identifier, set machine_id in the config file",
                transient=True,
            ) from exc
        except machine_identity.MachineIdError as exc:
            # EEXIST: a file where the folder belongs, as Windows reports it.
            permanent = (
                exc.error is None
                or exc.error.errno in _PERMANENT_STORAGE_ERRNOS
                or exc.error.errno == errno.EEXIST
            )
            # A file that isn't a value says what to do with it itself.
            way_out = (
                ""
                if exc.error is None
                else ". Set AUTOGPT_SHIM_FALLBACK_DIR to a folder the shim can keep it in, "
                "or set machine_id in the config file"
            )
            raise DaemonPreflightError(
                f"{exc}; refusing to run under a machine ID that would change at every "
                f"start{way_out}",
                permanent=permanent,
                transient=not permanent,
            ) from exc
    return config.machine_id


def _allowed_root_failure(root: Path, exc: OSError) -> DaemonPreflightError:
    """A preflight failure for a legacy session's allowed_root that couldn't
    be created: permanent when no restart can fix it (no permission, a
    read-only disk, a file in the way), transient otherwise (a full disk,
    say). On macOS, EPERM is a folder the app may not open yet (Files and
    Folders), which a grant fixes, so it stays a missing permission: launchd
    relaunches the shim until it is granted."""
    message = f"Could not create allowed_root {root}: {exc}"
    if exc.errno == errno.EPERM and platform_info.detect_platform() == "darwin":
        return DaemonPreflightError(message)
    permanent = exc.errno in _PERMANENT_STORAGE_ERRNOS or exc.errno == errno.EEXIST
    return DaemonPreflightError(message, permanent=permanent, transient=not permanent)


# Storage errors a restart can't fix: the path, or what it may do, is wrong,
# or the device under it failed or is gone. Any other error restarts the
# service (exit 75), which systemd does every five seconds without a limit.
_PERMANENT_STORAGE_ERRNOS = frozenset(
    {
        errno.EACCES,
        errno.EPERM,
        errno.EROFS,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ELOOP,
        errno.ENAMETOOLONG,
        errno.EINVAL,
        errno.EIO,
        errno.ENXIO,
        errno.ENODEV,
    }
)


class TokenRefreshUnavailableError(RuntimeError):
    """The token endpoint couldn't be reached, didn't answer in the time an
    exchange gets, or answered with a server error, 408 (it stopped waiting
    for the request) or 429. Or it was sent nothing, because the daemon is
    ending (ShimDaemon._refresh_access_token).

    That says nothing about the credentials, so the reconnect loop retries;
    only a refresh token the platform refuses ends the session for good.

    The retry sends the stored refresh token again, and the platform
    replaces that token as it answers an exchange. So when the request may
    have arrived and its answer didn't (anything but a connection that was
    never made, _REFRESH_NEVER_SENT), the retry is right if the platform
    never took the request and is refused as reuse if it did. Not retrying
    would end the sign-in in both cases, and the shim can't get back a pair
    it never received, so it retries, and its message says what the retry
    may meet (_RETRY_MAY_BE_REFUSED).
    """


# Failures of a refresh request before any connection was made for it: the
# platform never saw the request, so the stored refresh token is still good.
_REFRESH_NEVER_SENT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ProxyError,
    httpx.UnsupportedProtocol,
)
# What a refresh of the sign-in that was not sent says, under a daemon that
# is ending (ShimDaemon._may_send_a_refresh).
_STOPPING_NOT_REFRESHED = (
    "This computer's connection to AutoGPT is stopping, so its sign-in was not refreshed. "
    "The next start refreshes it."
)
_RETRY_MAY_BE_REFUSED = (
    "If the platform took the request before its answer was lost, it has replaced the "
    "stored sign-in's refresh token and will refuse the retry: `autogpt-shim auth` then "
    "has to be run again."
)


class KeychainUnavailableError(RuntimeError):
    """The OS keychain couldn't be read just now (still locked at login, say),
    or another process kept the stored sign-in's turn past this one's wait.

    Unlike a rejected credential, this can clear on its own, so the reconnect
    loop retries it rather than stopping.
    """


class DaemonAuthenticationError(RuntimeError):
    """Terminal WebSocket authentication or session-authorization failure."""


class NoSignInError(DaemonAuthenticationError):
    """No sign-in is kept for this deployment: there was nothing for the
    platform to refuse, which is another thing to tell a person than that
    the sign-in they made was not accepted."""


class KeychainNotUpError(DaemonPreflightError):
    """No keychain to read the sign-in from. The shim couldn't have signed in
    without one, so it is most often one that hasn't started yet: a Secret
    Service the desktop session starts after the autostart service, say.
    The keyring package picks its backend once per process, so this process
    would never find one that starts later: `start` exits 75 (EX_TEMPFAIL)
    for the service manager to start the shim again, as for the audit key."""

    def __init__(self, exc: Exception) -> None:
        super().__init__(
            f"No OS keychain is available yet ({type(exc).__name__}), so the sign-in "
            "can't be read; exiting to be started again once it is. If none is set "
            "up, set one up and run `autogpt-shim auth`.",
            transient=True,
        )


def _keychain_not_up_yet(exc: Exception) -> KeychainNotUpError:
    return KeychainNotUpError(exc)


def _retrieve_outcome(task: asyncio.Future[Any]) -> None:
    """Take a shielded task's exception, so one whose caller stopped waiting
    isn't logged as never retrieved; the caller still waiting gets it too."""
    if not task.cancelled():
        task.exception()


async def _close_quietly(connection: Any) -> None:
    """Close a stopped chat's connection, if it had one; a failure is logged."""
    if connection is None:
        return
    try:
        await connection.close()
    except Exception:
        logger.debug("Closing a stopped chat's connection failed", exc_info=True)


# Failures to open a file or a folder say something about this computer, not
# about the way to AutoGPT.
_LOCAL_FILE_ERRORS = (
    FileNotFoundError,
    FileExistsError,
    IsADirectoryError,
    NotADirectoryError,
    PermissionError,
)


def _nothing_answered(exc: BaseException) -> bool:
    """Whether a failed connect never got a word from the other end: nothing
    listens at the address (connection refused, no route, a name that does
    not resolve), or something accepted the connection and closed it before
    it said anything, as a port that is forwarded before the program behind
    it has started does.

    Those cost the platform nothing to retry, and a server on this computer
    that restarts is back within seconds, so the wait is short for them
    (ShimDaemon._unanswered_delay). A timeout, an HTTP answer (whole or cut
    short), a TLS failure and a close after the handshake are not this: each
    came from a platform that is there, perhaps overloaded or misconfigured,
    and keeps the long backoff."""
    if isinstance(exc, TimeoutError):
        return False
    # websockets 14 raises the handshake EOFError directly; 17 wraps it in
    # InvalidMessage. A reset after a partial HTTP answer is still an answer.
    if isinstance(exc, EOFError):
        return _closed_before_any_answer(exc)
    if isinstance(exc, websockets.exceptions.InvalidMessage):
        cause = exc.__cause__
        if isinstance(cause, EOFError):
            return _closed_before_any_answer(cause)
        return False
    # A rejected certificate or a failed TLS handshake is an OSError too, but
    # it is not a missing server: it does not clear by waiting a few seconds.
    if isinstance(exc, ssl.SSLError):
        return False
    return isinstance(exc, OSError) and not isinstance(exc, _LOCAL_FILE_ERRORS)


def _closed_before_any_answer(eof: EOFError) -> bool:
    """Whether the handshake's EOF came with not one byte of an HTTP answer.

    websockets reports a connection that closed while it read the status line
    and one that closed halfway through the headers or the body with the same
    InvalidMessage and an EOFError cause. Only the first says nothing was
    sent; a cut-off 503 is a platform that answered. Its EOFError names what
    it was reading and chains the reader's "stream ends after N bytes", so
    any other shape, or a count above zero, is taken as an answer."""
    if str(eof) != "connection closed while reading HTTP status line":
        return False
    reader = eof.__cause__
    return isinstance(reader, EOFError) and str(reader).startswith("stream ends after 0 bytes")


# RFC 6455 §5.5: a control frame carries at most 125 bytes, two of them the
# close code. A longer reason fails to send, and the close code with it.
MAX_CLOSE_REASON_BYTES = 123


def _close_reason_json(fields: dict[str, str]) -> str:
    """`fields` as compact JSON, or just their `error` if that won't fit."""
    reason = json.dumps(fields, separators=(",", ":"))
    if len(reason.encode("utf-8")) <= MAX_CLOSE_REASON_BYTES:
        return reason
    return json.dumps({"error": fields["error"]}, separators=(",", ":"))


class SessionRevokedSendError(RuntimeError):
    """A frame was offered on a connection that SESSION_REVOKED has ended."""


class CredentialBoundConnect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        if (
            isinstance(exc, websockets.exceptions.InvalidStatus)
            and 300 <= exc.response.status_code < 400
        ):
            return DaemonAuthenticationError(
                "WebSocket redirects are not allowed for saved credentials. "
                "Configure the intended endpoint and run `autogpt-shim auth` again."
            )
        return exc


logger = logging.getLogger(__name__)
# websockets logs every handshake header at DEBUG, Authorization included.
# Connections log through this logger, held at INFO, so a program that
# imports the daemon and turns on DEBUG still never logs the bearer token.
_websocket_logger = logging.getLogger(f"{__name__}.websocket")
_websocket_logger.setLevel(logging.INFO)

MAX_ACTIVE_CHILD_SESSIONS = 8
MAX_SESSION_BINDINGS = 64
CHILD_IDLE_TTL_SECONDS = 10 * 60
CHILD_REAPER_INTERVAL_SECONDS = 30
# How long a session that ends waits for its cancelled requests to stop. A
# side effect already running in a thread can't be stopped, and finishes
# first (handlers._run_to_completion); one that hangs is let go after this,
# so the session still ends and the shim can reconnect.
DISPATCH_DRAIN_SECONDS = 10.0
# How long a daemon that is ending waits for a refresh of the sign-in whose
# request is on its way (ShimDaemon._let_refreshes_end): as long as an
# exchange may take, where nothing ends the process sooner. A terminal's
# Ctrl+C doesn't, and systemd kills a service 90 s after its SIGTERM (its
# default, which the unit leaves as it is).
REFRESH_END_SECONDS = EXCHANGE_SECONDS
# Less where something does, so that the wait and the rest of the stop fit
# inside the time it gives. launchd kills a service 20 s after its SIGTERM
# (its default ExitTimeOut, which the LaunchAgent leaves as it is).
LAUNCHD_REFRESH_END_SECONDS = 10.0
# And whatever asks for a stop through the state's folder (the tray
# program) ends the process 10 s after it first asked
# (tray.app.STOP_SECONDS), of which the daemon may take TICK_SECONDS to see
# the ask.
ASKED_REFRESH_END_SECONDS = 5.0
# How long a chat's request waits for one of the machine's request slots
# before it's refused with SHIM_OVERLOADED. Other chats' requests can hold
# every slot, and one let go after DISPATCH_DRAIN_SECONDS keeps its slot
# until its thread returns, which a hung one never does. Well inside the 30
# seconds the platform waits for most replies.
MACHINE_WORK_WAIT_SECONDS = 10.0
# How long a session has to stay up after its handshake for its drop to
# start the reconnect backoff over. One the platform ends sooner (closing
# with 1011 right after HELLO_ACK while it is overloaded, say) counts as a
# failed connect, so the backoff keeps growing rather than every shim
# reconnecting every few seconds.
STABLE_SESSION_SECONDS = 60.0
# How often a session whose HELLO went without the desktop's display looks
# for it (SessionDisplay reads the systemd manager at most this often too).
DISPLAY_WATCH_SECONDS = 10.0
# How often a session that waits to say HELLO again, with nothing in the
# way of computer use any more, looks whether anything is still under way
# on it.
HELLO_AGAIN_SECONDS = 1.0
# How often a session whose HELLO went without a macOS grant looks whether a
# check has found it since (every chat's session checks as it starts, and
# tells the driver they share).
GRANTS_WATCH_SECONDS = 10.0

# When the shim received the request this task serves (loop time), set by
# _dispatch: a computer-use call's deadline counts from it.
_request_received_at: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "request_received_at", default=None
)


class MachineSlots:
    """The machine's request slots, which every chat's session shares.

    A slot stays taken until its work ends, which can be after the session
    that took it has ended (a thread can't be stopped), so the slots outlive
    a control reconnect: the handshake only sets how many there are. Below
    a lowered limit, new work waits for old work to end. Not reentrant."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._taken = 0
        self._waiters: collections.deque[asyncio.Future[None]] = collections.deque()

    def set_limit(self, limit: int) -> None:
        self._limit = limit
        self._wake()

    def locked(self) -> bool:
        return self._taken >= self._limit

    async def acquire(self) -> bool:
        if self._taken < self._limit and not self._waiters:
            self._taken += 1
            return True
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        try:
            await waiter
        except BaseException:
            if waiter.done() and not waiter.cancelled():
                # Handed a slot just as the wait ended: pass it on.
                self.release()
            raise
        finally:
            with contextlib.suppress(ValueError):
                self._waiters.remove(waiter)
        return True

    def release(self) -> None:
        self._taken -= 1
        self._wake()

    def _wake(self) -> None:
        while self._waiters and self._taken < self._limit:
            waiter = self._waiters.popleft()
            if not waiter.done():
                self._taken += 1
                waiter.set_result(None)


# What the folder picker's first listing looks at: the home folder and the
# volumes beside it.
_BROWSE_ROOTS = "<the folder picker's roots>"


def _unexpected_failure(exc: Exception) -> str:
    """What the platform is told of a failure no handler expected: its kind,
    and for the system's own errors the system's reason. Not its text, which
    for an OSError ends with the file name the system was given: a resolved
    path, and with it where a link in the shared folder leads. The whole
    failure is in the log."""
    reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else None
    kind = type(exc).__name__ + (f": {reason}" if reason else "")
    return (
        f"The request failed in the local executor ({kind}). Its log on that computer "
        "has the details."
    )


def _folder_not_answering(request_id: str, exc: FolderCheckTimeout) -> ErrorMessage:
    """DIRECTORY_UNAVAILABLE for a folder that didn't answer in time: one on
    a share that is away, say. It may be back later, so the platform keeps
    what it has for the chat."""
    return make_error(
        request_id,
        ErrorCode.DIRECTORY_UNAVAILABLE,
        str(exc),
        details={"reason": "not_answering"},
    )


def _until_the_next_reauth(tried_at: float) -> float:
    """How long to wait before the next try at a renewal: REAUTH_RETRY_SECONDS
    from when the last try began, so what that try waited for (the token, the
    platform's answer) counts toward it. Never longer, should the clock have
    been set back meanwhile."""
    return min(REAUTH_RETRY_SECONDS, max(0.0, tried_at + REAUTH_RETRY_SECONDS - time.time()))


def _until_the_renewal(expires_at: float, *, first: bool) -> float:
    """How long to wait before renewing the token that runs out at
    *expires_at*: until REAUTH_LEAD_SECONDS before then, less a random share
    of the spread, and no wait once that time has passed. That alone sets a
    connection's first renewal. Each one after it waits at least
    REAUTH_RETRY_SECONDS, and at least half of what is left of the token, so
    renewals stay apart however short the token or however far ahead the
    clock."""
    left = expires_at - time.time()
    wait = left - REAUTH_LEAD_SECONDS - random.uniform(0, REAUTH_SPREAD_SECONDS)
    if not first:
        wait = max(wait, REAUTH_RETRY_SECONDS, left / 2)
    return max(0.0, wait)


@dataclass
class _ActiveChild:
    daemon: ShimDaemon
    task: asyncio.Task[None]


@dataclass
class _SessionLockState:
    lock: asyncio.Lock
    users: int = 0


class ShimDaemon:
    def __init__(
        self,
        config: ShimConfig,
        token_store: KeychainTokenStore | Any | None = None,
        audit: AuditWriter | SessionAuditWriter | None = None,
        *,
        manage_audit_lifecycle: bool = True,
        token_refresh_lock: asyncio.Lock | None = None,
        machine_work_semaphore: MachineSlots | asyncio.Semaphore | None = None,
        computer_use_lock: asyncio.Lock | None = None,
        folder_checks: FolderChecks | None = None,
        local_state: DaemonState | None = None,
    ) -> None:
        self.config = config
        # Before anything that carries it: the audit writer, the grants, the
        # handlers. A chat's session comes with its machine's, in its config.
        self.machine_id = resolve_machine_id(config)
        selected_session_id = (config.session_id or "").strip()
        config.session_id = selected_session_id or None
        self.token_store = token_store or KeychainTokenStore(config)
        self._credential_scope = CredentialScope.from_config(config)
        self.audit = audit if audit is not None else self._build_audit_writer(config)
        self._manage_audit_lifecycle = manage_audit_lifecycle
        self._control_mode = not bool(selected_session_id)
        self._token_refresh_lock = token_refresh_lock or asyncio.Lock()
        self._machine_work_semaphore = machine_work_semaphore
        if self._control_mode and self._machine_work_semaphore is None:
            self._machine_work_semaphore = MachineSlots(config.max_concurrent)
        self._computer_use_lock = computer_use_lock or asyncio.Lock()
        if self.audit is not None:
            self.audit.set_machine_id(self.machine_id)
            if selected_session_id:
                self.audit.set_session_id(selected_session_id)
        handler_audit = cast(AuditWriter, self.audit)
        self._file_handler = FileHandler(config, audit=handler_audit)
        self._command_handler = CommandHandler(config, audit=handler_audit)
        self._computer_handler = ComputerUseHandler(
            config, audit=handler_audit, machine_turn=self._computer_use_lock
        )
        self._local_llm_handler = LocalLLMHandler(config, audit=handler_audit)
        self._recording_handler = RecordingHandler(config, audit=handler_audit)
        self._running = False
        self._ws: Any = None
        self._semaphore: asyncio.Semaphore | None = None
        self._local_max_concurrent = config.max_concurrent
        self._local_command_wait_seconds = config.command_wait_seconds
        self._local_command_timeout_seconds = config.command_timeout_seconds
        self._local_max_file_size_bytes = config.max_file_size_bytes
        self._granted_capabilities: frozenset[str] = frozenset()
        self._pending_requests = 0
        self._dispatch_tasks: set[asyncio.Task[None]] = set()
        # Each request's handlers.work_refused, set before its task is cancelled.
        self._work_refused: dict[asyncio.Task[None], threading.Event] = {}
        # The commands that have not started yet, by request id, and which of
        # them were called off (_call_off_a_command).
        self._waiting_commands: dict[str, asyncio.Task[None]] = {}
        self._called_off: set[str] = set()
        # The last ones called off that weren't waiting here. Most had started
        # or ended; one of them may be yet to come.
        self._called_off_early: collections.deque[str] = collections.deque(maxlen=64)
        self._shim_start_logged = False
        # Effective negotiated protocol version, populated on HELLO_ACK.
        # `None` before handshake completes.
        self._negotiated_version: str | None = None
        # Set true when a session terminates fatally and the shim MUST NOT
        # auto-reconnect (protocol version mismatch, session revoked, etc.).
        # The reconnect loop checks this and exits cleanly.
        self._disable_reconnect: bool = False
        # The connection a SESSION_REVOKED frame arrived on. Nothing more may
        # be sent on it, and the revocation is audited before the socket is
        # closed, so `_send_frame` checks this instead of waiting for the close.
        self._revoked_ws: Any = None
        # Whether the current connection got through its handshake. A session
        # that was up and then dropped starts the reconnect backoff over.
        # When the current session's handshake completed (loop time), or None
        # while it isn't up.
        self._session_up_at: float | None = None
        # Whether the connection this try made was opened at all: a failure
        # before that is one of the way to the platform (_nothing_answered),
        # one after it is the session's.
        self._connection_opened = False
        # Backpressure / health bookkeeping (#38). _in_flight = tasks
        # currently holding the semaphore; _queue_depth = tasks waiting
        # to acquire it. Maintained explicitly so we don't have to poke
        # at asyncio.Semaphore internals.
        self._in_flight: int = 0
        self._queue_depth: int = 0
        # Bumped each time a session's requests are cancelled. A request let
        # go then, still running, settles none of the counters above when it
        # ends: by then they are another session's.
        self._dispatch_generation = 0
        # Wall-clock when the current session started (set in _run_session).
        # Used for STATUS.uptime_seconds.
        self._session_started_at: float | None = None
        # Background task that emits periodic STATUS frames.
        self._status_task: asyncio.Task[None] | None = None
        self._child_reaper_task: asyncio.Task[None] | None = None
        # What the last HELLO left computer use out for, where it did, and
        # the task that says HELLO again once it can be offered
        # (_hello_again_once_computer_use_can_be_offered).
        self._hello_left_out: _LeftOut | None = None
        self._hello_again_task: asyncio.Task[None] | None = None
        # Keeping the access token fresh on the open connection: the token it
        # was made with, when the platform ends the connection for it (Unix
        # seconds, None when it never said), the task that renews it, and the
        # REAUTH frames this connection has had no answer to yet, by id.
        self._connection_token: str | None = None
        self._access_expires_at: int | None = None
        self._token_renewal_task: asyncio.Task[None] | None = None
        self._reauth_waiters: dict[str, asyncio.Future[AckMessage | ErrorMessage]] = {}
        # The machine's own check of the macOS grants, which its start
        # waits for only so long (_preflight_computer_use).
        self._grants_check: asyncio.Future[None] | None = None
        # Why computer use, which is turned on, is not working here, as last
        # said (_computer_use_works): a word of local_state.NO_COMPUTER_USE.
        self._computer_use_problem: str | None = None
        self._connection_id: str | None = None
        self._directory_browser = DirectoryBrowser() if self._control_mode else None
        self._browser_lock = asyncio.Lock()
        # The machine's looks at folders that may not answer (a share that
        # went away), which its chats share.
        self._folder_checks = folder_checks or FolderChecks()
        self._session_locks: dict[str, _SessionLockState] = {}
        self._session_bindings: OrderedDict[str, RootBinding] = OrderedDict()
        self._child_sessions: OrderedDict[str, _ActiveChild] = OrderedDict()
        self._children_lock = asyncio.Lock()
        self._last_request_at = now_ts()
        # Set on a child session once the reaper has decided to detach it for
        # idleness; from then on it refuses requests (_reap_idle_children).
        self._detaching = False
        # Set once a session has decided to close its connection to say HELLO
        # again: from then on it refuses requests, until its next connection
        # (_say_hello_again).
        self._reconnecting = False
        # Set on every chat's session once the machine's connection has so
        # decided: the chat refuses requests until the machine's next session
        # stops it, across a reconnect of the chat's own too.
        self._machine_reconnecting = False
        audit_key = getattr(self.audit, "audit_key", None)
        if not isinstance(audit_key, bytes):
            audit_key = secrets.token_bytes(32)
        self._root_grants = RootGrantSigner(audit_key, self.machine_id)
        # What this computer's other programs are told of the machine's
        # connection, and ask of it (local_state): the daemon `start` runs
        # is given one, and its chats' sessions none. They tell the
        # machine's of their work instead (_start_child_session).
        self._local_state = local_state
        self._chat_work: DaemonState | None = None
        # Paused through the local state: no connection, and no chats.
        self._paused = False
        # For a chat's session, the machine's daemon that started it. A
        # chat has no pause of its own: it goes by the machine's, from the
        # moment that is on until the machine's daemon has stopped it.
        self._machine_daemon: ShimDaemon | None = None
        self._resumed = asyncio.Event()
        self._stop_asked = False
        # Set when a pause comes or goes, which cuts a wait to reconnect short.
        self._pause_changed = asyncio.Event()
        # Whether the run is ending: a stop was taken, or its clean-up began.
        # On the machine's daemon, from then on no refresh of the sign-in
        # sends its request, its own or a chat's (_refresh_access_token).
        self._ending = False
        # Whether the run is ending for a `stop` asked for through the local
        # state: whatever asked gives the process a known time to end
        # (_refresh_end_seconds). Not for a stop asked for if nothing is
        # using this computer, which has no refresh under way to wait for.
        self._stop_was_asked_here = False
        # When the run began to end (time.monotonic()), for what its end
        # may still wait for (_refresh_end_seconds).
        self._ending_since: float | None = None
        # Each refresh of the sign-in that has not ended, the machine's own
        # and each chat's, on the machine's daemon (_get_access_token): what
        # its end waits for (_let_refreshes_end). A chat that started one is
        # stopped without it.
        self._refreshes: set[asyncio.Future[str | None]] = set()
        # The closing of the connection and the chats that a pause started,
        # and of the chats alone: what a new connection and a new chat wait
        # for, or don't (_stop_the_last_connections_chats, _start_child_session).
        self._pausing: asyncio.Future[None] | None = None
        self._paused_chats_ending: asyncio.Future[None] | None = None
        # When the last request ended, the machine's own or a chat's, by a
        # clock that only goes forward; None while there has been none. On
        # the machine's daemon, which its chats tell (_dispatch).
        self._last_request_ended: float | None = None
        # Every request that has not ended, the machine's own and each
        # chat's, on the machine's daemon (_on_frame). A session's own
        # count forgets a request it has let go of (_drain_dispatch_tasks),
        # and a chat that has ended is no longer among the chats, while the
        # request may still be at work in a thread that can't be stopped.
        self._requests_not_ended: set[asyncio.Task[None]] = set()
        # Set on the machine's daemon once it has decided to stop because
        # nothing is using this computer: from then on it and its chats
        # refuse requests (_stop_if_idle).
        self._stopping_idle = False
        self._run_task: asyncio.Task[Any] | None = None
        # Why the connection ended for good, as local_state.WHY words it.
        self.ended_why: str | None = None

    @staticmethod
    def _build_audit_writer(config: ShimConfig) -> AuditWriter:
        """Build the mandatory audit writer or fail startup closed, saying
        whether a restart could fix the failure."""
        try:
            key = get_or_create_audit_key(config.audit_log_path)
        except AuditKeyUnavailableError as exc:
            raise DaemonPreflightError(
                f"{exc}; refusing to run without a mandatory audit log, which that key signs",
                transient=True,
            ) from exc
        except AuditKeyStorageError as exc:
            # A full disk clears; a read-only one doesn't: the errno says.
            raise _audit_storage_failure(exc.description, exc.error) from exc
        except Exception as exc:
            # A malformed stored key, or no keychain and no file fallback.
            raise DaemonPreflightError(
                f"The audit key couldn't be loaded ({exc}); refusing to run without a "
                "mandatory audit log",
                permanent=True,
            ) from exc
        try:
            return AuditWriter(
                path=config.audit_log_path,
                audit_key=key,
                machine_id=config.machine_id,
                session_id=config.session_id,
            )
        except AuditLogCorruptError as exc:
            raise DaemonPreflightError(
                f"{exc}: {config.audit_log_path}. Check it with `autogpt-shim audit verify`, "
                "and move it aside to start a new log; refusing to run without a mandatory "
                "audit log",
                permanent=True,
            ) from exc
        except OSError as exc:
            raise _audit_storage_failure(
                f"The audit log at {config.audit_log_path} couldn't be opened", exc
            ) from exc
        except Exception as exc:
            raise DaemonPreflightError(
                "Audit initialization failed; refusing to run without a mandatory audit log"
            ) from exc

    # ── Public API ────────────────────────────────────────────────────────

    async def run(self) -> None:
        """Connect → handshake → pump messages, retrying only transient failures."""
        state = self._local_state
        if state is None:
            await self._run_to_its_end()
            return
        self._run_task = asyncio.current_task()
        # Before anything connects: a daemon started while paused makes no
        # connection at all.
        asked = await state.tick()
        # A stop is taken by the look that sees it, and seen once: one that
        # an earlier look took must not be lost to a later look's answer.
        stop, if_idle = asked.stop, asked.if_idle
        for _look in range(FIRST_LOOKS):
            if state.pause_known or stop:
                break
            # The folder couldn't be looked in (a network home that isn't
            # up yet). A computer that was paused before a restart mustn't
            # connect because of that: look again, for a few seconds.
            await asyncio.sleep(TICK_SECONDS)
            asked = await state.tick()
            stop, if_idle = stop or asked.stop, asked.if_idle or if_idle
        await self._do_as_asked(state, Asked(paused=asked.paused, stop=stop, if_idle=if_idle))
        keeping = asyncio.create_task(self._keep_local_state(state))
        try:
            await self._run_to_its_end()
        finally:
            ending = [keeping] if self._pausing is None else [keeping, self._pausing]
            for task in ending:
                task.cancel()
            await asyncio.gather(*ending, return_exceptions=True)

    async def _run_to_its_end(self) -> None:
        """Run, and however the run ended (a stop, a signal, a sign-in that
        was refused, a failure), let a refresh of the sign-in end before the
        daemon does (_let_refreshes_end). While the local state is still
        kept: its heartbeat goes on, and a stop asked for again is not taken
        (_do_as_asked)."""
        try:
            await self._run()
        finally:
            await self._let_refreshes_end()

    async def _let_refreshes_end(self) -> None:
        """Wait for each refresh of the sign-in that is under way, the
        machine's own or a chat's, before the daemon ends.

        The platform replaces the refresh token as it answers a refresh,
        and only that answer holds the new pair. The task that waits for it
        outlives the session that began it (_get_access_token), but not the
        process: when `start` returns, the event loop closes and cancels
        what is left. An answer lost so leaves the keychain a refresh token
        that is used up, and the next start has to be signed in again.

        For as long as an exchange may take and no longer
        (_refresh_end_seconds): one that is never answered holds the stop
        that long, and is then lost as it would have been. A refresh that
        has sent nothing ends at once (_refresh_access_token), so the wait
        is for an answer alone.

        A chat's session ends without waiting. It keeps none of its own:
        its refresh is the machine's daemon's to wait for, which runs on."""
        under_way = {refresh for refresh in self._refreshes if not refresh.done()}
        if not under_way:
            return
        seconds = self._refresh_end_seconds()
        logger.info(
            "Stopping once the sign-in's refresh has been answered, or after %.3g s", seconds
        )
        _, unanswered = await asyncio.wait(under_way, timeout=seconds)
        if unanswered:
            logger.warning(
                "The sign-in's refresh was not answered within %.3g s; stopping without it. %s",
                seconds,
                _RETRY_MAY_BE_REFUSED,
            )

    def ending(self) -> None:
        """Said by whatever is about to cancel the run from outside
        (`start`, on its service manager's signal): it is ending from now.
        The cancel itself is only seen once the session has closed."""
        self._end_from_here()

    def _end_from_here(self) -> None:
        """The run is ending, from now: a stop was taken, or its clean-up
        began. The first of them is the one that counts."""
        if not self._ending:
            self._ending_since = time.monotonic()
        self._ending = True

    def _refresh_end_seconds(self) -> float:
        """How long the end of the daemon waits for a refresh of the
        sign-in: the time an exchange may take, and less where what is
        stopping the daemon ends its process sooner than that.

        Where something does, its time runs from the stop and not from
        this wait, and the stop may have used some of it already (requests
        that were drained, chats that were closed). That comes off the
        wait, down to none: a process ended in the middle of it would lose
        the answer all the same, and its last state with it."""
        if self._stop_was_asked_here:
            limit = ASKED_REFRESH_END_SECONDS
        elif os.environ.get("AUTOGPT_SHIM_SUPERVISOR") == "launchd":
            limit = LAUNCHD_REFRESH_END_SECONDS
        else:
            return REFRESH_END_SECONDS
        since = self._ending_since
        spent = 0.0 if since is None else time.monotonic() - since
        return max(0.0, limit - spent)

    async def _keep_local_state(self, state: DaemonState) -> None:
        """Write the machine's state when it changes and on its heartbeat,
        and do what this computer's other programs ask through it."""
        while True:
            await asyncio.sleep(TICK_SECONDS)
            try:
                limits = self._command_handler._concurrency
                running, waiting, load = limits.snapshot()
                state.set_command_load(running, waiting, load, limits.max_cpu_percent)
                await self._do_as_asked(state, await state.tick())
            except Exception:
                logger.warning("Keeping the local state failed; trying again", exc_info=True)

    async def _do_as_asked(self, state: DaemonState, asked: Asked) -> None:
        """A stop ends `start` as its service manager's signal does, and
        one asked for only if nothing is using this computer is the
        daemon's to decide (_stop_if_idle). A pause closes the connection
        and the chats, and none is made until the pause is taken away: the
        daemon keeps running meanwhile, so that whatever started it
        needn't start it again."""
        # Once: a stop asked for again, or one that comes while the run is
        # ending for another reason, would cancel its clean-up (the chats'
        # stop, the audit log's last record) part way. A run a signal has
        # cancelled is ending too, before it says so: its session is still
        # letting its requests end.
        run = self._run_task
        if run is not None and not self._ending and not run.cancelling():
            if asked.stop:
                self._end_from_here()
                self._stop_was_asked_here = True
                run.cancel()
            elif asked.if_idle is not None:
                self._stop_if_idle(state, asked.if_idle, run)
        if asked.paused == self._paused:
            return
        self._paused = asked.paused
        self._pause_changed.set()
        if not asked.paused:
            logger.info("Resumed: connecting again")
            state.set(CONNECTING)
            self._resumed.set()
            return
        logger.info("Paused: no connection is kept until it is resumed")
        self._resumed.clear()
        state.set(PAUSED)
        # At once, with nothing waited for: what the machine's connection
        # and the chats are doing is cancelled the moment the pause is on,
        # as it is when a session is revoked. A command that went on
        # running while the connections closed, for seconds, ran on a
        # computer whose state said paused.
        # The machine's own requests are only cancelled here. The session
        # that is closing waits for them and clears its own counts as it
        # ends (_run_session): done from the pause's task, later, that would
        # clear the counts of a session a resume had started meanwhile.
        self._cancel_dispatch_requests()
        chats = self._cancel_children()
        # The chats are the pause's from here on, to close and to wait for,
        # and no longer among the machine's: a connection that a resume
        # makes before they have ended must not find one that only looks as
        # if it ran, and answer for it that the chat is active.
        for session_id, active, _ in chats:
            if self._child_sessions.get(session_id) is active:
                del self._child_sessions[session_id]
        # In tasks of their own: closing the connections and waiting for the
        # cancelled chats to end takes seconds, and the state's heartbeat is
        # this task's.
        ending = asyncio.ensure_future(self._close_paused_chats(chats, self._paused_chats_ending))
        ending.add_done_callback(_retrieve_outcome)
        self._paused_chats_ending = ending
        self._pausing = asyncio.ensure_future(self._close_for_a_pause(ending))
        self._pausing.add_done_callback(_retrieve_outcome)

    def _stop_if_idle(self, state: DaemonState, ask: IdleStop, run: asyncio.Task[Any]) -> None:
        """Stop as for a stop if nothing is using this computer, and say no
        if something is.

        The daemon's own to decide, here on its loop: what it says of
        itself in its file is written a moment after the fact, and a
        program that read "idle" there and then stopped the daemon cut off
        a request that had begun in between. With nothing awaited between
        the look at what is under way and the refusal of whatever comes
        next: a request that arrives from here on is refused unserved
        (_on_frame), and not started only for the stop to cut it off. A
        refresh of the sign-in likewise: one that had not begun when the
        look was taken sends nothing from here on (_refresh_access_token).

        Either answer names the ask: a no at once (DaemonState.decline),
        and a yes in the daemon's last word, when it has stopped
        (DaemonState.accept)."""
        if not state.stands(ask):
            # Its asker waits no longer, and would take a stop for none of
            # its asking.
            logger.info("A stop asked for if nothing is using this computer came too late")
            return
        if not self._quiet_for(ask.quiet):
            logger.info(
                "Not stopping, as was asked if nothing is using this computer: it is in use"
            )
            state.decline(ask)
            return
        logger.info("Stopping, as was asked if nothing is using this computer")
        self._stopping_idle = True
        self._end_from_here()
        # Its yes, which its last word gives once it has stopped: the asker
        # takes no other end of this daemon for one.
        state.accept(ask)
        run.cancel()

    def _quiet_for(self, seconds: float) -> bool:
        """Whether nothing is using this computer: no request is under
        way, the machine's own or a chat's, none ended within `seconds`,
        no chat that a pause cancelled is still ending, and no refresh of
        the sign-in is under way or waits to be stored.

        A request counts until it has ended, and not only until its
        session let go of it: one held up in a thread for longer than a
        closing session waits (a file on a folder of the network that has
        stopped answering) is still changing this computer.

        A refresh of the sign-in counts from its first step to its last.
        While one is under way (the refresh lock, which the chats'
        sessions share), the platform may have replaced the refresh token
        already, and only the answer on its way holds the new pair: the
        task that waits for it ends with the process. And a pair that
        came and could not be stored is in this process alone
        (_holding_unsaved_tokens). Stopped at either, the next start would
        find a refresh token the platform has used up.

        One that has been asked for and has not taken the lock yet (its
        task has not run) does not count, and needn't: it sends nothing
        once the stop is decided (_refresh_access_token)."""
        if self._requests_not_ended:
            return False
        if self._token_refresh_lock.locked() or self._holding_unsaved_tokens():
            return False
        if self._has_work() or any(
            not active.task.done() and active.daemon._has_work()
            for active in self._child_sessions.values()
        ):
            return False
        ending = self._paused_chats_ending
        if ending is not None and not ending.done():
            return False
        ended = self._last_request_ended
        return ended is None or time.monotonic() - ended >= seconds

    def _has_work(self) -> bool:
        """Whether a request of this session is queued or running, or it
        is recording."""
        return (
            self._pending_requests > 0
            or bool(self._dispatch_tasks)
            or self._recording_handler._active_recording_id is not None
        )

    async def _close_paused_chats(
        self,
        chats: tuple[tuple[str, _ActiveChild, Any], ...],
        earlier: asyncio.Future[None] | None,
    ) -> None:
        """Close the chats a pause cancelled and wait for them to end, and
        for those of a pause before it that still are: paused, resumed and
        paused again within the time a chat takes to end, the first pause's
        chats would otherwise be waited for by nothing."""
        if earlier is None or earlier.done():
            await self._close_and_drain_children(chats)
        else:
            await asyncio.gather(self._close_and_drain_children(chats), asyncio.wait({earlier}))

    async def _close_for_a_pause(self, chats_ending: asyncio.Future[None]) -> None:
        """Close the machine's connection, and wait for the chats, whose
        work the pause has cancelled already, to be closed and to end. The
        chats closed are the ones there were when the pause came: none
        starts while it is on (_start_child_session), and one that starts
        after a resume, on the new connection, is not among them."""
        await asyncio.gather(_close_quietly(self._ws), chats_ending)

    async def _wait_to_reconnect(self, delay: float) -> bool:
        """Wait `delay` before the next connect. A pause or a resume ends
        the wait, and is said by the answer: a computer that was resumed
        connects now, not when a delay from before the pause runs out. One
        that came while the session before this wait was still closing
        counts as well: it is forgotten when the next session starts
        (_run), not here."""
        if self._local_state is None:
            await asyncio.sleep(delay)
            return False
        try:
            async with asyncio.timeout(delay):
                await self._pause_changed.wait()
        except TimeoutError:
            return False
        return True

    def _report(self, phase: str | None = None, **said: Any) -> None:
        """Tell this computer's other programs where the machine's
        connection stands. Not while paused: what a connection does as it
        closes isn't the state then."""
        if self._local_state is not None and not (self._paused and phase is not None):
            self._local_state.set(phase, **said)

    def _report_the_session_over(self) -> None:
        """Say that the connection is no longer there as soon as it isn't,
        and not once what it was doing has been waited for: with requests
        under way that takes seconds, and the state went on saying
        `connected` to `status` and to the tray meanwhile. Where it ended
        for good, the reason is the state at once. A pause's state is its
        own (_report), and a daemon that is stopping says so when it has."""
        if self._disable_reconnect:
            if self.ended_why is not None:
                self._report(STOPPED, why=self.ended_why)
        elif self._running:
            self._report(CONNECTING)

    async def _run(self) -> None:
        try:
            # Fail closed on incomplete preview capabilities and missing OS
            # permissions before opening the WebSocket.
            await self._preflight_or_raise()
            if not self._control_mode:
                # A session is jailed to allowed_root, which the shim creates
                # on first run (CROSS_PLATFORM.md), as `doctor` does: in a
                # thread, as a folder on a stalled mount would hold the event
                # loop every session shares, and for a bounded time, in a
                # thread that doesn't keep the shim from stopping
                # (folder_checks).
                root = self.config.allowed_root
                try:
                    await self._folder_checks.run(
                        root,
                        lambda: root.mkdir(parents=True, exist_ok=True),
                        deadline=asyncio.get_running_loop().time() + FOLDER_CHECK_SECONDS,
                    )
                except FolderCheckTimeout as exc:
                    # A share that is away can come back: a restart tries again.
                    raise DaemonPreflightError(
                        f"allowed_root {root} did not answer within "
                        f"{FOLDER_CHECK_SECONDS:g} s: is it on a share that is away?",
                        transient=True,
                    ) from exc
                except OSError as exc:
                    raise _allowed_root_failure(root, exc) from exc
            if self._manage_audit_lifecycle:
                await self._audit_shim_start()
        except BaseException:
            # On macOS the preflight starts cua-driver to check its grants,
            # and the finally below, which stops it, isn't reached from here.
            self._end_the_grants_check()
            await self._computer_handler.close()
            raise
        self._running = True
        attempt = 0
        self._report(CONNECTING)
        try:
            while self._running:
                self._session_up_at = None
                self._connection_opened = False
                if self._paused:
                    # Until the pause is taken away, or the daemon is told
                    # to stop, which wakes this as well: whichever it was,
                    # the loop is not gone round again without a wait.
                    await self._resumed.wait()
                    attempt = 0
                    if self._stop_asked:
                        break
                    continue
                # From here on a pause or a resume is news for the wait
                # that follows this session (_wait_to_reconnect).
                self._pause_changed.clear()
                try:
                    await self._session()
                except asyncio.CancelledError:
                    raise
                except DaemonAuthenticationError as exc:
                    logger.error("Authentication rejected; will not auto-reconnect: %s", exc)
                    self._disable_reconnect = True
                    self._running = False
                    raise
                except KeychainNotUpError:
                    # Retrying here would find the same backend; a new
                    # process looks again.
                    self._running = False
                    raise
                except ProtocolVersionMismatch as exc:
                    # Refuse to retry: a hot-reconnect loop against an
                    # incompatible platform just spams logs and burns rate
                    # limits. Operator must restart the shim after upgrading
                    # one side.
                    logger.error(
                        "Protocol version mismatch (shim=%s platform=%s). "
                        "Will not auto-reconnect; restart the shim after "
                        "upgrading. Hint: %s",
                        exc.shim_max,
                        exc.platform_max,
                        exc.hint,
                    )
                    self._disable_reconnect = True
                    self.ended_why = "outdated"
                    break
                except Exception as exc:
                    if self._disable_reconnect:
                        # run() returns normally next (`start` exits 0, so no
                        # supervisor restarts it), leaving this log as the only
                        # record of why.
                        logger.error("Not reconnecting: %s", exc)
                        break
                    if not self._running:
                        break
                    if self._paused:
                        # Closed to pause, which is no failed connect.
                        continue
                    if self._session_was_stable():
                        # The drop ended a working session, not a run of failed
                        # connects, so reconnect promptly.
                        attempt = 0
                    if not self._pause_changed.is_set():
                        # Not after a resume that came while this session was
                        # closing: the next connect is made at once, and "can't
                        # reach AutoGPT" is not what is happening.
                        self._report(CONNECTING, why="retrying")
                    delay = self._backoff_delay(attempt)
                    if (
                        not self._connection_opened
                        and _nothing_answered(exc)
                        and self._platform_is_on_this_computer()
                    ):
                        delay = min(delay, self._unanswered_delay())
                    logger.warning(
                        "Disconnected (%s). Reconnecting in %.1fs (attempt %d)",
                        exc,
                        delay,
                        attempt + 1,
                    )
                    attempt = 0 if await self._wait_to_reconnect(delay) else attempt + 1
                else:
                    if not self._running or self._disable_reconnect:
                        break
                    if self._paused:
                        continue
                    # A clean close (1000, 1001) counts as any other: one right
                    # after HELLO_ACK is a failed connect, and the delay grows.
                    if self._session_was_stable():
                        attempt = 0
                    if not self._pause_changed.is_set():
                        # Not after a resume that came while this session was
                        # closing: the next connect is made at once, and "can't
                        # reach AutoGPT" is not what is happening.
                        self._report(CONNECTING, why="retrying")
                    delay = self._backoff_delay(attempt)
                    logger.warning(
                        "Connection closed cleanly. Reconnecting in %.1fs (attempt %d)",
                        delay,
                        attempt + 1,
                    )
                    attempt = 0 if await self._wait_to_reconnect(delay) else attempt + 1
        finally:
            self._end_from_here()
            if self._control_mode:
                await self._shutdown_children()
            await self._command_handler.close()
            self._end_the_grants_check()
            await self._computer_handler.close()
            if self._manage_audit_lifecycle:
                await self._audit_shim_stop("graceful")

    async def stop(self) -> None:
        self._running = False
        # A paused run waits for this, and then finds that it is to stop:
        # also one told so before it had begun to wait, which makes itself
        # running again as it starts.
        self._stop_asked = True
        self._resumed.set()
        if self._control_mode:
            await self._shutdown_children()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass

    async def _audit_shim_start(self) -> None:
        if self._shim_start_logged:
            return
        try:
            await self.audit.shim_start(self.machine_id)
            self._shim_start_logged = True
        except OSError as exc:
            raise _audit_storage_failure(
                "Mandatory audit log rejected its initial SHIM_START record", exc
            ) from exc
        except Exception as exc:
            raise DaemonPreflightError(
                "Mandatory audit log rejected its initial SHIM_START record"
            ) from exc

    async def _audit_shim_stop(self, reason: str) -> None:
        if self.audit is None or not self._shim_start_logged:
            return
        try:
            await self.audit.shim_stop(reason)
        except Exception:
            logger.debug("SHIM_STOP audit emit failed", exc_info=True)

    # ── Connection lifecycle ──────────────────────────────────────────────

    def _session_was_stable(self) -> bool:
        """Whether the session that just ended got through its handshake and
        stayed up STABLE_SESSION_SECONDS: a working session, after which the
        reconnect backoff starts over, rather than a failed connect."""
        return (
            self._session_up_at is not None
            and asyncio.get_running_loop().time() - self._session_up_at >= STABLE_SESSION_SECONDS
        )

    def _backoff_delay(self, attempt: int) -> float:
        """Per docs/PROTOCOL.md Reconnection: 2^attempt * 1s, capped at 60s,
        plus 0-5s jitter."""
        cap = self.config.reconnect_max_delay
        # ldexp scales by 2**attempt with no exponent cap, so even a tiny base
        # reaches the cap (one at 2**32 left a base below cap / 2**32 retrying
        # every few milliseconds). A result past the largest float is past
        # the cap too.
        try:
            base = min(math.ldexp(self.config.reconnect_base_delay, attempt), cap)
        except OverflowError:
            base = cap
        jitter = random.uniform(0, self.config.reconnect_jitter_seconds)
        return base + jitter

    def _platform_is_on_this_computer(self) -> bool:
        """Whether the platform is at localhost or a loopback address. Only
        then is a connect nothing answered a server that is restarting here;
        a remote platform that refuses or is unreachable keeps the long
        backoff, so a fleet of shims does not come back in a storm."""
        host = (urllib.parse.urlsplit(self.config.derived_ws_url).hostname or "").rstrip(".")
        if host == "localhost" or host.endswith(".localhost"):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def _unanswered_delay(self) -> float:
        """The longest wait after a connect that nothing answered
        (_nothing_answered): reconnect_unanswered_max_delay, plus the same
        jitter, so a fleet that finds the platform back still does not arrive
        in one moment."""
        return self.config.reconnect_unanswered_max_delay + random.uniform(
            0, self.config.reconnect_jitter_seconds
        )

    async def _session(self) -> None:
        url = self._connect_url()
        token = await self._get_access_token(refresh_on_fail=False)
        if self._paused:
            # Paused while the sign-in was looked up, which can take a
            # while (a keychain, a refresh): no connection is made for it.
            return
        self._ensure_credential_scope()
        if not token:
            raise NoSignInError(
                "No credentials for this deployment. Run `autogpt-shim auth` "
                "with the same deployment configuration before starting."
            )
        self._report(signed_in=True)
        headers = self._auth_headers(token)
        self._connection_token = token
        try:
            async with CredentialBoundConnect(
                url,
                additional_headers=headers,
                ping_interval=20,
                ping_timeout=10,
                max_size=MAX_WEBSOCKET_MESSAGE_BYTES,
                logger=_websocket_logger,
            ) as ws:
                await self._run_session(ws)
        except websockets.exceptions.InvalidStatus as exc:
            status_code = getattr(exc.response, "status_code", None)
            if status_code == 403:
                raise DaemonAuthenticationError(
                    "WebSocket session access was denied (HTTP 403); token refresh was "
                    "not attempted. If this computer signed in before the Local PC "
                    "permission existed, run `autogpt-shim auth` again."
                ) from exc
            if status_code != 401:
                raise
            # A 401 may mean the access token expired. Refresh exactly once;
            # authorization denials (403) never rotate credentials.
            if self._paused:
                # Paused while the first attempt was refused: no refresh,
                # and no second attempt, until the pause is taken away.
                return
            logger.info("401 on WebSocket upgrade — refreshing token and retrying once")
            token = await self._get_access_token(
                refresh_on_fail=True,
                rejected_token=token,
            )
            if self._paused:
                return
            self._ensure_credential_scope()
            if not token:
                raise DaemonAuthenticationError(
                    "WebSocket authentication failed and the single token refresh failed"
                ) from exc
            headers = self._auth_headers(token)
            self._connection_token = token
            try:
                async with CredentialBoundConnect(
                    url,
                    additional_headers=headers,
                    ping_interval=20,
                    ping_timeout=10,
                    max_size=MAX_WEBSOCKET_MESSAGE_BYTES,
                    logger=_websocket_logger,
                ) as ws:
                    await self._run_session(ws)
            except websockets.exceptions.InvalidStatus as retry_exc:
                retry_status = getattr(retry_exc.response, "status_code", None)
                if retry_status in (401, 403):
                    raise DaemonAuthenticationError(
                        "WebSocket authentication remained denied after one refresh "
                        f"(HTTP {retry_status})"
                    ) from retry_exc
                raise

    async def _run_session(self, ws) -> None:
        if self._paused:
            # Paused while this connection was being made: it is closed unused.
            return
        self._ws = ws
        self._connection_opened = True
        self._session_started_at = now_ts()
        if self._control_mode and self._directory_browser is not None:
            await self._stop_the_last_connections_chats()
            self._directory_browser.reset()
            self._connection_id = None
        # Closed to say HELLO again, the last connection refused requests from
        # then on; on the machine's, the chats it would have cut off have just
        # been stopped.
        self._reconnecting = False
        # Reset per-session counters so reconnects don't carry over.
        self._in_flight = 0
        self._queue_depth = 0
        self._pending_requests = 0
        if self.audit is not None:
            try:
                await self.audit.ws_connected(self._connect_url())
            except Exception:
                logger.debug("WS_CONNECTED audit emit failed", exc_info=True)
        disconnect_reason = "clean_exit"
        try:
            try:
                await self._handshake(ws)
            except Exception as exc:
                disconnect_reason = f"handshake_failed: {exc.__class__.__name__}"
                raise
            self._session_up_at = asyncio.get_running_loop().time()
            self._report(CONNECTED)
            # Start the periodic STATUS ticker AFTER handshake — we want
            # max_concurrent from HELLO_ACK before announcing capacity.
            self._status_task = asyncio.create_task(self._status_ticker(ws))
            if self._control_mode:
                self._child_reaper_task = asyncio.create_task(self._child_reaper(ws))
            if self._access_expires_at is not None:
                self._token_renewal_task = asyncio.create_task(
                    self._token_renewal(ws, self._access_expires_at)
                )
            left_out = self._hello_left_out
            if left_out is not None and left_out.until is not None:
                self._hello_again_task = asyncio.create_task(
                    self._hello_again_once_computer_use_can_be_offered(ws, left_out)
                )
            try:
                async for raw in ws:
                    await self._on_frame(ws, raw)
                    if self._disable_reconnect:
                        break
                self._report_the_session_over()
            except websockets.exceptions.ConnectionClosed as exc:
                # Translate fatal application close codes into the
                # _disable_reconnect flag so run() doesn't loop on us.
                code = exc.rcvd.code if exc.rcvd is not None else None
                label = _CLOSE_CODE_LABELS.get(code or -1, "unknown")
                disconnect_reason = f"ws_closed_{code}_{label}"
                if code in _FATAL_CLOSE_CODES:
                    logger.warning(
                        "WebSocket closed with fatal code %s (%s); will not auto-reconnect.",
                        code,
                        label,
                    )
                    self._disable_reconnect = True
                    self.ended_why = self.ended_why or _ENDED_WHY.get(code or -1)
                    # As for a SESSION_REVOKED frame: the session's requests
                    # and the machine's chats stop now, not once the record
                    # below is written.
                    cancelled = self._cancel_dispatch_requests()
                    chats = self._stop_chats_at_once()
                    self._report_the_session_over()
                    await self._audit_session_revoked(
                        reason=label.lower(),
                        source="ws_close_code",
                        close_code=code,
                    )
                    await chats
                    await self._drain_dispatch_tasks(cancelled)
                else:
                    if code == WS_CLOSE_ACCESS_TOKEN_EXPIRED:
                        logger.info(
                            "The platform closed the connection because the access "
                            "token ran out; reconnecting with a refreshed one."
                        )
                    self._report_the_session_over()
                raise
            except Exception as exc:
                disconnect_reason = f"loop_error: {exc.__class__.__name__}"
                raise
        finally:
            # The session's own tasks are told to stop at once, with nothing
            # awaited: the STATUS ticker so that it doesn't fight us for the
            # dying WS, and all of them so that a stop of the daemon that
            # lands during the waits below leaves none of them running.
            own = [
                task
                for task in (
                    self._status_task,
                    self._child_reaper_task,
                    self._hello_again_task,
                    self._token_renewal_task,
                )
                if task is not None
            ]
            self._status_task = self._child_reaper_task = self._hello_again_task = None
            self._token_renewal_task = None
            self._access_expires_at = None
            self._reauth_waiters.clear()
            for task in own:
                task.cancel()
            try:
                await self._cancel_dispatch_tasks()
                # Each waited for through cancel_and_wait: a stop of the
                # daemon that lands during the wait is the daemon's, not the
                # task's.
                for task in own:
                    await cancel_and_wait(task)
            finally:
                # Whatever cut those waits short, the session is over, and
                # its record says so: a stop that landed there used to be
                # swallowed, and now that it is the daemon's it must not
                # take the session's last record with it.
                self._ws = None
                self._session_started_at = None
                if self.audit is not None:
                    try:
                        await self.audit.ws_disconnected(disconnect_reason)
                    except Exception:
                        logger.debug("WS_DISCONNECTED audit emit failed", exc_info=True)

    async def _stop_status_ticker(self) -> None:
        if self._status_task is not None:
            ticker, self._status_task = self._status_task, None
            await cancel_and_wait(ticker)

    async def _cancel_dispatch_tasks(self) -> None:
        await self._drain_dispatch_tasks(self._cancel_dispatch_requests())

    def _cancel_dispatch_requests(self) -> tuple[asyncio.Task[None], ...]:
        """Cancel the session's requests, without waiting for them. A change
        still waiting for a worker thread is refused first, so it can't start
        before its task takes in the cancel (handlers.work_refused)."""
        tasks = tuple(self._dispatch_tasks)
        for task in tasks:
            refused = self._work_refused.get(task)
            if refused is not None:
                refused.set()
            task.cancel()
        return tasks

    def _forget_work_refused(self, task: asyncio.Task[None]) -> None:
        self._work_refused.pop(task, None)

    async def _drain_dispatch_tasks(self, tasks: tuple[asyncio.Task[None], ...]) -> None:
        """Wait up to DISPATCH_DRAIN_SECONDS for cancelled requests to stop,
        then let go of any still running and clear the session's counters."""
        if tasks:
            _, running = await asyncio.wait(tasks, timeout=DISPATCH_DRAIN_SECONDS)
            if running:
                logger.warning(
                    "%d request(s) still running in a thread that can't be stopped; "
                    "they finish on their own, and their replies are not sent",
                    len(running),
                )
        self._dispatch_generation += 1
        self._dispatch_tasks.clear()
        self._waiting_commands.clear()
        self._pending_requests = 0
        self._queue_depth = 0
        self._in_flight = 0

    def _connect_url(self) -> str:
        session_id = (self.config.session_id or "").strip()
        base = self.config.derived_ws_url.rstrip("/")
        return f"{base}/{urllib.parse.quote(session_id, safe='')}" if session_id else base

    @staticmethod
    def _auth_headers(token: str | None) -> dict[str, str]:
        if not token:
            return {}
        return {"Authorization": f"Bearer {token}"}

    async def _get_access_token(
        self,
        *,
        refresh_on_fail: bool,
        rejected_token: str | None = None,
    ) -> str | None:
        self._ensure_credential_scope()
        if not refresh_on_fail:
            return await self._read_access_token()
        # In a task of its own, which stopping this session (its task
        # cancelled, _stop_child_session) leaves running: the platform may
        # have rotated the refresh token already, and only the exchange's
        # answer holds the new pair. The task holds the refresh lock until it
        # ends, so no other session sends the used-up token meanwhile.
        refresh = asyncio.ensure_future(self._refresh_access_token(rejected_token))
        refresh.add_done_callback(_retrieve_outcome)
        # Kept where the machine's daemon finds it at its end, which waits
        # for the answer (_let_refreshes_end): nothing else outlives this
        # session and knows of the task.
        under_way = (self._machine_daemon or self)._refreshes
        under_way.add(refresh)
        refresh.add_done_callback(under_way.discard)
        return await asyncio.shield(refresh)

    async def _refresh_access_token(self, rejected_token: str | None) -> str | None:
        async with self._token_refresh_lock:
            if not self._may_send_a_refresh() and not self._holding_unsaved_tokens():
                # Before the waits below, so that a refresh under a daemon
                # that is ending takes no turn it has no use for. The look
                # that counts is the one made once those waits are over
                # (OAuthFlow.refresh_token's `may_send`). Not where a pair
                # waits to be stored: storing it sends nothing, and a
                # daemon that is ending is its last chance to be kept.
                raise TokenRefreshUnavailableError(_STOPPING_NOT_REFRESHED)
            try:
                # The lock above is this process's. The stored sign-in's turn
                # is every process's for the record, so the look below and
                # the refresh after it are one step for them all.
                async with self._stored_sign_in_turn():
                    # Another machine/session socket, or another process, may
                    # already have rotated the refresh family while this
                    # connection was receiving its 401: its pair is used, and
                    # no exchange is sent.
                    current_token = await self._read_access_token()
                    if (
                        # Not where a pair waits to be stored: the way out
                        # below would leave it waiting, and a daemon that
                        # is ending has no later refresh to store it in.
                        not self._holding_unsaved_tokens()
                        and rejected_token is not None
                        and current_token is not None
                        and current_token != rejected_token
                    ):
                        return current_token
                    from .auth import OAuthFlow

                    flow = OAuthFlow(
                        self.config, self.token_store, may_send=self._may_send_a_refresh
                    )
                    await flow.refresh_token()
                if self.audit is not None:
                    try:
                        await self.audit.token_refreshed()
                    except Exception:
                        logger.debug("TOKEN_REFRESHED audit emit failed", exc_info=True)
                return await self._read_access_token()
            except (DaemonAuthenticationError, KeychainUnavailableError, KeychainNotUpError):
                # A read's own errors: a keychain gone since the refresh
                # stored the new pair is waited for, not a sign-in to redo.
                raise
            except CredentialScopeError as exc:
                raise DaemonAuthenticationError(str(exc)) from None
            except RefreshNotSentError:
                raise TokenRefreshUnavailableError(_STOPPING_NOT_REFRESHED) from None
            except SignInBusyError as exc:
                # Another process kept the stored sign-in's turn past this
                # one's wait. Nothing was exchanged: it can clear on its own.
                raise KeychainUnavailableError(f"{exc} Retrying.") from None
            except (keyring.errors.NoKeyringError, keyring.errors.InitError) as exc:
                raise self._keychain_not_up(exc) from None
            except keyring.errors.KeyringError as exc:
                # Reading the refresh token or storing the new pair failed: a
                # keychain that locked, say, which can clear on its own.
                raise KeychainUnavailableError(
                    f"The OS keychain could not be used during a token refresh "
                    f"({type(exc).__name__}); it may be locked. Retrying."
                ) from None
            except _REFRESH_NEVER_SENT as exc:
                raise TokenRefreshUnavailableError(
                    f"The token endpoint could not be reached ({type(exc).__name__}); retrying."
                ) from None
            except httpx.TransportError as exc:
                # The request was on its way or sent: whether the platform
                # took it, and replaced the refresh token, can't be told.
                raise TokenRefreshUnavailableError(
                    f"The token endpoint's answer did not arrive ({type(exc).__name__}); "
                    f"retrying. {_RETRY_MAY_BE_REFUSED}"
                ) from None
            except ExchangeTimeoutError:
                # Like a read that timed out: the answer never came.
                raise TokenRefreshUnavailableError(
                    f"The token endpoint did not answer in time; retrying. {_RETRY_MAY_BE_REFUSED}"
                ) from None
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                # 408: the server gave up waiting for the request, so it never
                # read the refresh token.
                if status in (408, 429) or status >= 500:
                    raise TokenRefreshUnavailableError(
                        f"The token endpoint answered {status}; retrying."
                    ) from None
                logger.warning(
                    "Token refresh was refused (HTTP %s). Run `autogpt-shim auth` again.", status
                )
                return None
            except Exception as exc:
                if self._holding_unsaved_tokens():
                    # Storing a pair the exchange returned failed some other
                    # way (Windows' CredWrite raises its own error).
                    raise KeychainUnavailableError(
                        f"The OS keychain could not store the refreshed sign-in "
                        f"({type(exc).__name__}); it is kept for the next try. Retrying."
                    ) from None
                logger.warning(
                    "Token refresh failed. Check the deployment configuration and OS keychain, "
                    "then run `autogpt-shim auth` again."
                )
                return None

    def _may_send_a_refresh(self) -> bool:
        """Whether a refresh of the sign-in may send its request: not once
        the machine's daemon is ending.

        An answer that came once the process had gone would leave the
        keychain a refresh token the platform has used up. A stop asked for
        if nothing is using this computer got its yes because no refresh
        held the lock (_quiet_for), so one that takes it afterwards (asked
        for in that same step, or by a chat's connection before the stop
        reached it) must send nothing. Any other stop waits for an answer
        only as long as it can (_let_refreshes_end), so nothing is sent for
        it either.

        Asked twice: on taking the lock, and again at the last step before
        the request (OAuthFlow.refresh_token). Between the two a refresh
        waits for the stored sign-in's turn, which another process may
        hold, and for the keychain to be read, and a stop that is decided
        meanwhile must find the request unsent. One sent late in a stop
        would have only what is left of the stop's wait to be answered in.

        A refusal is said as an endpoint that couldn't be reached is
        (TokenRefreshUnavailableError), and not as a sign-in the platform
        refused, which signs this computer out: the stored sign-in is as
        good as it was."""
        return not (self._machine_daemon or self)._ending

    def _stored_sign_in_turn(self) -> contextlib.AbstractAsyncContextManager[None]:
        """The stored sign-in's turn across processes
        (KeychainTokenStore.turn); a store of another kind has none."""
        if isinstance(self.token_store, KeychainTokenStore):
            return self.token_store.turn()
        return contextlib.nullcontext()

    def _holding_unsaved_tokens(self) -> bool:
        """Whether a refresh exchange went through but its new pair isn't
        stored yet (OAuthFlow.refresh_token). The keychain then holds a
        refresh token the platform has used up, so a restart, or a stop that
        asks for `autogpt-shim auth`, would lose the sign-in: the refresh is
        retried in this process instead."""
        return getattr(self.token_store, "unsaved_refresh", None) is not None

    def _keychain_not_up(self, exc: Exception) -> KeychainNotUpError | KeychainUnavailableError:
        """KeychainNotUpError, for a new process to look for the keychain
        again, unless a refreshed pair waits to be stored, which a new
        process wouldn't have."""
        if self._holding_unsaved_tokens():
            return KeychainUnavailableError(
                f"The OS keychain could not be used ({type(exc).__name__}) while a refreshed "
                "sign-in waits to be stored; it is kept for the next try. Retrying."
            )
        return _keychain_not_up_yet(exc)

    async def _answered_by_the_keychain(self, reading: Awaitable[_T]) -> _T:
        """Wait for a read of the keychain. Where it takes longer than a
        keychain that answers by itself, the machine's daemon says that the
        keychain is what it waits for, until it has answered: macOS asks on
        the screen before a build reads the sign-in another build stored,
        and the state said "Connecting" for as long as that took."""
        state = self._local_state
        if state is None:
            return await reading
        read = asyncio.ensure_future(reading)
        try:
            done, _waiting = await asyncio.wait({read}, timeout=KEYCHAIN_SAID_AFTER_SECONDS)
            if done:
                return read.result()
            state.waits_for_the_keychain(True)
            try:
                return await read
            finally:
                state.waits_for_the_keychain(False)
        except asyncio.CancelledError:
            read.cancel()
            raise

    async def _read_access_token(self) -> str | None:
        self._ensure_credential_scope()
        try:
            token = await self._answered_by_the_keychain(self.token_store.get_access_token())
        except CredentialScopeError as exc:
            raise DaemonAuthenticationError(str(exc)) from None
        except (keyring.errors.NoKeyringError, keyring.errors.InitError) as exc:
            raise self._keychain_not_up(exc) from None
        except Exception as exc:
            raise KeychainUnavailableError(
                f"The OS keychain could not be read ({type(exc).__name__}); "
                "it may still be locked. Retrying."
            ) from None
        self._ensure_credential_scope()
        return token

    def _ensure_credential_scope(self) -> None:
        try:
            self._credential_scope.ensure_matches(self.config)
            if (
                isinstance(self.token_store, KeychainTokenStore)
                and self.token_store.scope != self._credential_scope
            ):
                raise CredentialScopeError(
                    "Stored credentials belong to different OAuth configuration. "
                    "Run `autogpt-shim auth` with the intended deployment configuration."
                )
        except CredentialScopeError as exc:
            raise DaemonAuthenticationError(str(exc)) from None

    # ── Handshake ─────────────────────────────────────────────────────────

    @staticmethod
    async def _close_failed_handshake(ws, code: int, reason: str) -> None:
        """Close after a failed handshake. The caller raises why it failed
        next, which a close that fails must not replace."""
        try:
            await ws.close(code=code, reason=reason)
        except Exception:
            logger.debug("ws.close after a failed handshake failed", exc_info=True)

    async def _handshake(self, ws) -> HelloAckMessage:
        hello = await self._build_hello()
        raw_hello = dump_message(hello)
        if len(raw_hello.encode("utf-8")) > MAX_WEBSOCKET_MESSAGE_BYTES:
            self._disable_reconnect = True
            await self._close_failed_handshake(ws, 4400, "HELLO payload too large")
            raise RuntimeError("HELLO payload exceeds the WebSocket message limit")
        await ws.send(raw_hello)
        try:
            async with asyncio.timeout(10.0):
                raw_ack = await ws.recv()
        except websockets.exceptions.ConnectionClosed as exc:
            received = getattr(exc, "rcvd", None)
            code = getattr(received, "code", None) or getattr(exc, "code", None)
            if code in _FATAL_CLOSE_CODES:
                self._disable_reconnect = True
                # The reason, as for one that comes once the connection is
                # up: without it `start` ended with no more than "ended".
                self.ended_why = self.ended_why or _ENDED_WHY.get(code or -1)
            raise
        try:
            ack = parse_message(raw_ack)
        except ValueError as exc:
            # pydantic's ValidationError, like a JSON or UTF-8 error, is a
            # ValueError. A control daemon fails terminally on an ACK without
            # its required fields (PROTOCOL.md → HELLO_ACK). pydantic's text
            # quotes the frame's values, so neither error carries it along.
            failure = f"Malformed HELLO_ACK: {describe_parse_failure(exc)}"
            if not self._control_mode:
                raise ValueError(failure) from None
            self._disable_reconnect = True
            await self._close_failed_handshake(ws, 4400, "Malformed HELLO_ACK")
            raise RuntimeError(failure) from None
        if not isinstance(ack, HelloAckMessage):
            raise RuntimeError(f"Expected HELLO_ACK, got {type(ack).__name__}")
        if ack.id != hello.id:
            self._disable_reconnect = True
            await self._close_failed_handshake(ws, 4400, "HELLO_ACK correlation mismatch")
            raise RuntimeError("HELLO_ACK id does not match HELLO id")
        # Honor the server's negotiated limits.
        payload = ack.payload
        expected_session_id = (self.config.session_id or "").strip()
        if expected_session_id and payload.session_id != expected_session_id:
            await self._close_failed_handshake(ws, 4403, "HELLO_ACK session mismatch")
            raise DaemonAuthenticationError(
                "HELLO_ACK session does not match the locally selected session"
            )
        if not expected_session_id and payload.session_id not in (None, ""):
            await self._close_failed_handshake(ws, 4403, "HELLO_ACK control mismatch")
            raise DaemonAuthenticationError(
                "HELLO_ACK unexpectedly bound the machine control connection to a session"
            )
        self._connection_id = payload.connection_id
        advertised_capabilities = set(hello.payload.capabilities)
        unexpected_capabilities = set(payload.granted_capabilities) - advertised_capabilities
        if unexpected_capabilities:
            self._disable_reconnect = True
            await self._close_failed_handshake(
                ws, 4400, "HELLO_ACK granted unadvertised capability"
            )
            raise RuntimeError(
                "HELLO_ACK granted capabilities the shim did not advertise: "
                + ", ".join(sorted(unexpected_capabilities))
            )
        # Negotiate wire-protocol version BEFORE applying any other limits.
        # If majors disagree we tear the WS down with 4426 and surface
        # ProtocolVersionMismatch so the run() loop disables reconnect.
        try:
            self._negotiated_version = negotiate_version(
                shim_max=PROTOCOL_VERSION,
                platform_max=payload.protocol_version,
            )
        except ProtocolVersionMismatch as exc:
            close_reason = _close_reason_json(exc.to_close_reason())
            await self._close_failed_handshake(ws, WS_CLOSE_PROTOCOL_VERSION_MISMATCH, close_reason)
            raise
        except ValueError as exc:
            self._disable_reconnect = True
            await self._close_failed_handshake(
                ws, WS_CLOSE_PROTOCOL_VERSION_MISMATCH, "Invalid platform protocol version"
            )
            raise RuntimeError("HELLO_ACK contained an invalid protocol version") from exc
        # The model fills in an omitted protocol_version as this shim's own
        # version, and an omitted session_id as null, so whether the platform
        # named them is asked separately. Every 2.x platform speaks the
        # machine-control protocol.
        if self._control_mode and (
            "session_id" not in payload.model_fields_set
            or "protocol_version" not in payload.model_fields_set
            or "directory_browse" not in payload.granted_capabilities
            or not payload.connection_id
        ):
            self._disable_reconnect = True
            await self._close_failed_handshake(
                ws,
                WS_CLOSE_PROTOCOL_VERSION_MISMATCH,
                "Machine control requires a protocol version and directory_browse",
            )
            raise RuntimeError("Platform does not support the persistent machine-control protocol")
        self.config.max_concurrent = min(
            self._local_max_concurrent,
            payload.max_concurrent,
        )
        self.config.command_timeout_seconds = min(
            self._local_command_timeout_seconds,
            payload.command_timeout_seconds,
        )
        self.config.max_file_size_bytes = min(
            self._local_max_file_size_bytes,
            payload.max_file_size_bytes,
        )
        self._granted_capabilities = frozenset(payload.granted_capabilities)
        # Only a platform that took up `command_wait` waits for a command's
        # turn as well as for the command, and says how long. To another, one
        # that waited longer than any request may for a slot would look lost.
        wait_allowed = MACHINE_WORK_WAIT_SECONDS
        if (
            "command_wait" in self._granted_capabilities
            and payload.command_wait_seconds is not None
        ):
            wait_allowed = payload.command_wait_seconds
        self.config.command_wait_seconds = min(self._local_command_wait_seconds, wait_allowed)
        # Only a platform that took up `token_refresh` answers a REAUTH; one
        # that did not sends no expiry, and the token is renewed the old way,
        # at the reconnect after the platform ends the connection for it.
        self._access_expires_at = (
            payload.access_token_expires_at
            if "token_refresh" in self._granted_capabilities
            else None
        )
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        if self._control_mode:
            # The same slots: work the old connection's sessions left running
            # keeps its slots until it ends.
            if isinstance(self._machine_work_semaphore, MachineSlots):
                self._machine_work_semaphore.set_limit(self.config.max_concurrent)
            else:
                self._machine_work_semaphore = MachineSlots(self.config.max_concurrent)
        if self._machine_daemon is None:
            # The computer's one line for commands, which its chats share.
            self._command_handler.limit_to(self.config.max_concurrent)
        # Tell the AuditWriter about the now-known session_id so subsequent
        # records get correctly attributed.
        if self.audit is not None:
            if payload.session_id:
                self.audit.set_session_id(payload.session_id)
            try:
                await self.audit.config_reloaded(payload.granted_capabilities)
            except Exception:
                logger.debug("CONFIG_RELOADED audit emit failed", exc_info=True)
        logger.info(
            "Connected. session=%s granted_capabilities=%s max_concurrent=%d "
            "timeout=%ds protocol=%s",
            payload.session_id or "control",
            payload.granted_capabilities,
            self.config.max_concurrent,
            self.config.command_timeout_seconds,
            self._negotiated_version,
        )
        return ack

    async def _build_hello(self) -> HelloMessage:
        cfg = self.config
        handler = self._computer_handler
        # Everything HELLO waits for is inside one deadline, taken here,
        # once, as a time on the loop's clock, and handed down as it is:
        # the platform closes a connection whose HELLO hasn't come in ten
        # seconds, and with it the computer's files and commands. The look
        # for the driver, the read of the desktop's display and the
        # driver's start end by `hello_by` (handlers.HELLO_DRIVER_SECONDS),
        # and the screen's size by `hello_ends`
        # (handlers.HELLO_SCREEN_SECONDS after it).
        #
        # Nothing on the way is handed to a worker thread. What HELLO asked
        # of the desktop's display went to one of the threads every
        # session's file and audit work shares, with the time it had left
        # counted from when the thread took it up: behind a queue of reads
        # held by a mount that isn't answering, the wait began late, and
        # nothing bounded the wait for the thread itself. The read of the
        # display has a thread of its own (SessionDisplay.refresh), and
        # HELLO waits for it here, on the loop, to the deadline.
        hello_by = handler.hello_deadline()
        hello_ends = hello_by + handlers.HELLO_SCREEN_SECONDS
        # What the settings turn on, apart from computer use: this looks at
        # nothing and waits for nothing.
        caps = platform_info.detect_capabilities(
            enable_shell=cfg.enable_shell,
            enable_local_llm=cfg.enable_local_llm,
            enable_hardware=cfg.enable_hardware,
            enable_recording=cfg.enable_recording,
        )
        computer_use_driver = None
        computer_use_tools: list[str] = []
        screen = None
        # Why this HELLO leaves computer use out, where it is turned on and
        # it does: the one thing the session's watch goes by (_run_session).
        left_out: _LeftOut | None = None
        if cfg.enable_computer_use:
            try:
                found = await self._computer_use_for_hello(hello_by)
            except Exception as exc:
                # Whatever asking about computer use raises is computer use
                # that is not working, and nothing more: an error here
                # failed the handshake, at every connection, and the
                # computer's files and commands with it.
                logger.warning("Asking whether computer use can be offered failed", exc_info=True)
                found = _LeftOut("not_starting", f"asking whether it can be offered failed: {exc}")
            if isinstance(found, _LeftOut):
                left_out = found
            else:
                screen = await handler.screen_size(by=hello_ends)
                # The grants were there when the driver was asked for, and a
                # check that came in while HELLO waited for it (a chat's
                # session, starting) may have found one gone: looked at once,
                # before the waits, HELLO offered computer use all the same
                # and said that it works.
                left_out = self._left_out_for_the_grants()
                if left_out is None:
                    caps.append("computer_use")
                    computer_use_driver = found.info
                    computer_use_tools = sorted(tool["name"] for tool in found.tools)
                else:
                    screen = None
            # Said with nothing waited for since the reason was read, so it
            # is the newest: a reason taken before a wait and written after
            # it went over what a check had said in between.
            if left_out is None:
                self._computer_use_works()
            else:
                self._computer_use_works(left_out.problem, left_out.detail)
        self._hello_left_out = left_out
        if self._control_mode:
            caps.append("directory_browse")
            caps.append("attach_from_parent")
        # This shim renews its access token on the open connection (REAUTH).
        caps.append("token_refresh")
        if cfg.enable_shell:
            # A command may wait here for its turn, so its result can take
            # that much longer, and one still waiting can be called off
            # (CANCEL_COMMAND).
            caps.append("command_wait")
        # Local-model routing is not wired into the platform service yet.
        local_llm_models: list[str] = []
        caps = [cap for cap in caps if cap != "local_llm"]
        # Recording advertisement: only when the capability is on. Channels are
        # what this shim can offer; routes are what this machine can interpret
        # with right now, so the platform can gate (§6).
        recording_channels: list[str] = []
        recording_routes: list[str] = []
        if "recording" in caps:
            native_channels = set(platform_info.available_recording_channels())
            recording_channels = [
                channel for channel in cfg.recording_channels if channel in native_channels
            ]
            if recording_channels:
                recording_routes = self._available_recording_routes(
                    channels=recording_channels,
                    local_llm_models=local_llm_models,
                )
            else:
                caps = [capability for capability in caps if capability != "recording"]
        self._recording_handler.set_available_channels(recording_channels)
        self._recording_handler.set_local_llm_models(local_llm_models)
        payload = HelloPayload(
            shim_version=__import__("autogpt_local_executor").__version__,
            machine_id=self.machine_id,
            display_name=cfg.display_name,
            platform=Platform(platform_info.detect_platform()),
            arch=Arch(platform_info.detect_arch()),
            screen_resolution=screen,
            capabilities=caps,
            allowed_root=None if self._control_mode else str(cfg.allowed_root),
            local_llm_models=local_llm_models,
            hardware_devices=[],
            computer_use_driver=computer_use_driver,
            computer_use_tools=computer_use_tools,
            recording_channels=recording_channels,  # type: ignore[arg-type]
            recording_routes=recording_routes,  # type: ignore[arg-type]
            protocol_version=PROTOCOL_VERSION,
        )
        return HelloMessage(id=new_id(), ts=now_ts(), payload=payload)

    @staticmethod
    def _available_recording_routes(
        *,
        channels: list[str],
        local_llm_models: list[str],
    ) -> list[str]:
        """Interpretation routes this machine can offer (see §3.1 probes).

        screenshots_to_cloud is always offered (the consent-gated fallback);
        extract_then_cloud when structured channels or OCR are present;
        local_vlm when a capable local vision model is listed. The platform
        gates its per-recording choice against this set.
        """
        from .recording.route import (
            _local_vlm_present,
            _ocr_available,
            _structured_channels_present,
        )

        routes: list[str] = ["screenshots_to_cloud"]
        if _structured_channels_present(channels) or _ocr_available():
            routes.insert(0, "extract_then_cloud")
        if _local_vlm_present(local_llm_models):
            routes.append("local_vlm")
        return routes

    # ── Frame dispatch ────────────────────────────────────────────────────

    async def _on_frame(self, ws, raw: str | bytes) -> None:
        # A computer-use call's deadline counts from here, when the frame
        # arrived: its task can start later, after other work that kept the
        # event loop busy.
        received_at = asyncio.get_running_loop().time()
        try:
            msg = parse_message(raw)
        except (ValidationError, ValueError) as exc:
            # Not pydantic's text, which quotes what the frame held: a
            # malformed computer tool call's typed text, say.
            logger.warning("Failed to parse inbound frame: %s", describe_parse_failure(exc))
            return
        if self._negotiated_version is not None and not same_major(
            msg.version, self._negotiated_version
        ):
            # PROTOCOL.md: a frame from another major is dropped and logged loudly.
            logger.error(
                "Dropped a %s frame for protocol %r; this session negotiated %s",
                type(msg).__name__,
                msg.version,
                self._negotiated_version,
            )
            return

        # PING is handled inline so a saturated semaphore can't starve keepalive.
        if isinstance(msg, PingMessage):
            try:
                await self._send_frame(ws, make_pong(msg.id))
            except Exception:
                logger.debug("Failed to send PONG", exc_info=True)
            return
        # The answer to a REAUTH goes to the renewal waiting for it, and one
        # that comes after the renewal stopped waiting goes nowhere. Not a
        # request, and not use either: taken for a request on the machine's
        # connection, it is answered with an ERROR under its id, a response
        # the platform has no request for, and that ends its side.
        if isinstance(msg, AckMessage | ErrorMessage):
            waiter = self._reauth_waiters.pop(msg.id, None)
            if waiter is not None:
                if not waiter.done():
                    waiter.set_result(msg)
                return
        # Keepalive doesn't count: an idle child session must still be reaped.
        self._last_request_at = now_ts()

        # SESSION_REVOKED is a one-shot lifecycle event. We audit it, send
        # nothing further, gracefully close, and disable auto-reconnect.
        if isinstance(msg, SessionRevokedMessage):
            await self._handle_session_revoked(ws, msg)
            return

        if isinstance(msg, CancelCommandMessage):
            await self._call_off_a_command(ws, msg)
            return

        if self._semaphore is None:
            # We somehow got a request before HELLO_ACK; be defensive.
            self._semaphore = asyncio.Semaphore(self.config.max_concurrent)

        if self._paused or (self._machine_daemon is not None and self._machine_daemon._paused):
            # Paused, and this connection not closed yet (_close_for_a_pause
            # is closing the machine's, and stops the chats after it): this
            # computer's own state already says paused, and a request served
            # now, a folder listing for the folder chooser or a chat's write
            # to a file, would be work done by a computer that says it does
            # none. Nothing ran, and the answer says so, as for a request
            # that meets a reconnect. A chat's session has no pause of its
            # own and goes by the machine's.
            logger.info("Refused %s: this computer is paused", type(msg).__name__)
            response = make_error(
                msg.id,
                ErrorCode.SHIM_OVERLOADED,
                "This computer is paused; nothing runs on it until it is resumed.",
                details={"reason": "paused"},
            )
            response.pending_capacity = 0
            try:
                await self._send_frame(ws, response)
            except Exception:
                # The connection is on its way out, which is the answer too.
                logger.debug("The refusal of a paused computer was not sent", exc_info=True)
            return

        if (self._machine_daemon or self)._stopping_idle:
            # The machine's daemon has decided to stop because nothing was
            # using this computer (_stop_if_idle), and its connections are
            # on their way out: a request started now would be cut off by
            # the stop a moment later. Nothing ran, and the answer says so.
            logger.info("Refused %s: this computer's connection is stopping", type(msg).__name__)
            response = make_error(
                msg.id,
                ErrorCode.SHIM_OVERLOADED,
                "This computer's connection is restarting; retry in a moment.",
                details={"reason": "stopping"},
            )
            response.pending_capacity = 0
            try:
                await self._send_frame(ws, response)
            except Exception:
                # The connection is on its way out, which is the answer too.
                logger.debug("The refusal of a stopping computer was not sent", exc_info=True)
            return

        if self._detaching or self._reconnecting or self._machine_reconnecting:
            # Being detached for idleness, or reconnecting to say HELLO again:
            # a request started now would be cut off by the stop. Nothing ran,
            # so it can be sent again once the session is back.
            reason, why = (
                ("detaching", "The session is being detached after being idle")
                if self._detaching
                else ("reconnecting", "The local executor is reconnecting to offer computer use")
            )
            response = make_error(
                msg.id,
                ErrorCode.SHIM_OVERLOADED,
                f"{why}; retry in a moment.",
                details={"reason": reason},
            )
            response.pending_capacity = 0
            await self._send_frame(ws, response)
            return

        is_command = isinstance(msg, ExecuteCommandMessage)
        if is_command and msg.id in self._called_off_early:
            await self._send_frame(ws, self._was_called_off(msg.id))
            return
        if is_command:
            # It waits in the computer's line for commands, and takes none of
            # its chat's request slots (_dispatch). A chat has no use for more
            # in that line than may start in a minute.
            full = len(self._waiting_commands) >= self.config.max_commands_per_minute
            details: dict[str, Any] = {"reason": "command_commands_limit"}
        else:
            full = self._pending_requests >= self.config.max_concurrent
            details = {"max_concurrent": self.config.max_concurrent}
        if full:
            response = make_error(
                msg.id,
                ErrorCode.SHIM_OVERLOADED,
                "The local executor is at its concurrent request limit.",
                details=details,
            )
            response.pending_capacity = self._available_capacity()
            await self._send_frame(ws, response)
            return

        if not is_command:
            self._pending_requests += 1
            self._queue_depth += 1
        refused = threading.Event()
        task = asyncio.create_task(
            self._dispatch(ws, msg, prequeued=True, received_at=received_at, refused=refused)
        )
        if is_command:
            self._waiting_commands[msg.id] = task
        self._dispatch_tasks.add(task)
        self._work_refused[task] = refused
        task.add_done_callback(self._dispatch_tasks.discard)
        task.add_done_callback(self._forget_work_refused)
        not_ended = (self._machine_daemon or self)._requests_not_ended
        not_ended.add(task)
        task.add_done_callback(not_ended.discard)

    async def _call_off_a_command(self, ws: Any, msg: CancelCommandMessage) -> None:
        """Drop a command that still waits for its turn. Nobody waits for its
        result any more (the person pressed Stop, say), and nothing they
        stopped should start on this computer later. One that has started runs
        on, and one that has ended is gone: both are left as they are. One
        that hasn't come yet is dropped when it does: a stop that lands while
        the platform is still sending the command can overtake it.

        The command's own request says so (_dispatch), as every request
        answers for itself and once: the platform ends a connection that
        answers a request it has no record of."""
        # The command may have come just before this and its task not have
        # begun: cancelled then, it would end without an answer.
        await asyncio.sleep(0)
        waiting = self._waiting_commands.pop(msg.payload.request_id, None)
        if waiting is not None:
            self._called_off.add(msg.payload.request_id)
            waiting.cancel()
        else:
            self._called_off_early.append(msg.payload.request_id)
        answer = make_ack(msg.id)
        answer.pending_capacity = self._available_capacity()
        await self._send_frame(ws, answer)

    def _was_called_off(self, request_id: str) -> ErrorMessage:
        answer = make_error(
            request_id,
            ErrorCode.SHIM_OVERLOADED,
            "The command was called off before its turn came; it did not run.",
            details={"reason": "called_off"},
        )
        answer.pending_capacity = self._available_capacity()
        return answer

    async def _handle_session_revoked(self, ws, msg: SessionRevokedMessage) -> None:
        """Per PROTOCOL.md → Session ownership: log, stop sending, close,
        and don't auto-reconnect."""
        # First, before anything awaits: requests still in flight can finish
        # while the audit write below runs in a thread, and their responses
        # must not go out.
        self._revoked_ws = ws
        self._disable_reconnect = True
        taken_over = msg.payload.reason == "another_shim_connected"
        self.ended_why = "replaced" if taken_over else "revoked"
        # Nor may the revoked session's work go on: stop what is running and
        # what is queued behind it, and the machine's chats with it. A side
        # effect already running in a thread can't be stopped and may never
        # finish, so the record and the close come before any wait for it.
        cancelled = self._cancel_dispatch_requests()
        chats = self._stop_chats_at_once()
        # Said now, as for a close code that ends the connection for good,
        # and not once the record is written and the work has ended.
        self._report_the_session_over()
        reason = msg.payload.reason
        new_machine = msg.payload.new_shim_machine_id
        logger.warning(
            "SESSION_REVOKED received (reason=%s, new_shim_machine_id=%s); "
            "closing connection without retry.",
            reason,
            new_machine,
        )
        # The record and the close don't wait for each other: an audit
        # writer held up (its lock taken by `audit verify` on a large log, a
        # slow disk) left the revoked connection open until it was done.
        record = asyncio.ensure_future(
            self._audit_session_revoked(
                reason=reason,
                source="frame",
                new_shim_machine_id=new_machine,
            )
        )
        try:
            # We send no further protocol frames; just close cleanly.
            await ws.close(code=WS_CLOSE_SESSION_REVOKED, reason="session_revoked")
        except Exception:
            logger.debug("ws.close after SESSION_REVOKED failed", exc_info=True)
        await self._stop_status_ticker()
        await record
        await chats
        await self._drain_dispatch_tasks(cancelled)

    def _stop_chats_at_once(self) -> asyncio.Future[None]:
        """Stop the machine's chats (none for a chat's own session) when its
        session is revoked: cancel them now, and close and wait for them in a
        task. run() stops them only after the revocation's audit record,
        which a held-up audit writer (its lock taken by `audit verify` on a
        large log, say) can keep from being written, and they ran their
        commands meanwhile."""
        stopping = asyncio.ensure_future(self._close_and_drain_children(self._cancel_children()))
        stopping.add_done_callback(_retrieve_outcome)
        return stopping

    async def _audit_session_revoked(
        self,
        *,
        reason: str,
        source: str,
        close_code: int | None = None,
        new_shim_machine_id: str | None = None,
    ) -> None:
        """Emit a structured audit record for session revocation. Best-effort —
        a failure here must not block close."""
        if self.audit is None:
            return
        details: dict[str, Any] = {
            "reason": reason,
            "source": source,
        }
        if close_code is not None:
            details["close_code"] = close_code
        if new_shim_machine_id is not None:
            details["new_shim_machine_id"] = new_shim_machine_id
        try:
            await self.audit.write(
                "SESSION_REVOKED",
                request_id=None,
                details=details,
            )
        except Exception:
            logger.debug("SESSION_REVOKED audit emit failed", exc_info=True)

    # ── Backpressure / health (STATUS frame, #38) ───────────────────────

    def _build_status_message(self) -> StatusMessage:
        """Snapshot the shim's current backpressure / health state."""
        audit_bytes = 0
        try:
            if self.config.audit_log_path.is_file():
                audit_bytes = self.config.audit_log_path.stat().st_size
        except OSError:
            # Best-effort — a missing/unreadable audit log shouldn't break
            # health reporting.
            audit_bytes = 0
        uptime = 0.0
        if self._session_started_at is not None:
            uptime = max(now_ts() - self._session_started_at, 0.0)
        payload = StatusPayload(
            in_flight=self._in_flight,
            max_concurrent=self.config.max_concurrent,
            queue_depth=self._queue_depth,
            audit_log_bytes=audit_bytes,
            uptime_seconds=uptime,
        )
        msg = StatusMessage(id=new_id(), ts=now_ts(), payload=payload)
        # STATUS itself carries pending_capacity too — it IS a backpressure
        # signal, so be explicit.
        msg.pending_capacity = self._available_capacity()
        return msg

    async def _emit_status(self, ws, *, source: str) -> None:
        """Send a STATUS frame on the WS, swallowing transient send errors.

        `source` is a debug label (capacity_edge, periodic) — not on the wire,
        just for logging.
        """
        try:
            msg = self._build_status_message()
            await self._send_frame(ws, msg)
            logger.debug("STATUS emitted (%s): %s", source, msg.payload)
        except Exception:
            logger.debug("STATUS emit failed (%s)", source, exc_info=True)

    async def _status_ticker(self, ws) -> None:
        """Background task: emit STATUS every STATUS_INTERVAL_SECONDS. The
        loop exits when the WS is gone or the daemon is told to stop.
        """
        try:
            while self._running and self._ws is ws:
                await asyncio.sleep(STATUS_INTERVAL_SECONDS)
                if self._ws is not ws:
                    return
                await self._emit_status(ws, source="periodic")
        except asyncio.CancelledError:
            raise

    async def _token_renewal(self, ws: Any, expires_at: int) -> None:
        """Background task: send the new access token on this connection
        before the platform ends it for the old one, and again for each token
        after (_until_the_renewal). It stops when the connection does, when a
        renewal can't be made, and when the platform says the new token runs
        out no later than the one it replaced: the connection then ends at the
        token's end and reconnects with a refreshed token, as it always did."""
        first = True
        try:
            while self._running and self._ws is ws:
                await asyncio.sleep(_until_the_renewal(expires_at, first=first))
                if self._ws is not ws:
                    return
                renewed = await self._renew_access_token(ws, expires_at)
                if renewed is None:
                    return
                self._access_expires_at = renewed
                if renewed <= expires_at:
                    # It bought no time, so the next renewal would be due at
                    # once, and the one after it, until that end came anyway.
                    logger.warning(
                        "The renewed access token runs out no later than the one it "
                        "replaced (%s); it is not renewed again on this connection, "
                        "which reconnects with a refreshed token then.",
                        time.strftime("%H:%M:%S", time.localtime(renewed)),
                    )
                    return
                expires_at = renewed
                first = False
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Renewing the access token on the open connection failed; "
                "it reconnects when the token runs out.",
                exc_info=True,
            )

    async def _renew_access_token(self, ws: Any, expires_at: int) -> int | None:
        """One renewal: the next token (refreshed, or what another session of
        this computer already refreshed), sent as REAUTH, and when the platform
        says that token runs out. What can pass is tried again while the old
        token lasts, REAUTH_RETRY_SECONDS after the last try began: a token that
        can't be had yet, and a platform that didn't answer in time or couldn't
        check the token (any ERROR but AUTH_FAILED). A try's own wait counts
        toward that, so one the platform never answered is sent again as soon
        as the wait for its answer is over. None when it can't be done."""
        while time.time() < expires_at and self._ws is ws:
            tried_at = time.time()
            try:
                token = await self._get_access_token(
                    refresh_on_fail=True, rejected_token=self._connection_token
                )
            except asyncio.CancelledError:
                raise
            except DaemonAuthenticationError as exc:
                # The sign-in itself is refused: a reconnect says so.
                logger.warning("The access token could not be renewed early: %s", exc)
                return None
            except Exception as exc:
                wait = _until_the_next_reauth(tried_at)
                logger.warning(
                    "The access token could not be renewed yet (%s); trying again in %ds",
                    type(exc).__name__,
                    round(wait),
                )
                await asyncio.sleep(wait)
                continue
            if not token or self._ws is not ws:
                return None
            try:
                answer = await self._send_reauth(ws, token)
            except (websockets.exceptions.ConnectionClosed, SessionRevokedSendError):
                return None
            if isinstance(answer, AckMessage):
                if answer.payload.ok and answer.payload.access_token_expires_at is not None:
                    self._connection_token = token
                    logger.info(
                        "Access token renewed on the open connection; good until %s",
                        time.strftime(
                            "%H:%M:%S", time.localtime(answer.payload.access_token_expires_at)
                        ),
                    )
                    return answer.payload.access_token_expires_at
                logger.warning("The platform did not take the renewed access token: no new expiry")
                return None
            if answer is not None and answer.payload.code == ErrorCode.AUTH_FAILED:
                logger.warning(
                    "The platform did not take the renewed access token: %s",
                    answer.payload.message,
                )
                return None
            wait = _until_the_next_reauth(tried_at)
            logger.warning(
                "The platform %s; trying again in %ds",
                "did not answer the access token renewal in time"
                if answer is None
                else f"could not take the renewed access token yet ({answer.payload.message})",
                round(wait),
            )
            await asyncio.sleep(wait)
        return None

    async def _send_reauth(self, ws: Any, token: str) -> AckMessage | ErrorMessage | None:
        """Send *token* as REAUTH, and return the platform's answer, or None
        when none came in REAUTH_ANSWER_SECONDS. The REAUTH stays in
        `_reauth_waiters` until its answer comes or the connection ends, so a
        late answer is still known for this REAUTH's, and dropped (_on_frame)."""
        frame = make_reauth(token)
        waiter: asyncio.Future[AckMessage | ErrorMessage] = (
            asyncio.get_running_loop().create_future()
        )
        self._reauth_waiters[frame.id] = waiter
        await self._send_frame(ws, frame)
        try:
            async with asyncio.timeout(REAUTH_ANSWER_SECONDS):
                return await waiter
        except TimeoutError:
            return None

    async def _child_reaper(self, ws: Any) -> None:
        try:
            while self._running and self._ws is ws:
                await asyncio.sleep(CHILD_REAPER_INTERVAL_SECONDS)
                await self._reap_idle_children()
        except asyncio.CancelledError:
            raise

    async def _computer_use_for_hello(self, by: float) -> DriverSnapshot | _LeftOut:
        """What the driver offers, for a HELLO that offers computer use, or
        what leaves it out of this one and what that waits for (_LeftOut).

        What computer use needs is asked for in the order it is needed, and
        the first thing that isn't there is the answer: the driver (the
        bridge's one look), a desktop to drive (on Linux, after the read of
        the user manager's display), on macOS the grants, and the driver's
        start. Each is waited for to `by`, a time on the loop's clock, and
        no longer: HELLO's own deadline, or the watch's when it asks again.
        What isn't in by then goes on by itself.

        One answer: whether it is offered, why not, and whether the reason
        can change come from the same look at each thing. So whatever
        leaves it out for a reason that can change says what to wait for,
        with nothing in between that could decide otherwise."""
        handler = self._computer_handler
        plat = platform_info.detect_platform()
        if plat == "wsl2":
            # Never, with a driver or without: it has no desktop for
            # Windows' apps, and there is nothing to look for.
            return _LeftOut("no_desktop", _NO_DISPLAY)
        if not await handler.driver_found_for_hello(by=by):
            if handler.driver_look_stalled:
                return _LeftOut("not_starting", _LOOK_TOOK_TOO_LONG, _Until.THE_LOOK)
            return _LeftOut("missing", self._why_no_driver())
        if plat == "linux":
            # The newest the user manager has, where this process follows
            # it, for as long as HELLO has. A read that isn't in by then
            # goes on in its own thread, and the display is as it is.
            with contextlib.suppress(TimeoutError):
                await display_followed(by)
            desktop = platform_info.desktop_for_computer_use()
            if desktop is not platform_info.Desktop.THERE:
                may_come = desktop is platform_info.Desktop.NOT_YET
                return _LeftOut("no_desktop", _NO_DISPLAY, _Until.A_DISPLAY if may_come else None)
        for_the_grants = self._left_out_for_the_grants()
        if for_the_grants is not None:
            return for_the_grants
        try:
            # Advertised only once cua-driver has started and listed its
            # tools. A start is under way from here on, also where the time
            # was used up before this: hello_snapshot begins one then.
            return await handler.hello_snapshot(by=by)
        except DriverUnavailable as exc:
            # Still starting when the time was up: the start goes on. One
            # that failed has nothing more to come.
            still = handler.driver.starting
            return _LeftOut("not_starting", exc.message, _Until.THE_START if still else None)

    def _left_out_for_the_grants(self) -> _LeftOut | None:
        """What a Mac's grants leave computer use out for, as things are
        when this is called, or None where a check has passed (and off
        macOS). Not before a session's check has passed: a start that went
        on while its look for the driver stalled checked none, and one
        that found a grant missing went on without it
        (_preflight_computer_use).

        What the last check found, where it said (a grant by name): as the
        machine's state has it, which every session's check tells, and so
        the newest. This session's own word is from its own check, at its
        start, and may be of a grant that has been given since while
        another was taken away. Its own where there is no such state.

        Always something to wait for: a check that is under way, one the
        machine's start never made, or the next that passes, since a
        person can give a permission at any time and every chat's session
        checks as it starts."""
        handler = self._computer_handler
        if platform_info.detect_platform() != "darwin" or handler.driver.permissions_granted:
            return None
        told = self._told_of_computer_use
        said = (told.computer_use_problem if told is not None else None) or (
            self._computer_use_problem
        )
        missing = _GRANTS.get(said or "")
        if missing is None or said is None:
            return _LeftOut(
                "not_starting",
                "no check of the macOS permissions has passed. Run `autogpt-shim doctor`.",
                _Until.THE_GRANTS,
            )
        return _LeftOut(
            said, f"macOS has not granted {missing}. Run `autogpt-shim doctor`.", _Until.THE_GRANTS
        )

    def _why_no_driver(self) -> str:
        """What the log says where the look found no driver: what kept a
        configured one from being found, where the look could say
        (CuaDriverBridge.why_not_found), and otherwise how to add one."""
        why = self._computer_handler.driver.why_not_found
        if why is None:
            return _no_driver()
        return f"cua-driver was not found: {why}. Run `autogpt-shim doctor`."

    async def _hello_again_once_computer_use_can_be_offered(
        self, ws: Any, left_out: _LeftOut
    ) -> None:
        """Close this connection, to say HELLO again, once what its HELLO
        left computer use out for has come and nothing is under way: the
        reconnect's HELLO offers computer use (PROTOCOL.md, Reconnection).

        HELLO is the only place computer use is offered, and it has only
        so long (the platform closes a connection whose HELLO takes ten
        seconds), so a HELLO goes without what isn't ready: a look for the
        driver that is still under way, a desktop that hasn't exported its
        display yet (the systemd service starts at login, before it), a
        macOS grant no check has found yet, a driver that is still
        starting. Each goes on by itself. Without this, the connection,
        which can last for days, went without computer use for all of it.

        One rule, from `left_out` alone: while computer use is left out
        for a reason that can change, this waits for it (_wait_until),
        then asks again what is in the way (_computer_use_for_hello, as
        HELLO does), and says the newest reason. It ends only when nothing
        is in the way, and HELLO is said again, or when the reason is one
        that cannot change: no driver, no desktop for this process, a
        driver that did not start. Those were said by whoever found them,
        and the next connection's HELLO looks again.

        Work in progress is waited for before the connection is closed: a
        request or a recording, and for the machine's connection, whose
        next session stops every chat's, a chat's too. Once it is decided,
        no new work starts: the close and the reconnect's backoff take
        seconds."""
        waits: _LeftOut | None = left_out
        try:
            while waits is not None:
                if waits.until is None or not await self._wait_until(waits.until):
                    return
                if not self._running or self._ws is not ws:
                    return
                found = await self._computer_use_for_hello(self._computer_handler.hello_deadline())
                waits = found if isinstance(found, _LeftOut) else None
                if waits is not None:
                    self._computer_use_works(waits.problem, waits.detail)
            while self._running and self._ws is ws:
                if self._quiet_enough_for_a_new_hello():
                    await self._say_hello_again(ws, "Computer use can be offered now")
                    return
                await asyncio.sleep(HELLO_AGAIN_SECONDS)
        except Exception:
            # Nothing here may take the connection down with it: files and
            # commands go on, and the next connection's HELLO looks again.
            logger.warning(
                "The watch for computer use ended early; it stays off until the next "
                "connection looks again",
                exc_info=True,
            )

    async def _wait_until(self, until: _Until) -> bool:
        """Wait for what a HELLO left computer use out for, for as long as
        it takes: the session's own time, not HELLO's. False where the wait
        came to nothing more that could change, which is said here."""
        handler = self._computer_handler
        driver = handler.driver
        if until is _Until.THE_LOOK:
            # The look under way, or its answer if that has come since.
            await driver.find_binary()
        elif until is _Until.A_DISPLAY:
            await asyncio.sleep(DISPLAY_WATCH_SECONDS)
        elif until is _Until.THE_GRANTS:
            while not driver.permissions_granted:
                check = self._grants_check
                if check is None and not handler.shares_a_driver:
                    # The machine's start made none: its own look for the
                    # driver outlasted its wait.
                    check = self._the_machines_grants_check()
                if check is not None and not check.done():
                    await asyncio.wait({check})
                else:
                    # A check found one missing. The next that passes (a
                    # chat's session, as it starts) tells the driver.
                    await asyncio.sleep(GRANTS_WATCH_SECONDS)
        else:
            # A start that failed is not tried again by a watch that only
            # waited for it.
            await driver.start_under_way()
            if driver.last_snapshot is None:
                logger.warning(
                    "cua-driver did not start; computer use stays off until the next "
                    "connection tries again: %s",
                    driver.last_failure or "it gave no reason",
                )
                return False
        return True

    async def _say_hello_again(self, ws: Any, why: str) -> None:
        """Close the connection so that the reconnect's HELLO offers
        computer use. Called with nothing awaited since the caller found
        the session quiet: this session and its chats' refuse requests from
        here on, so none starts only for the next connection to stop it
        with them."""
        self._reconnecting = True
        for active in self._child_sessions.values():
            active.daemon._machine_reconnecting = True
        logger.info("%s; reconnecting so HELLO offers computer use", why)
        await ws.close(code=1000, reason="Computer use is available now")

    def _quiet_enough_for_a_new_hello(self) -> bool:
        now = now_ts()
        if not self._idle_since(now):
            return False
        return not self._control_mode or all(
            active.task.done() or active.daemon._idle_since(now)
            for active in self._child_sessions.values()
        )

    async def _reap_idle_children(self) -> None:
        """Detach each child session idle for CHILD_IDLE_TTL_SECONDS."""
        cutoff = now_ts() - CHILD_IDLE_TTL_SECONDS
        for session_id, active in tuple(self._child_sessions.items()):
            child = active.daemon
            if active.task.done() or not child._idle_since(cutoff):
                continue
            async with self._session_lock(session_id):
                current = self._child_sessions.get(session_id)
                if current is not active or not child._idle_since(cutoff):
                    continue
                # Decided, with nothing awaited since the check: the child now
                # refuses requests, so none starts while the detach is audited
                # (in a thread) only to be cut off by the stop.
                child._detaching = True
                try:
                    await self._write_control_audit(
                        "IDLE_SESSION_DETACH",
                        request_id=None,
                        session_id=session_id,
                        details={"idle_seconds": now_ts() - child._last_request_at},
                    )
                except asyncio.CancelledError:
                    # The control connection went (the reaper is cancelled
                    # with it) before the detach: the child keeps serving
                    # until the reconnect stops it.
                    child._detaching = False
                    raise
                except Exception:
                    child._detaching = False
                    logger.exception(
                        "Could not audit idle detach for session %s",
                        session_id,
                    )
                    continue
                await self._stop_child_session(session_id)

    def _idle_since(self, cutoff: float) -> bool:
        """Whether this child session has had no request since `cutoff`, has
        none queued or running (a command may outlast the idle limit), and
        isn't recording."""
        return (
            self._last_request_at <= cutoff
            and self._pending_requests == 0
            and not self._dispatch_tasks
            and self._recording_handler._active_recording_id is None
        )

    async def _dispatch(
        self,
        ws,
        msg: Any,
        *,
        prequeued: bool = False,
        received_at: float | None = None,
        refused: threading.Event | None = None,
    ) -> None:
        assert self._semaphore is not None
        if refused is not None:
            handlers.work_refused.set(refused)
        # A computer-use call's deadline counts from when the frame arrived
        # (_on_frame), else from here, through every wait. Each dispatch runs
        # in its own task, so this is the request's own.
        _request_received_at.set(
            asyncio.get_running_loop().time() if received_at is None else received_at
        )
        generation = self._dispatch_generation
        # A chat's request, for this computer's own sign that one is using it.
        chat_work = self._chat_work
        if chat_work is not None:
            chat_work.work_started()

        # Nothing may wait between the start of this and the `try` below. A
        # command called off in the moment it came is cancelled as soon as its
        # task has begun, and only from inside that `try` does it answer
        # (_call_off_a_command).
        is_command = isinstance(msg, ExecuteCommandMessage)

        def counted() -> bool:
            """Whether this request still counts in the session's
            bookkeeping. One let go when its session ended doesn't
            (_drain_dispatch_tasks), and a command never does: the
            computer's line for commands counts those (WorkLimits)."""
            return not is_command and generation == self._dispatch_generation

        # Track queue depth: incremented now, decremented exactly once when
        # we either acquire the semaphore (transition to in_flight) or bail
        # out before acquiring (cancellation / error in waiter).
        if not prequeued and not is_command:
            self._pending_requests += 1
            self._queue_depth += 1
        queue_owed = True
        in_flight_owed = False
        was_full_after_decrement = False
        response = None

        # Streaming ops (LOCAL_LLM_COMPLETION) emit intermediate frames
        # via this callback before the terminal RESPONSE flows through the
        # standard one-frame-per-request path below. CHUNK frames do NOT
        # carry pending_capacity (we're still mid-request) and aren't
        # treated as responses for the backpressure accounting.
        async def _stream_send(frame: Any) -> None:
            if not await self._send_frame(ws, frame):
                raise ValueError("Streaming response exceeded its size limit")

        try:
            try:
                async with contextlib.nullcontext() if is_command else self._semaphore:
                    # We've acquired — move the credit from queue → in_flight.
                    if counted():
                        self._queue_depth -= 1
                        self._in_flight += 1
                    queue_owed = False
                    in_flight_owed = True
                    try:
                        # A computer tool call takes no machine slot: the
                        # computer's calls take turns at it, each waiting no
                        # longer than its own deadline, and calls waiting
                        # their turn while a long one ran held every slot,
                        # so other chats' file and shell requests got
                        # machine_busy.
                        if is_command:
                            response = await self._handle_a_command(msg, _stream_send)
                        elif (
                            self._machine_work_semaphore is not None
                            and not self._control_mode
                            and not isinstance(msg, ComputerToolCallMessage)
                        ):
                            response = await self._handle_in_a_machine_slot(
                                self._machine_work_semaphore, msg, _stream_send
                            )
                        else:
                            response = await self._handle(msg, send=_stream_send)
                    finally:
                        if counted():
                            was_full_after_decrement = (
                                self._pending_requests >= self.config.max_concurrent
                                or self._in_flight == self.config.max_concurrent
                            )
                            self._in_flight -= 1
                        in_flight_owed = False
            except SessionRevokedSendError:
                logger.debug("%s stopped: the session was revoked", type(msg).__name__)
            except asyncio.CancelledError:
                this = asyncio.current_task()
                if msg.id not in self._called_off or this is None or this.uncancel():
                    # The session's end, which may have come as well.
                    raise
                response = self._was_called_off(msg.id)
            except Exception as exc:
                logger.exception("Handler crashed for %s", type(msg).__name__)
                response = make_error(
                    msg.id if hasattr(msg, "id") else new_id(),
                    ErrorCode.INTERNAL_ERROR,
                    _unexpected_failure(exc),
                )
        finally:
            # Belt-and-braces: if either counter is still owed (e.g. we got
            # cancelled mid-acquire), make it whole. Without this a crashed
            # waiter would skew queue_depth forever.
            if counted():
                if queue_owed:
                    self._queue_depth -= 1
                if in_flight_owed:
                    self._in_flight -= 1
                self._pending_requests = max(self._pending_requests - 1, 0)
            if is_command:
                # Turned away, called off or done: past this it can't be
                # called off, and its answer is its own.
                self._waiting_commands.pop(msg.id, None)
                self._called_off.discard(msg.id)
            if chat_work is not None:
                chat_work.work_ended()
            # For a stop that is asked for only once this computer has been
            # left alone a while (_quiet_for): the machine's own requests
            # count there as a chat's do.
            (self._machine_daemon or self)._last_request_ended = time.monotonic()

        if response is None:
            return

        # Stamp pending_capacity on the response envelope so the platform can
        # throttle issuance before we trip SHIM_OVERLOADED. Compute AFTER
        # decrementing _in_flight so the number reflects post-response slots.
        try:
            setattr(response, "pending_capacity", self._available_capacity())
        except Exception:
            # _Envelope subclasses all carry the field via the base; this
            # is just paranoia for any future hand-rolled response model.
            logger.debug("could not stamp pending_capacity", exc_info=True)

        try:
            await self._send_frame(ws, response)
        except Exception:
            logger.debug("Failed to send response", exc_info=True)

        # If we just freed a slot from a fully-saturated state, push an
        # unsolicited STATUS frame so the platform's throttle releases
        # promptly (don't wait for the 30s tick).
        if was_full_after_decrement:
            await self._emit_status(ws, source="capacity_edge")

    async def _handle_a_command(self, msg: ExecuteCommandMessage, send: Any) -> BaseModel | None:
        """Handle a command, which waits for its turn in the computer's line
        for commands (CommandHandler) and takes one of the slots that file
        work uses only to start. The look at its folder runs in a worker
        thread, and one that waits on a share that has stopped answering never
        ends. A command that runs needs no thread and holds no slot, so four
        long ones keep no chat from its files."""

        def starting() -> None:
            # Up to here it can be called off, its look at its folder included.
            self._waiting_commands.pop(msg.id, None)

        async def in_slot(start: Callable[[LetGo], Awaitable[Any]], wait_until: float) -> Any:
            # The machine's, or the session's own where no machine's connection
            # is behind it (`start --session-id`).
            slots = self._machine_work_semaphore or self._semaphore
            assert slots is not None
            # What is left of its wait for its turn, and never less in all
            # than any other request may wait for a slot.
            arrived = _request_received_at.get() or 0.0
            give_up = max(wait_until, arrived + MACHINE_WORK_WAIT_SECONDS)
            return await self._in_a_machine_slot(slots, msg, start, give_up)

        return await self._handle(msg, send=send, in_slot=in_slot, starting=starting)

    async def _handle_in_a_machine_slot(
        self, slots: MachineSlots | asyncio.Semaphore, msg: Any, send: Any
    ) -> BaseModel | None:
        """Handle `msg` in one of the machine's request slots, shared by every
        chat, or refuse it when none frees up in MACHINE_WORK_WAIT_SECONDS.
        Only the wait is bounded: a slot taken is held until the work ends,
        since a thread already running it can't be stopped."""

        async def work(_let_go: LetGo) -> BaseModel | None:
            return await self._handle(msg, send=send)

        give_up = asyncio.get_running_loop().time() + MACHINE_WORK_WAIT_SECONDS
        return await self._in_a_machine_slot(slots, msg, work, give_up)

    async def _in_a_machine_slot(
        self,
        slots: MachineSlots | asyncio.Semaphore,
        msg: Any,
        work: Callable[[LetGo], Awaitable[Any]],
        give_up: float,
    ) -> Any:
        """Run `work` in a slot, or answer with machine_busy when none is free
        by `give_up` (loop time). The slot is held until the work ends, or
        until it calls the function it is given."""
        try:
            async with asyncio.timeout_at(give_up):
                await slots.acquire()
        except TimeoutError:
            return make_error(
                msg.id,
                ErrorCode.SHIM_OVERLOADED,
                "Every request slot on this computer is busy with other chats' work; "
                "retry in a moment.",
                details={"reason": "machine_busy"},
            )
        held = True

        def let_go() -> None:
            nonlocal held
            if held:
                held = False
                slots.release()

        try:
            return await work(let_go)
        finally:
            let_go()

    def _available_capacity(self) -> int:
        """Free request slots right now. Floored at 0."""
        occupied = max(
            self._pending_requests,
            self._in_flight + self._queue_depth,
        )
        return max(self.config.max_concurrent - occupied, 0)

    async def _send_frame(self, ws, frame: BaseModel) -> bool:
        if ws is self._revoked_ws:
            raise SessionRevokedSendError(
                "SESSION_REVOKED: nothing more is sent on this connection"
            )
        raw = dump_message(frame)
        if len(raw.encode("utf-8")) > MAX_WEBSOCKET_MESSAGE_BYTES:
            fallback = make_error(
                getattr(frame, "id", new_id()),
                ErrorCode.FILE_TOO_LARGE,
                "The local executor response exceeded the WebSocket message limit.",
            )
            fallback.pending_capacity = self._available_capacity()
            await ws.send(dump_message(fallback))
            return False
        await ws.send(raw)
        return True

    _COMPUTER_USE_MESSAGE_TYPES = (
        ComputerToolsRequestMessage,
        ComputerToolCallMessage,
    )

    _FILE_MESSAGE_TYPES = (
        FileReadMessage,
        FileWriteMessage,
        FileStatMessage,
        FileListMessage,
        FileDeleteMessage,
        FileMoveMessage,
    )

    _RECORDING_MESSAGE_TYPES = (
        RequestRecordingConsentMessage,
        StartRecordingMessage,
        StopRecordingMessage,
        ApplyRecordingReviewMessage,
        RecordingFetchMessage,
    )

    _CONTROL_MESSAGE_TYPES = (
        DirectoryListRequestMessage,
        AttachSessionMessage,
        ActivateSessionMessage,
        RestoreSessionMessage,
        DetachSessionMessage,
    )

    def _required_capability(self, msg: Any) -> str | None:
        if isinstance(msg, ExecuteCommandMessage):
            return "shell"
        if isinstance(msg, self._FILE_MESSAGE_TYPES):
            return "files"
        if isinstance(msg, self._COMPUTER_USE_MESSAGE_TYPES):
            return "computer_use"
        if isinstance(msg, LocalLLMCompletionMessage):
            return "local_llm"
        if isinstance(msg, self._RECORDING_MESSAGE_TYPES):
            return "recording"
        if isinstance(msg, self._CONTROL_MESSAGE_TYPES):
            return "directory_browse"
        return None

    async def _handle(
        self,
        msg: Any,
        *,
        send: Any | None = None,
        in_slot: InSlot | None = None,
        starting: Callable[[], None] | None = None,
    ) -> BaseModel | None:
        is_control_message = isinstance(msg, self._CONTROL_MESSAGE_TYPES)
        if self._control_mode and not is_control_message:
            return make_error(
                msg.id,
                ErrorCode.FEATURE_NOT_SUPPORTED,
                "Execution operations require an activated per-session data connection.",
            )
        required_capability = self._required_capability(msg)
        if (
            required_capability is not None
            and required_capability not in self._granted_capabilities
        ):
            return make_error(
                msg.id,
                ErrorCode.CAPABILITY_NOT_GRANTED,
                f"The platform did not grant the {required_capability!r} capability.",
                details={
                    "required_capability": required_capability,
                    "granted_capabilities": sorted(self._granted_capabilities),
                },
            )
        if isinstance(msg, ExecuteCommandMessage):
            return await self._command_handler.handle(
                msg, received_at=_request_received_at.get(), in_slot=in_slot, starting=starting
            )
        if isinstance(msg, DirectoryListRequestMessage):
            return await self._handle_directory_list(msg)
        if isinstance(msg, AttachSessionMessage):
            return await self._handle_attach_session(msg)
        if isinstance(msg, ActivateSessionMessage):
            return await self._handle_activate_session(msg)
        if isinstance(msg, RestoreSessionMessage):
            return await self._handle_restore_session(msg)
        if isinstance(msg, DetachSessionMessage):
            return await self._handle_detach_session(msg)
        if isinstance(msg, FileReadMessage):
            return await self._file_handler.handle_read(msg)
        if isinstance(msg, FileWriteMessage):
            return await self._file_handler.handle_write(msg)
        if isinstance(msg, FileStatMessage):
            return await self._file_handler.handle_stat(msg)
        if isinstance(msg, FileListMessage):
            return await self._file_handler.handle_list(msg)
        if isinstance(msg, FileDeleteMessage):
            return await self._file_handler.handle_delete(msg)
        if isinstance(msg, FileMoveMessage):
            return await self._file_handler.handle_move(msg)
        if isinstance(msg, ComputerToolCallMessage):
            # One GUI: the handler makes calls from every session take turns,
            # within each call's deadline.
            return await self._computer_handler.handle(msg, received_at=_request_received_at.get())
        if isinstance(msg, ComputerToolsRequestMessage):
            return await self._computer_handler.handle(msg)
        if isinstance(msg, LocalLLMCompletionMessage):
            return await self._local_llm_handler.handle(msg, send=send)
        if isinstance(msg, self._RECORDING_MESSAGE_TYPES):
            # START/STOP/FETCH are request/response ops that count against
            # in-flight (§6). The `send` callback lets START stream unsolicited
            # RECORDING_STEP frames in co-pilot mode (exempt from accounting,
            # like STATUS) while the terminal response flows the normal path.
            return await self._recording_handler.handle(msg, send=send)
        # Anything else (e.g., responses we didn't ask for) is silently dropped.
        logger.debug("No handler for %s; dropping", type(msg).__name__)
        return None

    # ── Persistent machine control channel ──────────────────────────────

    def _control_unavailable(self, msg_id: str) -> BaseModel | None:
        if self._control_mode:
            return None
        return make_error(
            msg_id,
            ErrorCode.FEATURE_NOT_SUPPORTED,
            "Machine-control operations are only accepted on the base control connection.",
        )

    async def _handle_directory_list(
        self, msg: DirectoryListRequestMessage
    ) -> DirectoryListResponseMessage | BaseModel:
        unavailable = self._control_unavailable(msg.id)
        if unavailable is not None:
            return unavailable
        assert self._directory_browser is not None
        deadline = self._folder_deadline()
        try:
            async with self._browser_lock:
                listing = await self._browse(
                    msg.payload.browse_id,
                    msg.payload.directory_ref,
                    lambda browser: browser.list_directories(
                        msg.payload.browse_id, msg.payload.directory_ref, msg.payload.cursor
                    ),
                    deadline,
                )
        except DirectoryBrowseError as exc:
            await self._audit_control_failure(
                "DIRECTORY_LIST",
                msg.id,
                exc.code,
                {"browse_id": msg.payload.browse_id},
            )
            return make_error(msg.id, exc.code, exc.message)
        except FolderCheckTimeout as exc:
            await self._audit_control_failure(
                "DIRECTORY_LIST",
                msg.id,
                ErrorCode.DIRECTORY_UNAVAILABLE.value,
                {"browse_id": msg.payload.browse_id},
            )
            return _folder_not_answering(msg.id, exc)
        await self._write_control_audit(
            "DIRECTORY_LIST",
            request_id=msg.id,
            details={
                "browse_id": listing.browse_id,
                "path": listing.current.path if listing.current is not None else None,
                "entries_returned": len(listing.entries),
                "truncated": listing.truncated,
            },
        )
        return DirectoryListResponseMessage(
            id=msg.id,
            ts=now_ts(),
            payload=self._directory_listing_payload(listing),
        )

    async def _handle_attach_session(
        self, msg: AttachSessionMessage
    ) -> SessionAttachedMessage | BaseModel:
        async with self._session_lock(msg.payload.session_id):
            return await self._handle_attach_session_locked(msg)

    async def _handle_attach_session_locked(
        self, msg: AttachSessionMessage
    ) -> SessionAttachedMessage | BaseModel:
        unavailable = self._control_unavailable(msg.id)
        if unavailable is not None:
            return unavailable
        assert self._directory_browser is not None
        active = self._child_sessions.get(msg.payload.session_id)
        if active is not None and not active.task.done():
            return make_error(
                msg.id,
                ErrorCode.SESSION_ALREADY_ACTIVE,
                "Detach the active session before changing its allowed root.",
            )
        # One deadline for both looks at the folder: the platform waits ten
        # seconds for the answer.
        deadline = self._folder_deadline()
        parent_session_id = msg.payload.parent_session_id
        parent_root_grant = msg.payload.parent_root_grant
        parent_fingerprint: str | None = None
        try:
            if parent_session_id is not None and parent_root_grant is not None:
                # The folder of a chat this computer already granted: the
                # grant's signature says it is, so nothing the platform makes
                # up gets as far as being looked at. The new chat gets a grant
                # of its own, bound to its own id.
                parent_folder = self._root_grants.folder(parent_root_grant, parent_session_id)
                parent = await self._folder_checks.run(
                    parent_folder,
                    lambda: self._root_grants.verify(parent_root_grant, parent_session_id),
                    deadline=deadline,
                )
                stale = await self._stale_parent_grant_error(msg, parent)
                if stale is not None:
                    return stale
                root = parent.allowed_root
                parent_fingerprint = parent.fingerprint
            else:
                browse_id = msg.payload.browse_id
                directory_ref = msg.payload.directory_ref
                assert browse_id is not None and directory_ref is not None
                async with self._browser_lock:
                    root = await self._browse(
                        browse_id,
                        directory_ref,
                        lambda browser: browser.resolve_and_consume(browse_id, directory_ref),
                        deadline,
                    )
            previous = self._session_bindings.get(msg.payload.session_id)
            revision = previous.revision + 1 if previous is not None else 1
            inherited_fingerprint = parent_fingerprint if parent_session_id is not None else None
            binding = await self._folder_checks.run(
                root,
                lambda: self._root_grants.issue(
                    msg.payload.session_id,
                    root,
                    revision,
                    fingerprint=inherited_fingerprint,
                ),
                deadline=deadline,
            )
        except (DirectoryBrowseError, RootGrantError, FolderCheckTimeout) as exc:
            code = getattr(exc, "code", ErrorCode.DIRECTORY_UNAVAILABLE)
            if parent_session_id is not None and isinstance(exc, RootGrantError):
                code = ErrorCode.ROOT_GRANT_INVALID
            await self._audit_control_failure(
                "ATTACH_SESSION",
                msg.id,
                str(code),
                {"session_id": msg.payload.session_id},
                session_id=msg.payload.session_id,
            )
            if isinstance(exc, FolderCheckTimeout):
                # A grant the look issues after this is never sent: nothing
                # is attached for a request that was answered.
                return _folder_not_answering(msg.id, exc)
            return make_error(msg.id, code, str(exc))
        await self._write_control_audit(
            "SESSION_ALLOWED_ROOT_SET",
            request_id=msg.id,
            session_id=msg.payload.session_id,
            details={
                "previous_allowed_root": (
                    str(previous.allowed_root) if previous is not None else None
                ),
                "allowed_root": str(binding.allowed_root),
                "fingerprint": binding.fingerprint,
                "revision": binding.revision,
                **({"parent_session_id": parent_session_id} if parent_session_id else {}),
            },
        )
        self._remember_binding(binding)
        return SessionAttachedMessage(
            id=msg.id,
            ts=now_ts(),
            payload=self._attached_payload(binding),
        )

    async def _stale_parent_grant_error(
        self, msg: AttachSessionMessage, parent: RootBinding
    ) -> BaseModel | None:
        current_parent = self._session_bindings.get(parent.session_id)
        if current_parent is None:
            return None
        if current_parent.revision < parent.revision:
            return None
        if (
            current_parent.revision == parent.revision
            and current_parent.fingerprint == parent.fingerprint
        ):
            return None
        await self._audit_control_failure(
            "ATTACH_SESSION",
            msg.id,
            ErrorCode.SESSION_REVISION_MISMATCH.value,
            {"session_id": msg.payload.session_id},
            session_id=msg.payload.session_id,
        )
        return make_error(
            msg.id,
            ErrorCode.SESSION_REVISION_MISMATCH,
            "The supplied root grant is older than the current binding.",
            details={"current_revision": current_parent.revision},
        )

    async def _handle_activate_session(
        self, msg: ActivateSessionMessage
    ) -> SessionActivatedMessage | BaseModel:
        async with self._session_lock(msg.payload.session_id):
            return await self._handle_activate_session_locked(msg)

    async def _handle_activate_session_locked(
        self, msg: ActivateSessionMessage
    ) -> SessionActivatedMessage | BaseModel:
        unavailable = self._control_unavailable(msg.id)
        if unavailable is not None:
            return unavailable
        binding = self._session_bindings.get(msg.payload.session_id)
        if binding is None:
            return make_error(
                msg.id,
                ErrorCode.SESSION_NOT_ATTACHED,
                "Attach a directory before activating this session.",
            )
        if binding.revision != msg.payload.revision:
            return make_error(
                msg.id,
                ErrorCode.SESSION_REVISION_MISMATCH,
                "The requested root revision is stale.",
                details={"current_revision": binding.revision},
            )
        attached = binding
        try:
            binding = await self._folder_checks.run(
                attached.allowed_root,
                lambda: self._root_grants.verify(attached.root_grant, attached.session_id),
                deadline=self._folder_deadline(),
            )
        except RootGrantError as exc:
            await self._audit_control_failure(
                "ACTIVATE_SESSION",
                msg.id,
                ErrorCode.ROOT_GRANT_INVALID.value,
                {"session_id": msg.payload.session_id},
                session_id=msg.payload.session_id,
            )
            return make_error(msg.id, ErrorCode.ROOT_GRANT_INVALID, str(exc))
        except FolderCheckTimeout as exc:
            await self._audit_control_failure(
                "ACTIVATE_SESSION",
                msg.id,
                ErrorCode.DIRECTORY_UNAVAILABLE.value,
                {"session_id": msg.payload.session_id},
                session_id=msg.payload.session_id,
            )
            return _folder_not_answering(msg.id, exc)
        previous_binding = self._session_bindings.get(binding.session_id)
        self._remember_binding(binding)
        active = self._child_sessions.get(binding.session_id)
        started_child = active is None or active.task.done()
        try:
            if started_child:
                await self._start_child_session(binding)
            await self._write_control_audit(
                "ACTIVATE_SESSION",
                request_id=msg.id,
                session_id=binding.session_id,
                details={
                    "allowed_root": str(binding.allowed_root),
                    "fingerprint": binding.fingerprint,
                    "revision": binding.revision,
                },
            )
        except Exception:
            if started_child:
                await self._stop_child_session(binding.session_id)
            if previous_binding is None:
                self._session_bindings.pop(binding.session_id, None)
            else:
                self._remember_binding(previous_binding)
            raise
        return SessionActivatedMessage(
            id=msg.id,
            ts=now_ts(),
            payload=SessionActivatedPayload(
                session_id=binding.session_id,
                allowed_root=str(binding.allowed_root),
                fingerprint=binding.fingerprint,
                revision=binding.revision,
            ),
        )

    async def _handle_restore_session(
        self, msg: RestoreSessionMessage
    ) -> SessionRestoredMessage | BaseModel:
        async with self._session_lock(msg.payload.session_id):
            return await self._handle_restore_session_locked(msg)

    async def _handle_restore_session_locked(
        self, msg: RestoreSessionMessage
    ) -> SessionRestoredMessage | BaseModel:
        unavailable = self._control_unavailable(msg.id)
        if unavailable is not None:
            return unavailable
        try:
            # The grant's folder, from its signed claims, before anything
            # looks at it: a bad grant is refused here, and the look below is
            # counted against the folder it is for.
            folder = self._root_grants.folder(msg.payload.root_grant, msg.payload.session_id)
            binding = await self._folder_checks.run(
                folder,
                lambda: self._root_grants.verify(msg.payload.root_grant, msg.payload.session_id),
                deadline=self._folder_deadline(),
            )
        except RootGrantError as exc:
            await self._audit_control_failure(
                "RESTORE_SESSION",
                msg.id,
                ErrorCode.ROOT_GRANT_INVALID.value,
                {"session_id": msg.payload.session_id},
                session_id=msg.payload.session_id,
            )
            return make_error(
                msg.id,
                ErrorCode.ROOT_GRANT_INVALID,
                str(exc),
            )
        except FolderCheckTimeout as exc:
            # Whatever the look returns later is dropped: no chat is started
            # for a request that was answered.
            await self._audit_control_failure(
                "RESTORE_SESSION",
                msg.id,
                ErrorCode.DIRECTORY_UNAVAILABLE.value,
                {"session_id": msg.payload.session_id},
                session_id=msg.payload.session_id,
            )
            return _folder_not_answering(msg.id, exc)
        current = self._session_bindings.get(binding.session_id)
        if current is not None and current.revision > binding.revision:
            return make_error(
                msg.id,
                ErrorCode.SESSION_REVISION_MISMATCH,
                "The supplied root grant is older than the current binding.",
                details={"current_revision": current.revision},
            )
        if (
            current is not None
            and current.revision == binding.revision
            and current.fingerprint != binding.fingerprint
        ):
            return make_error(
                msg.id,
                ErrorCode.SESSION_REVISION_MISMATCH,
                "The supplied root grant conflicts with the current binding revision.",
                details={"current_revision": current.revision},
            )
        previous_binding = self._session_bindings.get(binding.session_id)
        active = self._child_sessions.get(binding.session_id)
        active_is_live = active is not None and not active.task.done()
        replaced_child = active_is_live and previous_binding != binding
        if replaced_child:
            await self._stop_child_session(binding.session_id)
        self._remember_binding(binding)
        started_child = not active_is_live or replaced_child
        try:
            if started_child:
                await self._start_child_session(binding)
            await self._write_control_audit(
                "RESTORE_SESSION",
                request_id=msg.id,
                session_id=binding.session_id,
                details={
                    "allowed_root": str(binding.allowed_root),
                    "fingerprint": binding.fingerprint,
                    "revision": binding.revision,
                },
            )
        except Exception:
            if started_child:
                await self._stop_child_session(binding.session_id)
            if previous_binding is None:
                self._session_bindings.pop(binding.session_id, None)
            else:
                self._remember_binding(previous_binding)
                if replaced_child:
                    try:
                        await self._start_child_session(previous_binding)
                    except Exception:
                        logger.exception(
                            "Failed to restore prior child for session %s",
                            binding.session_id,
                        )
            raise
        return SessionRestoredMessage(
            id=msg.id,
            ts=now_ts(),
            payload=SessionRestoredPayload(
                session_id=binding.session_id,
                allowed_root=str(binding.allowed_root),
                fingerprint=binding.fingerprint,
                revision=binding.revision,
                root_grant=binding.root_grant,
            ),
        )

    async def _handle_detach_session(self, msg: DetachSessionMessage) -> BaseModel:
        async with self._session_lock(msg.payload.session_id):
            return await self._handle_detach_session_locked(msg)

    async def _handle_detach_session_locked(self, msg: DetachSessionMessage) -> BaseModel:
        unavailable = self._control_unavailable(msg.id)
        if unavailable is not None:
            return unavailable
        await self._stop_child_session(msg.payload.session_id)
        binding = self._session_bindings.get(msg.payload.session_id)
        await self._write_control_audit(
            "DETACH_SESSION",
            request_id=msg.id,
            session_id=msg.payload.session_id,
            details={
                "allowed_root": str(binding.allowed_root) if binding is not None else None,
                "revision": binding.revision if binding is not None else None,
            },
        )
        self._session_bindings.pop(msg.payload.session_id, None)
        return make_ack(msg.id)

    @staticmethod
    def _folder_deadline() -> float:
        """When a control request stops waiting for its looks at a folder."""
        return asyncio.get_running_loop().time() + FOLDER_CHECK_SECONDS

    async def _browse(
        self,
        browse_id: str | None,
        directory_ref: str | None,
        call: Callable[[DirectoryBrowser], _T],
        deadline: float,
    ) -> _T:
        """One call into the folder browser, which looks at the folder its
        reference stands for (or the roots, with none), by `deadline`, else
        FolderCheckTimeout. Under _browser_lock: the browser takes one call
        at a time.

        A look given up on may still be in the browser, in its thread, so
        the browser is replaced: every browse under way is over, as after a
        reconnect, and the next request starts one."""
        browser = self._directory_browser
        assert browser is not None
        folder = browser.path_for(browse_id, directory_ref)

        def replace() -> None:
            if self._directory_browser is browser:
                self._directory_browser = browser.fresh()

        return await self._folder_checks.run(
            _BROWSE_ROOTS if folder is None else folder,
            lambda: call(browser),
            deadline=deadline,
            on_abandoned=replace,
        )

    @asynccontextmanager
    async def _session_lock(self, session_id: str) -> AsyncIterator[None]:
        state = self._session_locks.get(session_id)
        if state is None:
            state = _SessionLockState(lock=asyncio.Lock())
            self._session_locks[session_id] = state
        state.users += 1
        try:
            async with state.lock:
                yield
        finally:
            state.users -= 1
            if state.users == 0 and self._session_locks.get(session_id) is state:
                self._session_locks.pop(session_id, None)

    def _remember_binding(self, binding: RootBinding) -> None:
        self._session_bindings.pop(binding.session_id, None)
        self._session_bindings[binding.session_id] = binding
        while len(self._session_bindings) > MAX_SESSION_BINDINGS:
            for session_id in tuple(self._session_bindings):
                active = self._child_sessions.get(session_id)
                if active is None or active.task.done():
                    self._session_bindings.pop(session_id, None)
                    break
            else:
                raise RuntimeError("Local-executor session binding limit reached")

    async def _start_child_session(self, binding: RootBinding) -> None:
        ending = self._paused_chats_ending
        if ending is not None and not ending.done():
            # Chats that a pause cancelled are still ending, perhaps the one
            # for this very session: it has gone before another starts. (The
            # lock below is theirs only once their connections are closed.)
            await asyncio.wait({ending})
        async with self._children_lock:
            if self._paused:
                # An activation that was under way when the pause came: the
                # chats were stopped, or are being, and this one would run on.
                raise RuntimeError("This computer is paused; no chat is started on it")
            live_count = sum(not child.task.done() for child in self._child_sessions.values())
            if live_count >= MAX_ACTIVE_CHILD_SESSIONS:
                raise RuntimeError("Active local-executor session limit reached")
            child_config = self.config.model_copy(deep=True)
            child_config.session_id = binding.session_id
            child_config.allowed_root = binding.allowed_root
            base_audit = (
                self.audit.writer if isinstance(self.audit, SessionAuditWriter) else self.audit
            )
            if not isinstance(base_audit, AuditWriter):
                raise RuntimeError("Child sessions require the mandatory shared audit writer")
            session_audit = SessionAuditWriter(base_audit, binding.session_id)
            child = ShimDaemon(
                child_config,
                token_store=self.token_store,
                audit=session_audit,
                manage_audit_lifecycle=False,
                token_refresh_lock=self._token_refresh_lock,
                machine_work_semaphore=self._machine_work_semaphore,
                computer_use_lock=self._computer_use_lock,
                folder_checks=self._folder_checks,
            )
            self._command_handler.share_with(child._command_handler)
            self._computer_handler.share_with(child._computer_handler)
            child._chat_work = self._local_state
            child._machine_daemon = self
            child._local_llm_handler._inflight_lock = self._local_llm_handler._inflight_lock
            task = asyncio.create_task(child.run(), name=f"local-executor-{binding.session_id}")
            active = _ActiveChild(daemon=child, task=task)
            self._child_sessions[binding.session_id] = active

            def child_finished(finished: asyncio.Task[None]) -> None:
                self._child_finished(binding.session_id, finished)

            task.add_done_callback(child_finished)

    def _child_finished(self, session_id: str, task: asyncio.Task[None]) -> None:
        active = self._child_sessions.get(session_id)
        if active is not None and active.task is task:
            self._child_sessions.pop(session_id, None)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Child session %s stopped: %s", session_id, task.exception())

    async def _stop_child_session(self, session_id: str) -> None:
        async with self._children_lock:
            active = self._child_sessions.pop(session_id, None)
            if active is None:
                return
            # Cancelled before anything here waits, as _shutdown_children does
            # every chat: a stop cut short (a detach under way when the
            # machine's session is revoked) let go of a chat still running.
            connection = self._cancel_child(active)
            await _close_quietly(connection)
            await asyncio.gather(active.task, return_exceptions=True)

    async def _shutdown_children(self) -> None:
        """Stop every chat and wait until it has ended: the machine's, and
        the ones a pause cancelled and is still closing, which are no longer
        among the machine's (_do_as_asked). A stop that didn't wait for
        those closed what the chats share, and wrote that the daemon had
        stopped, while a chat's work could still be ending."""
        await self._close_and_drain_children(self._cancel_children())
        ending = self._paused_chats_ending
        if ending is not None and not ending.done():
            await asyncio.wait({ending})

    async def _stop_the_last_connections_chats(self) -> None:
        """Before a new connection says HELLO: stop the chats the last one
        had, and wait for them. Not while a pause is still closing chats.
        Those are the pause's own (_do_as_asked), cancelled already and
        waited for in its task, and a chat that is to start waits for them
        there (_start_child_session). Waited for here as well, a computer
        that was resumed said nothing to the platform until the last of
        them had ended and written its records."""
        ending = self._paused_chats_ending
        if ending is not None and not ending.done():
            return
        await self._shutdown_children()

    def _cancel_children(self) -> tuple[tuple[str, _ActiveChild, Any], ...]:
        """Cancel every chat, with nothing awaited, for
        _close_and_drain_children to finish. Stopped one after another, each
        waited for in full, a chat held up stopping (its WS_DISCONNECTED
        record waiting on an audit writer that `audit verify` holds, say) left
        the chats after it running their commands, after the machine's
        session was revoked too."""
        return tuple(
            (session_id, active, self._cancel_child(active))
            for session_id, active in self._child_sessions.items()
        )

    @staticmethod
    def _cancel_child(active: _ActiveChild) -> Any:
        """The part of a chat's stop that waits for nothing: it takes no more
        work, and its requests and its session are cancelled. Returns its
        connection, to be closed: the session lets go of it before its
        WS_DISCONNECTED record, and closes it only once that is written."""
        child = active.daemon
        connection = child._ws
        child._running = False
        child._cancel_dispatch_requests()
        active.task.cancel()
        return connection

    async def _close_and_drain_children(
        self, cancelled: tuple[tuple[str, _ActiveChild, Any], ...]
    ) -> None:
        """Close the cancelled chats' connections, all at once and whatever
        holds the children's lock, then wait for their sessions to end."""
        await asyncio.gather(*(_close_quietly(connection) for _, _, connection in cancelled))
        async with self._children_lock:
            for session_id, active, _ in cancelled:
                if self._child_sessions.get(session_id) is active:
                    del self._child_sessions[session_id]
            await asyncio.gather(
                *(active.task for _, active, _ in cancelled), return_exceptions=True
            )

    @staticmethod
    def _directory_listing_payload(listing: DirectoryListing) -> DirectoryListResponsePayload:
        def convert(entry: Any) -> DirectoryReferencePayload:
            return DirectoryReferencePayload(
                directory_ref=entry.directory_ref,
                name=entry.name,
                path=entry.path,
            )

        return DirectoryListResponsePayload(
            browse_id=listing.browse_id,
            current=convert(listing.current) if listing.current is not None else None,
            parent_ref=listing.parent_ref,
            entries=[convert(entry) for entry in listing.entries],
            next_cursor=listing.next_cursor,
            truncated=listing.truncated,
            expires_at=listing.expires_at,
        )

    @staticmethod
    def _attached_payload(binding: RootBinding) -> SessionAttachedPayload:
        return SessionAttachedPayload(
            session_id=binding.session_id,
            allowed_root=str(binding.allowed_root),
            fingerprint=binding.fingerprint,
            revision=binding.revision,
            root_grant=binding.root_grant,
        )

    async def _write_control_audit(
        self,
        op: str,
        *,
        request_id: str | None,
        details: dict[str, Any],
        session_id: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        await self.audit.write(
            op,
            session_id=session_id,
            request_id=request_id,
            details=details,
            result=result,
        )

    async def _audit_control_failure(
        self,
        op: str,
        request_id: str,
        error_code: str,
        details: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> None:
        await self._write_control_audit(
            op,
            request_id=request_id,
            session_id=session_id,
            details=details,
            result={
                "ok": False,
                "exit_code": None,
                "duration_ms": 0,
                "error_code": error_code,
            },
        )

    # ── Preflight ────────────────────────────────────────────────────

    async def _preflight_or_raise(self) -> None:
        """Reject incomplete previews or unverified required OS permissions."""
        try:
            Platform(platform_info.detect_platform())
            Arch(platform_info.detect_arch())
        except ValueError as exc:
            # HELLO can't name this machine, so every connect would fail the
            # same way; stop here instead of retrying forever.
            await self._fail_preflight(
                f"This computer can't run the shim: {exc}. It supports macOS, Linux, "
                "WSL2 and Windows on x86_64 or arm64.",
                missing_permissions=["supported_platform"],
                error_code=ErrorCode.UNSUPPORTED_ARCH,
                permanent=True,
            )
        if self.config.enable_local_llm:
            await self._fail_preflight(
                "Local model routing remains disabled until platform routing and "
                "end-to-end cancellation are supported.",
                missing_permissions=["local_model_preview_disabled"],
                error_code=ErrorCode.CAPABILITY_NOT_GRANTED,
                permanent=True,
            )
        if self.config.enable_recording:
            await self._fail_preflight(
                "Workflow recording is a design preview and remains disabled: "
                "capture and interpretation are incomplete, so the shim will not advertise it.",
                missing_permissions=["recording_preview_disabled"],
                error_code=ErrorCode.CAPABILITY_NOT_GRANTED,
                permanent=True,
            )
        if not self.config.enable_computer_use:
            return
        try:
            await self._preflight_computer_use()
        except Exception as exc:
            # Nothing found of computer use keeps the computer from
            # connecting, and nothing that goes wrong while looking does
            # either: an error here ended the start before it connected.
            logger.warning("The check of computer use at the start failed", exc_info=True)
            self._computer_use_works("not_starting", f"its check at the start failed: {exc}")

    async def _preflight_computer_use(self) -> None:
        """Computer use needs cua-driver, and on macOS its Accessibility and
        Screen Recording grants: without Screen Recording a capture shows
        only the wallpaper and menu bar.

        Nothing found here keeps the computer from connecting. Computer use
        is on unless a person turned it off, so a computer where it can't
        work (no driver, a driver that won't answer, a grant macOS has not
        given) is an ordinary one: it connects for files and commands, and
        says why computer use is not working (_computer_use_works). HELLO
        leaves computer use out: it offers it only once it finds the
        driver, and on macOS only once a session's check of the grants has
        passed (permissions_granted)."""
        driver = self._computer_handler.driver
        child = self._computer_handler.shares_a_driver
        plat = platform_info.detect_platform()
        if plat == "wsl2":
            # Never offered there, with a driver or without: HELLO says so
            # (_build_hello), and there is nothing to look for.
            return
        on_macos = plat == "darwin"
        # Looked for off the event loop, which the machine's other sessions
        # share, and once for all of them (CuaDriverBridge.find_binary). A
        # stalled mount on PATH or sys.path holds the look as long as it
        # stalls, and this comes before the session connects, its file and
        # shell work with it: past the wait (a chat's, or the machine's start)
        # the session goes on without the rest of this check. The look goes
        # on, and HELLO waits for it within its own wait.
        wait = handlers.CHILD_DRIVER_WAIT_SECONDS if child else DRIVER_PREFLIGHT_SECONDS
        try:
            async with asyncio.timeout(wait):
                found = await driver.find_binary()
        except TimeoutError:
            logger.warning(
                "Looking for cua-driver took longer than %g s: a folder on PATH, or one "
                "Python imports from, may be on a mount that isn't answering. Going on "
                "without computer use until the look finds the driver%s.",
                wait,
                " and a session's check of the macOS permissions passes" if on_macos else "",
            )
            return
        if found is None:
            self._computer_use_works("missing", self._why_no_driver())
            return
        if not on_macos:
            return
        if child:
            await self._check_the_macos_grants()
            return
        # The machine's own check is made in full, and waited for only so
        # long here: this comes before the machine connects, and its files
        # and commands with it. A driver that is slow to start, or to
        # answer, held the start for as long as it took (a minute and a
        # half, for one that hangs), on every Mac now that computer use is
        # on unless turned off. Past the wait the machine connects without
        # computer use; the check goes on, and HELLO is said again once it
        # has passed (_hello_again_once_computer_use_can_be_offered).
        check = self._the_machines_grants_check()
        try:
            await asyncio.wait({check}, timeout=DRIVER_PREFLIGHT_SECONDS)
        except asyncio.CancelledError:
            check.cancel()
            raise
        if not check.done():
            self._computer_use_works(
                "not_starting",
                "cua-driver has not started, or has not answered for the macOS permissions, "
                f"within {DRIVER_PREFLIGHT_SECONDS:g} s. It is still waited for, and HELLO "
                "is said again once the check has passed.",
            )
        elif not check.cancelled():
            # What the check raised, if it raised: as when it was awaited.
            check.result()

    def _the_machines_grants_check(self) -> asyncio.Future[None]:
        """The machine's own check of the macOS grants: the one under way,
        or a new one, which goes on whoever stops waiting for it (the
        machine's start, past DRIVER_PREFLIGHT_SECONDS) until it is done or
        the daemon ends (_end_the_grants_check)."""
        check = self._grants_check
        if check is None or check.done():
            check = self._grants_check = asyncio.ensure_future(self._check_the_macos_grants())
            check.add_done_callback(lambda done: done.cancelled() or done.exception())
        return check

    async def _check_the_macos_grants(self) -> None:
        """Start the driver, if it isn't running, and ask it for the
        Accessibility and Screen Recording grants (_preflight_computer_use).
        What it finds is said (_computer_use_works) and kept on the driver
        (permissions_granted), which HELLO goes by."""
        driver = self._computer_handler.driver
        child = self._computer_handler.shares_a_driver
        try:
            if child:
                # Another chat's call can hold the shared driver far longer
                # than the platform waits for this session to connect, and a
                # driver that takes the check can stall: the whole check, its
                # run as well as its start, ends within a brief wait, without
                # waiting for the stop of a driver that overran it (the stop
                # keeps the driver's turn), and then the session goes ahead
                # unchecked (below).
                start_by = asyncio.get_running_loop().time() + handlers.CHILD_DRIVER_WAIT_SECONDS
                await driver.snapshot(deadline=start_by)
                left = max(start_by - asyncio.get_running_loop().time(), 0)
                timeout = min(PERMISSION_CHECK_SECONDS, left)
            else:
                await driver.snapshot()
                timeout = PERMISSION_CHECK_SECONDS
            result = await self._computer_handler.call_driver(
                "check_permissions",
                {"prompt": False, "session": self._computer_handler.session_label},
                timeout=timeout,
                wait_for_stop=not child,
            )
        except TimeoutError:  # CallNotStarted too
            if not child:
                self._computer_use_works(
                    "not_starting",
                    "cua-driver did not report its permissions in time. Run `autogpt-shim doctor`.",
                )
                return
            # A child session's check waited behind another chat's call on the
            # shared driver, which is busy working, or the driver took it and
            # didn't answer in time: the grants are the app's, checked when the
            # parent started, so the session goes ahead with what that check
            # came to rather than end after activation reported it ready.
            logger.info(
                "Skipped the computer-use permission check: the shared driver didn't "
                "answer it in time"
            )
            return
        except DriverUnavailable as exc:
            self._computer_use_works(
                "missing" if exc.code == ErrorCode.DEPENDENCY_MISSING else "not_starting",
                f"Could not check computer-use permissions: {exc.message} "
                "Run `autogpt-shim doctor`.",
            )
            return
        except McpError as exc:
            self._computer_use_works(
                "not_starting",
                f"cua-driver could not check computer-use permissions: {exc.message}. "
                "Run `autogpt-shim doctor`.",
            )
            return
        structured = result.get("structuredContent")
        granted = {
            name: isinstance(structured, dict) and structured.get(name) is True
            for name in ("accessibility", "screen_recording")
        }
        missing = [name for name, ok in granted.items() if not ok]
        if not missing:
            driver.permissions_granted = True
            if self._chat_work is not None:
                # A chat's session found the grants that the machine's own
                # start did not, and its HELLO offers computer use: what
                # this computer's other programs were told then is no
                # longer so. (The machine's own HELLO says it for itself.)
                self._chat_work.computer_use_works()
            return
        # HELLO goes by this, for every session that shares the driver. A
        # grant that an earlier check found and this one doesn't (taken away
        # in System Settings since) must not leave computer use offered: a
        # check that found one missing used to end the session, and now
        # goes on, so it takes the earlier yes back itself.
        driver.permissions_granted = False
        labels = {"accessibility": "Accessibility", "screen_recording": "Screen Recording"}
        problem = "+".join(missing)
        self._computer_use_works(
            problem,
            f"{' and '.join(labels[name] for name in missing)} permission not granted to "
            "the app that runs the local executor. Run `autogpt-shim doctor` to have macOS "
            "ask for it, grant it in System Settings, under Privacy & Security, then start "
            "the shim again.",
        )

    def _end_the_grants_check(self) -> None:
        """Cancel the machine's check of the macOS grants, if it is still
        under way: the driver it asks is about to be stopped."""
        check, self._grants_check = self._grants_check, None
        if check is not None and not check.done():
            check.cancel()

    def _computer_use_works(self, problem: str | None = None, detail: str = "") -> None:
        """Say whether computer use, which is turned on, works on this
        computer: to its other programs (`autogpt-shim status`, the tray),
        in a sentence a person reads (local_state.NO_COMPUTER_USE), and in
        the log, with `detail`, which has what to do about it.

        `problem` is why it doesn't. The session goes on either way: what
        can't work is left out of HELLO, and files and commands are
        untouched by it. Logged when it changes, and not at each HELLO of
        a connection that comes and goes.

        A chat's session tells the machine's state what it finds, as the
        machine's own does (_told_of_computer_use): the driver, the
        desktop and the grants are the computer's, not the chat's. A
        driver that was removed since the machine started, or a grant
        that was taken away, is found by the next chat's session and by
        nothing else until the machine connects again."""
        if problem != self._computer_use_problem:
            was, self._computer_use_problem = self._computer_use_problem, problem
            if problem is not None:
                # A chat's session finds what the machine's own found, and
                # said, when it started: not a warning for each chat.
                again = self._computer_handler.shares_a_driver
                logger.log(
                    logging.INFO if again else logging.WARNING,
                    "Going on without computer use, for files and commands: %s",
                    detail,
                )
            elif was is not None:
                logger.info("Computer use works on this computer now")
        told = self._told_of_computer_use
        if told is not None:
            told.computer_use_works(problem)

    @property
    def _told_of_computer_use(self) -> DaemonState | None:
        """The state this computer's other programs read, which is told
        whether computer use works: the machine's own, and for a chat's
        session the machine's that started it. None for a daemon that
        keeps none (a connection for one chat alone, `--session-id`):
        its log says it."""
        return self._local_state if self._local_state is not None else self._chat_work

    async def _fail_preflight(
        self,
        message: str,
        *,
        missing_permissions: list[str],
        error_code: ErrorCode,
        permanent: bool = False,
    ) -> Never:
        try:
            await self.audit.write(
                "DAEMON_PREFLIGHT_FAILED",
                request_id=new_id(),
                details={
                    "missing_permissions": missing_permissions,
                    "platform": platform_info.detect_platform(),
                    "hint": "Run `autogpt-shim doctor` and grant required access.",
                },
                result={
                    "ok": False,
                    "exit_code": 78,
                    "duration_ms": 0,
                    "error_code": error_code.value,
                },
            )
        except Exception as exc:
            raise DaemonPreflightError(
                f"{message} Mandatory preflight audit write also failed.", permanent=permanent
            ) from exc
        raise DaemonPreflightError(message, permanent=permanent)


__all__ = [
    "MAX_WEBSOCKET_MESSAGE_BYTES",
    "DaemonAuthenticationError",
    "DaemonPreflightError",
    "ShimDaemon",
]
