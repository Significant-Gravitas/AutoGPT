"""
Audit log — JSONL records chained by HMAC-SHA256 over canonical JSON (RFC 8785
with Python's float spelling; see docs/AUDIT_LOG.md).

Format and verification algorithm live in docs/AUDIT_LOG.md. This module is a
faithful implementation; if you change behavior here, update the doc first.

Design notes:

- One record per write. Each `write()` rebuilds the JCS canonical form of the
  record (sans `hmac`), computes the HMAC, appends the full JSON line, fsyncs.
- The chain is keyed by a per-machine 32-byte secret stored in the OS keychain.
  A legacy audit-only fallback exists; OAuth tokens always require keyring.
- Rotation: 64 MiB hard cap or 30 days since the first record, whichever comes
  first. Rotated files keep their tail (`audit.log.{YYYYMMDD-HHMMSS}`); the
  new file starts at `seq=1` with `prev_hmac=null`.

The verification entry point (`AuditWriter.verify`) is intentionally
synchronous and dependency-free so an offline operator can run it without
spinning up the full shim.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime as _dt
import errno
import functools
import hmac
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import IO, Any

from . import packaged
from .keychain import EARLIER_SERVICE
from .keychain import SERVICE as KEYCHAIN_SERVICE

logger = logging.getLogger(__name__)


# Rotation thresholds — match docs/AUDIT_LOG.md "Rotation" table.
ROTATE_MAX_BYTES = 64 * 1024 * 1024
ROTATE_MAX_AGE_SECONDS = 30 * 24 * 60 * 60

# The key's account in the keychain, under the name the sign-in is kept
# under too (keychain.SERVICE).
KEYCHAIN_AUDIT_KEY_USERNAME = "audit_key"


# ── JCS canonicalization ─────────────────────────────────────────────────────


def _canonical_number(n: int | float) -> str:
    """Number text for the canonical form: RFC 8785 for ints and bools,
    Python's `repr` for floats.

    `repr` is the shortest round-trippable form, but an integer-valued float
    keeps its `.0` (`1712345678.0`, where RFC 8785 writes `1712345678`) and
    exponents use Python's spelling. Existing chains are HMACed over this
    text, so it can only change with a versioned log format (AUDIT_LOG.md).
    """
    if isinstance(n, bool):  # bool is an int subclass; handle before int
        return "true" if n else "false"
    if isinstance(n, int):
        return str(n)
    if isinstance(n, float):
        if n != n:  # NaN
            raise ValueError("NaN cannot be JCS-canonicalized")
        if n in (float("inf"), float("-inf")):
            raise ValueError("Infinity cannot be JCS-canonicalized")
        # Python's repr already gives shortest round-trippable representation.
        return repr(n)
    raise TypeError(f"Not a number: {type(n)!r}")


def _canonicalize(value: Any) -> str:
    """Hand-rolled RFC 8785 JCS subset: sorted keys, no whitespace, ascii-safe.

    We avoid the optional `rfc8785` dependency to keep the wheel small. The
    inputs we canonicalize are strictly the JSON shapes documented in
    AUDIT_LOG.md (str/int/float/bool/None/list/dict), so the JCS subset is
    sufficient. If we ever need to canonicalize arbitrary user-supplied JSON
    (e.g., for inbound verification of foreign logs) we should swap to the
    `rfc8785` package.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _canonical_number(value)
    if isinstance(value, str):
        # json.dumps with ensure_ascii=False, separators set, gives a JCS-
        # compatible string encoding (RFC 8785 §3.2.2 references RFC 8259).
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(_canonicalize(v) for v in value) + "]"
    if isinstance(value, dict):
        # Keys are sorted by code point. RFC 8785 §3.2.3 sorts by UTF-16
        # code unit, which differs for keys with characters above U+FFFF,
        # and `details` keys can be anything a request carried. Changing it
        # would change existing records' HMAC input; AUDIT_LOG.md says so.
        items = sorted(value.items(), key=lambda kv: kv[0])
        return (
            "{"
            + ",".join(f"{json.dumps(k, ensure_ascii=False)}:{_canonicalize(v)}" for k, v in items)
            + "}"
        )
    raise TypeError(f"Cannot canonicalize {type(value)!r}")


def _utf8_safe(value: Any) -> Any:
    """`value` with every string UTF-8 can encode. A POSIX path whose bytes
    aren't UTF-8 decodes to lone surrogates, which it can't, and a record
    that raised was dropped while the operation went ahead; those code points
    are kept as `\\udcXX` escapes."""
    if isinstance(value, str):
        if _encodes(value):
            return value
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, dict):
        # An escaped key can spell another key of the same object, which
        # would drop one of the two values. In an object with a key to
        # escape, every key's backslashes are doubled first, so an escape's
        # single backslash can't match a key's own. Others stay as they are.
        double = any(isinstance(key, str) and not _encodes(key) for key in value)
        return {_utf8_safe_key(key, double): _utf8_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_utf8_safe(item) for item in value]
    return value


def _utf8_safe_key(key: Any, double: bool) -> Any:
    if double and isinstance(key, str):
        key = key.replace("\\", "\\\\")
    return _utf8_safe(key)


def _encodes(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def canonical_bytes(record: dict[str, Any]) -> bytes:
    """Public entry point — returns the JCS bytes used for HMAC input."""
    return _canonicalize(record).encode("utf-8")


# ── Verification result types ────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Violation:
    """One verification failure. `seq` is the (claimed) seq of the bad record,
    or None when the failure happens before we could parse any record."""

    kind: str  # one of: "parse_error", "hmac_mismatch", "chain_break",
    #                   "sequence_gap", "truncated", "missing_field",
    #                   "duplicate_seq"
    seq: int | None
    message: str


# ── Audit writer ─────────────────────────────────────────────────────────────


class AuditWriter:
    """Append-only JSONL writer for the audit log.

    Use `await writer.write(...)` from anywhere in the daemon's event loop.
    For shim-internal events prefer the typed convenience methods (e.g.,
    `await writer.shim_start(machine_id)`).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        audit_key: bytes,
        *,
        shim_version: str | None = None,
        session_id: str | None = None,
        machine_id: str | None = None,
    ) -> None:
        if not audit_key or len(audit_key) < 16:
            raise ValueError("audit_key must be at least 16 bytes")
        self.path = Path(path)
        self.audit_key = audit_key
        self._shim_version = shim_version or _detect_shim_version()
        self._default_session_id = session_id
        self._default_machine_id = machine_id
        self._lock = asyncio.Lock()
        # The daemon and `autogpt-shim audit` commands each have a writer for
        # one log, so every read of the chain state, append and rotation also
        # holds this lock file. Its name keeps it out of list_rotated_files.
        self._file_lock_path = _lock_path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock(self._file_lock_path):
            # One an older version made has the umask's mode.
            _chmod_owner_only(self._file_lock_path)
            if self.path.exists():
                try:
                    violations = self.verify(self.path, audit_key)
                except OSError:
                    # Storage, not the log's contents: the caller decides
                    # whether a retry can fix it.
                    raise
                except Exception as exc:
                    raise AuditLogCorruptError(
                        "Existing audit log cannot be verified; refusing to append"
                    ) from exc
                if violations:
                    raise AuditLogCorruptError(
                        "Existing audit log failed verification; refusing to append"
                    )
            self._seq, self._prev_hmac = self._load_tail_state(self.path)
            # The first record of the chain this writer is on: what tells
            # its own log, cut short, from another (_take_up_the_log_as_it_is).
            self._first_hmac = _first_hmac(self.path)
            # Evidence of a loss found under this writer that isn't in the
            # log yet (_take_up_the_log_as_it_is): the next record, for a
            # log that was cut back, which no rotation may come before; and
            # the last record known of each log that was emptied, removed or
            # replaced, in the order they were found, until its
            # AUDIT_RECORDS_REMOVED is written.
            self._cut_back_to_show = False
            self._removals_to_record: list[tuple[int, str]] = []
            # 0600 on POSIX; on Windows the file keeps its folder's ACL.
            if not self.path.exists():
                # Create empty so first write can fsync against an existing inode
                # and we can set 0600 once instead of after every append.
                _create_owner_only(self.path)
            else:
                # One an older version made, or one someone loosened, would
                # stay readable by other accounts as it grows.
                _chmod_owner_only(self.path)
            self._file_state = _file_identity(self.path)

    # ── Defaults wiring ──────────────────────────────────────────────────

    def set_session_id(self, session_id: str | None) -> None:
        """Updated after HELLO_ACK assigns a session."""
        self._default_session_id = session_id

    def set_machine_id(self, machine_id: str | None) -> None:
        self._default_machine_id = machine_id

    # ── Core write ───────────────────────────────────────────────────────

    async def write(
        self,
        op: str,
        *,
        session_id: str | None = None,
        machine_id: str | None = None,
        request_id: str | None,
        details: dict[str, Any],
        result: dict[str, Any] | None = None,
    ) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._write_sync,
                op,
                session_id if session_id is not None else (self._default_session_id or "-"),
                machine_id if machine_id is not None else (self._default_machine_id or "-"),
                request_id,
                details,
                result or {"ok": True, "exit_code": None, "duration_ms": 0, "error_code": None},
            )

    def _write_sync(
        self,
        op: str,
        session_id: str,
        machine_id: str,
        request_id: str | None,
        details: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        with _file_lock(self._file_lock_path):
            # Another writer may have rotated or appended since this one last
            # wrote; chain onto what the file holds now, if this writer's
            # records are still there.
            if _file_identity(self.path) != self._file_state:
                self._take_up_the_log_as_it_is()
            if self._removals_to_record:
                self._record_the_removals()
            # Rotate before writing if we'd cross a threshold. Rotation resets
            # the in-memory chain state. Not with a cut-back log's evidence
            # still to write: this record, which follows one that is gone.
            # Rotated first, the shortened log is a valid chain in its
            # rotated file, the new log is another, and nothing shows the
            # loss.
            if not self._cut_back_to_show:
                self._maybe_rotate()
            self._append_record(op, session_id, machine_id, request_id, details, result)
            self._cut_back_to_show = False
            self._file_state = _file_identity(self.path)

    def _take_up_the_log_as_it_is(self) -> None:
        """Set where the chain stands for a log that isn't as this writer
        left it. Called with the log's lock held.

        The log changes under a writer when another writer appends to it
        (two shims; a shim and an `audit` command) or rotates it. Then this
        writer chains on from what the file holds now. It used to do that
        whatever the file held: with the log cut back to record 94 while
        the shim had written 100, its next record became 95, chained to 94.
        The log verified, and records 95 to 100 were gone without a trace.

        A running writer knows the last record it wrote, or found when it
        started, and the first record of the chain it is on. So:

        1. The log still holds its last record, and what follows chains on
           from it: another writer's records. It goes on from the last.
        2. The log is still its chain (the same first record) without its
           last record, or with something after that doesn't chain on: the
           log was cut back or rewritten. Nothing the shim or its commands
           do leaves that. It keeps the chain it had, so its next record
           follows one that isn't there and the log fails verification from
           there on (a sequence gap and a chain break).
        3. The log is another one: empty, gone, or a chain it wasn't on. A
           rotation by another writer leaves that, with this chain whole in
           a rotated file, and the log is taken up as it is. Without a
           rotated file that holds its last record, the records are no
           longer on disk: the log was emptied, removed or replaced, or
           rotated and then pruned. That can't be told from here, so the
           log is taken up all the same, with a record of its own first
           that says so (AUDIT_RECORDS_REMOVED). Breaking the chain there
           would fail the next start over a prune.

        Each of 2 and 3 is said in the shim's own log. The file alone can't
        show either: cut back at its end, it is a valid, shorter chain. A
        log changed while no shim runs has nothing to remember its head
        (docs/AUDIT_LOG.md)."""
        known = self._prev_hmac
        if not isinstance(known, str):
            # Nothing of this writer's to look for: the log was empty, or
            # it is the new one after this writer's own rotation.
            self._adopt()
            return
        last = (self._seq - 1, known)
        carried_on = _chain_after(self.path, last, self.audit_key)
        if carried_on is not None:
            self._seq, self._prev_hmac = carried_on
            return
        first = _first_hmac(self.path)
        if first is not None and first == self._first_hmac:
            logger.error(
                "The audit log at %s no longer holds record %d, the last one this shim "
                "knew, with the records after it: it was cut back or rewritten while the "
                "shim ran. The shim keeps the chain it had, so the log fails `autogpt-shim "
                "audit verify` from its next record on. Keep the file, and move it aside "
                "before the shim is started again.",
                self.path,
                last[0],
            )
            # What shows it in the log is the next record, which isn't
            # written yet (_write_sync).
            self._cut_back_to_show = True
            return
        held = _in_a_rotated_file(self.path, last)
        self._adopt()
        if held:
            return
        logger.error(
            "The audit log at %s is not the one this shim was writing, and no rotated file "
            "holds record %d, the last one it knew: the log was emptied, removed or "
            "replaced while the shim ran, or rotated and then pruned. The log as it is now "
            "is taken up, with an AUDIT_RECORDS_REMOVED record that says so.",
            self.path,
            last[0],
        )
        # Kept until that record is in the log (_record_the_removals): the
        # chain it names is no longer this writer's, so a record that
        # couldn't be written (a full disk) would otherwise never be. Added
        # after any that is still owed, not in its place: the log taken up
        # then may be removed in its turn before the next write, and each
        # of the two is a loss the log has to show.
        self._removals_to_record.append(last)

    def _record_the_removals(self) -> None:
        """Write each AUDIT_RECORDS_REMOVED record that is still owed, in
        the order the removals were found, and owe each no longer once it
        is in the log. Called with the log's lock held, before the record
        that brought the writer here: a failure leaves that one and those
        after it owed for the next write, and neither it nor a failure of
        the record after them writes one twice."""
        while self._removals_to_record:
            last = self._removals_to_record[0]
            self._append_record(
                "AUDIT_RECORDS_REMOVED",
                self._default_session_id or "-",
                self._default_machine_id or "-",
                None,
                {"last_seq": last[0], "last_hmac": last[1]},
                {
                    "ok": False,
                    "exit_code": None,
                    "duration_ms": 0,
                    "error_code": "AUDIT_RECORDS_REMOVED",
                },
            )
            del self._removals_to_record[0]

    def _adopt(self) -> None:
        """Take the chain the log holds now as this writer's."""
        self._seq, self._prev_hmac = self._load_tail_state(self.path)
        self._first_hmac = _first_hmac(self.path)

    def _append_record(
        self,
        op: str,
        session_id: str,
        machine_id: str,
        request_id: str | None,
        details: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        record = _utf8_safe(
            {
                "ts": _now_ts(),
                "session_id": session_id,
                "machine_id": machine_id,
                "shim_version": self._shim_version,
                "request_id": request_id,
                "op": op,
                "details": details,
                "result": _normalize_result(result),
                "seq": self._seq,
                "prev_hmac": self._prev_hmac,
            }
        )
        hmac_hex = hmac.new(self.audit_key, canonical_bytes(record), sha256).hexdigest()
        record["hmac"] = hmac_hex
        self._append(json.dumps(record, ensure_ascii=False) + "\n")
        if self._seq == 1:
            self._first_hmac = hmac_hex
        self._prev_hmac = hmac_hex
        self._seq += 1

    def _append(self, line: str) -> None:
        # Open-append-fsync per record. Slow for high throughput but the
        # audit log is one-line-per-shim-event, not a hot path. A log removed
        # since the last write is recreated owner-only, like the first one.
        # Unbuffered, so that a record cut short can be cut off again with
        # nothing left to write after it; its line ends as text mode's did.
        data = line.replace("\n", os.linesep).encode("utf-8")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        with open(os.open(self.path, flags, 0o600), "ab", buffering=0) as f:
            # Every writer appends holding the log's lock, so this record
            # starts at the log's end as it is now.
            start = os.fstat(f.fileno()).st_size
            try:
                view = memoryview(data)
                while view:
                    written = f.write(view)
                    if not written:
                        raise OSError(errno.EIO, "The audit log took none of the record")
                    view = view[written:]
            except BaseException:
                self._cut_off_part_written(f.fileno(), start, len(data))
                raise
            try:
                os.fsync(f.fileno())
            except OSError:
                # Best-effort: some filesystems (procfs, etc.) reject fsync.
                logger.debug("fsync failed on audit log", exc_info=True)

    def _cut_off_part_written(self, fd: int, start: int, length: int) -> None:
        """Cut off what landed of a record whose write failed part way (a
        full disk), back to `start`, where it began. Left at the log's end,
        it kept every later write from reading the last record, and the next
        start refused the log as tampered with. A record written whole stays,
        and so does a log not as long as when the record began."""
        try:
            size = os.fstat(fd).st_size
            if start < size < start + length:
                os.ftruncate(fd, start)
        except OSError as exc:
            logger.warning(
                "Part of a record that couldn't be written whole is left at the end of the "
                "audit log at %s (%s): until it is cut off, the log fails verification",
                self.path,
                exc,
            )

    # ── Rotation ────────────────────────────────────────────────────────

    def _maybe_rotate(self) -> None:
        try:
            stat = self.path.stat()
        except OSError:
            return
        reason = None
        if stat.st_size >= ROTATE_MAX_BYTES:
            reason = "size"
        elif stat.st_size > 0:
            first_ts = _read_first_ts(self.path)
            if first_ts is not None and (_now_ts() - first_ts) > ROTATE_MAX_AGE_SECONDS:
                reason = "age"
        if reason is None:
            return
        try:
            self._rotate(reason=reason)
        except OSError as exc:
            # Keep appending to the current file; the next write retries.
            logger.warning("Audit rotation failed (%s): %s", reason, exc)

    def force_rotate(self) -> Path | None:
        """Caller-initiated rotation. Returns the rotated-file path, or None
        if the current file was empty (nothing to rotate). Raises OSError if
        the file could not be rotated."""
        with _file_lock(self._file_lock_path):
            with open(self.path, "rb") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() == 0:
                    return None
            return self._rotate(reason="explicit")

    def _rotate(self, *, reason: str) -> Path:
        # If a file with the same timestamp suffix already exists (sub-second
        # double-rotation), tack on a `-N` counter so we never clobber a
        # rotated chain.
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        target = self.path.with_name(f"{self.path.name}.{stamp}")
        counter = 1
        while target.exists():
            target = self.path.with_name(f"{self.path.name}.{stamp}-{counter}")
            counter += 1
        os.replace(self.path, target)
        # The old chain now lives in `target`; whatever is written next starts
        # a new one, even if creating the empty file below fails.
        self._seq = 1
        self._prev_hmac = None
        self._first_hmac = None
        _create_owner_only(self.path)
        self._file_state = _file_identity(self.path)
        logger.info("Rotated audit log (%s) → %s", reason, target.name)
        return target

    # ── Tail-state recovery ─────────────────────────────────────────────

    @staticmethod
    def _load_tail_state(path: Path) -> tuple[int, str | None]:
        """Read the last full line and return (next_seq, prev_hmac)."""
        if not path.is_file() or path.stat().st_size == 0:
            return 1, None
        try:
            last_line = b""
            with open(path, "rb") as file:
                for line in file:
                    if line.strip():
                        last_line = line
            if not last_line:
                return 1, None
            last = json.loads(last_line.decode("utf-8"))
            if not isinstance(last, dict):
                raise ValueError("the last record is not a JSON object")
            return int(last.get("seq", 0)) + 1, last.get("hmac")
        except (OSError, TypeError, ValueError) as exc:
            raise RuntimeError("Existing audit log tail cannot be recovered") from exc

    # ── Shim-internal convenience methods ────────────────────────────────

    async def shim_start(self, machine_id: str) -> None:
        await self.write(
            "SHIM_START",
            machine_id=machine_id,
            request_id=None,
            details={"shim_version": self._shim_version},
            result={"ok": True, "exit_code": None, "duration_ms": 0, "error_code": None},
        )

    async def shim_stop(self, reason: str = "graceful") -> None:
        await self.write(
            "SHIM_STOP",
            request_id=None,
            details={"reason": reason},
        )

    async def ws_connected(self, url: str) -> None:
        await self.write(
            "WS_CONNECTED",
            request_id=None,
            details={"url": url},
        )

    async def ws_disconnected(self, reason: str) -> None:
        await self.write(
            "WS_DISCONNECTED",
            request_id=None,
            details={"reason": reason},
        )

    async def token_refreshed(self) -> None:
        await self.write(
            "TOKEN_REFRESHED",
            request_id=None,
            details={},
        )

    async def config_reloaded(self, granted_capabilities: list[str]) -> None:
        await self.write(
            "CONFIG_RELOADED",
            request_id=None,
            details={"granted_capabilities": granted_capabilities},
        )

    async def jail_violation(self, code: str, path: str, op: str | None = None) -> None:
        await self.write(
            "JAIL_VIOLATION",
            request_id=None,
            details={"code": code, "path": path, "attempted_op": op},
            result={
                "ok": False,
                "exit_code": None,
                "duration_ms": 0,
                "error_code": code,
            },
        )

    # ── Verification ────────────────────────────────────────────────────

    @classmethod
    def verify(
        cls,
        path: str | os.PathLike[str],
        audit_key: bytes,
    ) -> list[Violation]:
        """Chain-verify one audit log file. Returns [] if clean."""
        p = Path(path)
        if not p.is_file():
            return [Violation("truncated", None, f"audit log not found: {p}")]
        with open(p, "rb") as f:
            data = f.read()
        return cls.verify_records(data, audit_key)

    @staticmethod
    def verify_records(data: bytes, audit_key: bytes) -> list[Violation]:
        """Chain-verify the contents of one audit log file. Returns [] if clean."""
        violations: list[Violation] = []
        prev_hmac: str | None = None
        expected_seq = 1
        if not data:
            return []
        # Detect mid-line truncation: file must end with a newline since we
        # always write `json + "\n"`.
        if not data.endswith(b"\n"):
            violations.append(
                Violation(
                    "truncated",
                    None,
                    "audit log does not end with newline — last record truncated",
                )
            )
        for raw in data.splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                # JSONDecodeError and UnicodeDecodeError, and the plain
                # ValueError an integer past Python's 4,300-digit limit raises.
                # RecursionError: a record nested too deeply to parse.
                violations.append(Violation("parse_error", None, f"unparseable line: {exc}"))
                # Can't continue the chain past an unparseable record.
                return violations
            if not isinstance(rec, dict):
                violations.append(Violation("parse_error", None, "record is not a JSON object"))
                return violations
            seq = rec.get("seq")
            if not isinstance(seq, int):
                violations.append(Violation("missing_field", None, "record missing seq"))
                return violations
            if seq != expected_seq:
                violations.append(
                    Violation(
                        "sequence_gap",
                        seq,
                        f"expected seq={expected_seq}, got seq={seq}",
                    )
                )
            record_prev = rec.get("prev_hmac")
            if record_prev != prev_hmac:
                violations.append(
                    Violation(
                        "chain_break",
                        seq,
                        f"prev_hmac mismatch at seq={seq}",
                    )
                )
            stored_hmac = rec.get("hmac")
            if not isinstance(stored_hmac, str):
                violations.append(Violation("missing_field", seq, "record missing hmac"))
                return violations
            shadow = {k: v for k, v in rec.items() if k != "hmac"}
            try:
                canonical = canonical_bytes(shadow)
            except (ValueError, RecursionError) as exc:
                # json.loads takes NaN and Infinity; no record the writer
                # produced can hold one, and canonicalizing them raises. A
                # record that parses can still be nested too deeply for the
                # canonicalizer, which recurses.
                violations.append(Violation("parse_error", seq, f"uncanonicalizable record: {exc}"))
                return violations
            actual = hmac.new(audit_key, canonical, sha256).hexdigest()
            # compare_digest raises TypeError for a non-ASCII str, which no
            # hex digest is, so a damaged one is a plain mismatch.
            if not stored_hmac.isascii() or not hmac.compare_digest(actual, stored_hmac):
                violations.append(
                    Violation(
                        "hmac_mismatch",
                        seq,
                        f"hmac mismatch at seq={seq}",
                    )
                )
            prev_hmac = stored_hmac
            expected_seq = seq + 1
        return violations


# ── Audit key storage ────────────────────────────────────────────────────────


class AuditKeyError(RuntimeError):
    pass


class AuditKeyStorageError(AuditKeyError):
    """The audit key's storage failed: the lock a new key is made under
    couldn't be taken, the file fallback's folder or new key couldn't be
    written, or its key couldn't be read. A storage error, which a restart
    may fix (a full disk, a network mount that timed out) or not (a
    read-only disk): `error` is the OSError that says which, and
    `description` what failed, without it."""

    def __init__(self, description: str, error: OSError) -> None:
        super().__init__(f"{description} ({error})")
        self.description = description
        self.error = error


class AuditKeyUnavailableError(RuntimeError):
    """The OS keychain holding the audit key couldn't be used just now:
    still locked at login, or not started yet. Either can clear on its own,
    so the file fallback doesn't stand in for a keychain that may hold the
    key: its key is a different one, and the log signed with the keychain's
    would no longer verify."""


class AuditLogCorruptError(RuntimeError):
    """The existing audit log failed verification, so nothing is appended to
    it. A restart can't fix this: someone has to look at the log."""


def load_audit_key() -> bytes:
    """The stored audit key, for the audit commands, which read and check
    logs: they never make one, since a new key couldn't check a log another
    key signed, and the daemon would then find its log signed with neither.
    AuditKeyError, or AuditKeyUnavailableError, when none can be read."""
    return get_or_create_audit_key(create=False)


def get_or_create_audit_key(audit_log: Path | None = None, *, create: bool = True) -> bytes:
    """Return the persisted audit key, generating + storing one on first use.

    Prefers the OS keychain. The legacy audit-only fallback requires
    AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE; OAuth tokens have no file fallback.
    With no keychain, the fallback's key is used once it exists, and so it
    is when a keychain that turns up later holds none: that key signed the
    log; without the passphrase to read it, none is made in its place, and
    a start with no keychain up yet waits for one, which may hold the key. A
    new one is made only while `audit_log` (the log the key is for)
    doesn't exist yet, since a log another key signed would never verify
    with it. With `create` false no key is made at all (load_audit_key).
    A key is made under a lock all starts share, after a second look for
    one another start stored meanwhile (_holding_key_lock), and only that
    look decides whether the log rules a new key out: another start may
    store the key and make the log just after the first look.
    """
    try:
        import keyring
        import keyring.errors
    except ImportError:
        holder = "No keyring package is installed, and the file fallback"
        if not _fallback_path().exists():
            # An audit command, which makes no key, stops here.
            _refuse_a_new_key(None, create, holder)
        return _fallback_audit_key(may_make=lambda: _refuse_a_new_key(audit_log, create, holder))
    try:
        _load_keyring_backend(keyring)
        stored = _keychain_audit_key(keyring)
        if stored is not None:
            return _stored_audit_key(stored)
        if _fallback_path().exists() and os.environ.get("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE"):
            # The file fallback made the key while there was no keychain, so
            # it signed the log; a new keychain key couldn't verify it.
            logger.info("The keychain holds no audit key; using the file fallback's.")
            return _fallback_audit_key()
        # An audit command, which makes no key, stops here.
        _refuse_a_new_key(None, create, "The OS keychain")
        with _holding_key_lock():
            # Another start may have stored a key while this one waited: in
            # the keychain (the service, and a `start` run by hand), or in the
            # file fallback (a start that found no keychain), which signed the
            # log. The log is signed with one key.
            stored = _keychain_audit_key(keyring)
            if stored is not None:
                return _stored_audit_key(stored)
            if _fallback_path().exists():
                passphrase = os.environ.get("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE")
                if not passphrase:
                    # The file key may have signed a log, another deployment's
                    # even, as they share the key; a keychain key made now is
                    # the one every start would find first.
                    raise AuditKeyError(
                        "The OS keychain holds no audit key, and the file fallback at "
                        f"{_fallback_path()} holds one, which may have signed a log that a "
                        "new key couldn't verify. Set AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE to "
                        "read it, or move it aside to start with a new key"
                    )
                logger.info("The keychain holds no audit key; using the file fallback's.")
                return _fallback_key_held(_fallback_path(), passphrase)
            _refuse_a_new_key(audit_log, create, "The OS keychain")
            key = secrets.token_bytes(32)
            keyring.set_password(KEYCHAIN_SERVICE, KEYCHAIN_AUDIT_KEY_USERNAME, key.hex())
            return key
    except AuditKeyError:
        raise
    except (keyring.errors.NoKeyringError, keyring.errors.InitError) as exc:
        if not _fallback_path().exists():
            # An audit command, which makes no key, stops here, as does a
            # start without the passphrase to make one. Whether the log
            # rules a new key out is looked at under the lock.
            _no_keychain_yet(exc, None, create=create)
        elif not os.environ.get("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE"):
            # Waited for, as a keychain missing at start is (_no_keychain_yet):
            # it may hold the key the log was signed with, as the file key is
            # every deployment's. One that comes up holding none stops the
            # start for good, under the lock above.
            raise AuditKeyUnavailableError(
                f"No OS keychain is available ({type(exc).__name__}), and the file "
                f"fallback's audit key at {_fallback_path()} can't be read without "
                "AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE, which is not set. A keychain that starts "
                "later is picked up on the next try; otherwise set the passphrase to read "
                "the file key"
            ) from exc
        logger.warning("No usable keychain for the audit key (%s); trying the file fallback.", exc)
        return _fallback_audit_key(
            keyring, may_make=functools.partial(_no_keychain_yet, exc, audit_log, create=create)
        )
    except Exception as exc:
        raise AuditKeyUnavailableError(
            f"The OS keychain couldn't be read for the audit key ({type(exc).__name__}); "
            "it may still be locked"
        ) from exc


def _keychain_audit_key(keyring: Any) -> str | None:
    """What the keychain holds for the audit key, or None: under the name
    people read (keychain.SERVICE), and, where nothing is there, what a
    version before that name kept under its own (keychain.EARLIER_SERVICE).

    A key found under the earlier name is the one the log was signed with,
    so it is the key from then on: it is copied to the name people read,
    and every later read finds it there and never looks under the earlier
    name again. On macOS that look is the one a person is asked about, once
    for each build that makes it, while the earlier item is another
    build's.

    The earlier item is left where it is. It is the same key, which never
    changes, and an older version started on this computer again finds it
    and goes on with the same log, where without it that version would
    refuse the log for good. A value there that is no key is copied
    nowhere: _stored_audit_key says so, and it stays as it is.

    A copy that can't be written is said and done without: the key is the
    right one all the same, and the next read copies it."""
    stored = keyring.get_password(KEYCHAIN_SERVICE, KEYCHAIN_AUDIT_KEY_USERNAME)
    if stored is not None:
        return stored
    earlier = keyring.get_password(EARLIER_SERVICE, KEYCHAIN_AUDIT_KEY_USERNAME)
    if earlier is None:
        return None
    _stored_audit_key(earlier)
    try:
        keyring.set_password(KEYCHAIN_SERVICE, KEYCHAIN_AUDIT_KEY_USERNAME, earlier)
    except Exception as exc:
        # Its kind and not its text, as for every keychain failure.
        logger.warning(
            "The audit key an earlier version kept could not be copied to the name this "
            "one keeps it under (%s). It is used as it is, and copied at a later start.",
            type(exc).__name__,
        )
    return earlier


def _stored_audit_key(stored: str) -> bytes:
    """The keychain's audit key, or AuditKeyError for a value that isn't
    one, which is left in place."""
    try:
        key = bytes.fromhex(stored)
    except ValueError:
        raise AuditKeyError("Stored audit key is malformed; refusing to replace it") from None
    if len(key) != 32:
        raise AuditKeyError("Stored audit key has an invalid length; refusing to replace it")
    return key


@contextmanager
def _holding_key_lock() -> Iterator[None]:
    """Hold, across processes, the lock that a new audit key is made under
    and the file fallback's key is read under. Two starts that each found no
    key would each make one, and the log signed with one would never verify
    with the key the other left stored. The lock sits by the file fallback's
    key, in the person's own folder, so every deployment's start, whatever
    its log, takes the same one, as they share the keychain's key. One that
    can't be taken raises AuditKeyStorageError."""
    # In AUTOGPT_SHIM_FALLBACK_DIR, not at a fixed place in the home folder:
    # the setting is for a home without POSIX locks or permissions (nothing
    # the shim installs sets it), where a lock there would fail the very
    # starts the setting is for. First starts set to different folders take
    # different locks though they share the keychain's key, which is a
    # misconfiguration; docs/AUDIT_LOG.md says so.
    lock = _fallback_path().with_name(".audit-key.lock")
    with contextlib.ExitStack() as stack:
        try:
            lock.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(_file_lock(lock))
        except OSError as exc:
            raise AuditKeyStorageError(
                f"The lock the audit key is made under, {lock}, couldn't be taken", exc
            ) from exc
        yield


def _load_keyring_backend(keyring: Any) -> None:
    """Have keyring pick its backend. One that PYTHON_KEYRING_BACKEND or
    keyring's configuration file names but that can't be loaded (a module
    or class that isn't there, a name without its module) raises
    AuditKeyError: no restart fixes a setting. A backend that loads but
    isn't running yet raises something else, and is waited for as a
    keychain still locked is."""
    try:
        keyring.get_keyring()
    except (ImportError, AttributeError, ValueError) as exc:
        raise AuditKeyError(
            "The keyring backend named by PYTHON_KEYRING_BACKEND or keyring's configuration "
            f"file can't be loaded ({type(exc).__name__}: {exc}). Fix or remove that setting"
        ) from exc


def _refuse_a_new_key(audit_log: Path | None, create: bool, holder: str) -> None:
    """Raise AuditKeyError unless a new audit key may be made: never for the
    audit commands (`create` false), and never while `audit_log`, the log
    the key is for, exists, since a new key couldn't verify a log another
    key signed. `holder` names where no key was found. The log is checked
    with the lock held, once no key turned up there either (None skips it)."""
    if not create:
        raise AuditKeyError(f"{holder} holds no audit key, so there is none to read")
    if audit_log is not None and os.path.lexists(audit_log):
        raise AuditKeyError(
            f"{holder} holds no audit key, but the audit log at {audit_log} was signed "
            "with one, which a new key couldn't verify. Restore that key, or move "
            "the log aside to start a new log with a new key"
        )


def _no_keychain_yet(exc: Exception, audit_log: Path | None, *, create: bool = True) -> None:
    """With no keychain and no file key yet, raise AuditKeyUnavailableError
    unless the file fallback may start a new key.

    The shim can't run without a keychain, which holds its sign-in, so one
    missing at start is most often one that hasn't started yet: a Secret
    Service the desktop session starts after the autostart service, say. It
    is waited for (the daemon exits to be restarted) rather than taken as
    gone, unless the person set the passphrase and no log exists for the
    keychain's key to have signed. Without `create` there is no key to read.
    The log is checked with the lock held, once no key turned up there
    either (None skips it): another start may make the file key and the
    log just after the first look."""
    if not create:
        raise AuditKeyUnavailableError(
            f"No OS keychain is available ({type(exc).__name__}), and the file fallback "
            "holds no audit key, so there is none to read"
        ) from exc
    if not os.environ.get("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE"):
        raise AuditKeyUnavailableError(
            f"No OS keychain is available ({type(exc).__name__}) and "
            "AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE is not set for the file fallback. A keychain "
            "that starts later is picked up on the next try; otherwise set one up"
        ) from exc
    if audit_log is not None and os.path.lexists(audit_log):
        raise AuditKeyUnavailableError(
            f"No OS keychain is available ({type(exc).__name__}), and the audit log at "
            f"{audit_log} was signed with the key it holds, which a new file key couldn't "
            "verify. A keychain that starts later is picked up on the next try; to start a "
            "new log with a file key instead, move it aside"
        ) from exc


def _fallback_audit_key(
    keyring: Any = None, *, may_make: Callable[[], None] | None = None
) -> bytes:
    """Legacy audit-only obfuscation; the existing log authenticates the key.

    This format has no authentication tag or slow password KDF. OAuth tokens
    require an OS keychain, so this is not a headless token-storage solution.
    With `keyring` (the module), a start that found no keychain looks in it
    again under the lock before it makes a file key (_keychain_key_meanwhile).
    `may_make`, called under the lock when there is still no file key, raises
    if none may be made. A storage error making its folder or key, or
    reading its key, raises AuditKeyStorageError.
    """
    fallback_path = _fallback_path()
    folder = fallback_path.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        # A file where the folder belongs, which no restart moves.
        raise AuditKeyError(
            f"The file fallback's folder for the audit key, {folder}, is not a folder"
        ) from None
    except OSError as exc:
        raise AuditKeyStorageError(
            f"The file fallback's folder for the audit key, {folder}, couldn't be made", exc
        ) from exc
    passphrase = os.environ.get("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE")
    if not passphrase:
        raise RuntimeError(
            "No keychain available and AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE is not set. "
            "Either install a keyring backend or set the env var to enable the "
            "encrypted-file fallback."
        )
    # Under the lock a new key is made under: two starts would each write
    # their own, and one could read the other's half written.
    with _holding_key_lock():
        if not fallback_path.exists():
            if keyring is not None:
                stored = _keychain_key_meanwhile(keyring)
                if stored is not None:
                    return stored
            if may_make is not None:
                may_make()
        return _fallback_key_held(fallback_path, passphrase)


def _keychain_key_meanwhile(keyring: Any) -> bytes | None:
    """The keychain's audit key, read with the lock held by a start that found
    no keychain and no file key: one that came up meanwhile may hold a key
    another start stored while this one waited. A file key made then would
    be a second key, and the log signed with it would fail verification at
    the next start, which finds the keychain's first. None while there is
    still no keychain, or it holds no key. A keychain that came up but can't
    be read (locked, say) may hold one: AuditKeyUnavailableError, which the
    start waits out as it does a keychain locked at its first look.

    keyring picks its backend once per process, and one that found no
    keychain keeps its failure backend, which can't see a keychain that came
    up since: a new process looks instead (_look_for_a_keychain_afresh)."""
    try:
        stored = _keychain_audit_key(keyring)
    except AuditKeyError:
        # A value an earlier version left that is no key: said as that.
        raise
    except (keyring.errors.NoKeyringError, keyring.errors.InitError):
        if _kept_no_keychain(keyring):
            _look_for_a_keychain_afresh()
        return None
    except Exception as exc:
        raise AuditKeyUnavailableError(
            f"The OS keychain couldn't be read for the audit key ({type(exc).__name__}); "
            "it may still be locked"
        ) from exc
    return _stored_audit_key(stored) if stored is not None else None


# Run in a new process (packaged.script_command), so that keyring picks its
# backend afresh, as a start does. On a Python it is given this process's
# import path, which `-I` would otherwise leave it without; a packaged shim
# imports from itself, and is given none. It prints `up` when a keychain
# answered and `none` when there is none; nothing it reads is printed.
_FRESH_KEYCHAIN_LOOK = """\
import sys
if sys.argv[3:]:
    sys.path[:] = sys.argv[3:]
import keyring
import keyring.errors
try:
    keyring.get_password(sys.argv[1], sys.argv[2])
except (keyring.errors.NoKeyringError, keyring.errors.InitError):
    print("none")
else:
    print("up")
"""
# A look takes well under a second. One still running by then is most
# likely held by a keychain that is up and waits to be unlocked.
_FRESH_KEYCHAIN_LOOK_TIMEOUT_SECONDS = 30.0


def _kept_no_keychain(keyring: Any) -> bool:
    """Whether keyring settled on its failure backend, for no keychain at
    all, which this process keeps whatever comes up later."""
    from keyring.backends import fail

    try:
        return isinstance(keyring.get_keyring(), fail.Keyring)
    except Exception:
        # No backend to tell by: the look from a new process says.
        return True


def _fresh_keychain_look() -> subprocess.CompletedProcess[bytes]:
    """Run _FRESH_KEYCHAIN_LOOK in a new process and return what it gave."""
    argv = [
        *packaged.script_command("keychain-look"),
        KEYCHAIN_SERVICE,
        KEYCHAIN_AUDIT_KEY_USERNAME,
    ]
    if not packaged.is_packaged():
        argv += [entry for entry in sys.path if isinstance(entry, str) and entry]
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=_FRESH_KEYCHAIN_LOOK_TIMEOUT_SECONDS,
        # No console window of its own on Windows.
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _look_for_a_keychain_afresh() -> None:
    """Raise AuditKeyUnavailableError unless a new process finds no keychain
    either, with the lock held, before the file fallback makes a key.

    This process found none and keeps that finding, but a Secret Service
    that came up since may hold the key another start stored meanwhile; a
    file key made beside it would be a second key. A keychain found now
    sends the start to be started again (it exits 75), and the next start
    finds that keychain for itself. A look that can't start or finish may
    have had one to tell of, so the start waits for that too."""
    if not sys.executable:
        raise AuditKeyUnavailableError(
            "No OS keychain was found, and with no path to this program to run, no new "
            "process can look for one again"
        )
    try:
        looked = _fresh_keychain_look()
    except subprocess.TimeoutExpired as exc:
        raise AuditKeyUnavailableError(
            "No OS keychain was found, and a new process looking for one again didn't "
            "finish (a keychain waiting to be unlocked, say)"
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise AuditKeyUnavailableError(
            "No OS keychain was found, and a new process to look for one again couldn't "
            f"be started ({type(exc).__name__})"
        ) from exc
    lines = looked.stdout.splitlines() if looked.returncode == 0 else []
    answer = lines[-1].strip() if lines else b""
    if answer == b"none":
        return
    if answer == b"up":
        raise AuditKeyUnavailableError(
            "An OS keychain is up now, which this start found missing, and keyring keeps "
            "that finding for the process; exiting to be started again with it, rather "
            "than make a file key beside the key it may hold"
        )
    logger.debug(
        "The new process looking for a keychain exited %s: %s",
        looked.returncode,
        looked.stderr.decode("utf-8", "replace")[-400:],
    )
    raise AuditKeyUnavailableError(
        "No OS keychain was found, and a new process couldn't finish looking for one "
        f"again (exit {looked.returncode}); one may be up but still locked"
    )


def _fallback_key_held(fallback_path: Path, passphrase: str) -> bytes:
    """The file fallback's key, made if there's none yet, with the lock a new
    key is made under already held (_holding_key_lock isn't reentrant)."""
    if fallback_path.exists():
        try:
            blob = fallback_path.read_text(encoding="utf-8").strip()
            salt_hex, ct_hex = blob.split(":", 1)
            salt = bytes.fromhex(salt_hex)
            ciphertext = bytes.fromhex(ct_hex)
            if len(salt) != 16 or len(ciphertext) != 32:
                raise ValueError("Invalid audit key envelope length")
            return _xor_decrypt(passphrase, salt, ciphertext)
        except OSError as exc:
            # Not a malformed key: a storage error (a network mount timing
            # out, say), which a restart may fix, and its errno says whether.
            raise AuditKeyStorageError(
                f"The file fallback's audit key at {fallback_path} couldn't be read", exc
            ) from exc
        except ValueError as exc:
            raise AuditKeyError(
                "Stored audit key fallback is malformed; refusing to replace it"
            ) from exc
    key = secrets.token_bytes(32)
    salt = secrets.token_bytes(16)
    ct = _xor_encrypt(passphrase, salt, key)
    _store_fallback_key(fallback_path, f"{salt.hex()}:{ct.hex()}".encode("ascii"))
    return key


def _store_fallback_key(path: Path, blob: bytes) -> None:
    """Write a new file fallback key whole or not at all: the bytes go to a
    new file beside `path`, owner-only from the start, which is then renamed
    to it. Written in place, a full disk part way through left the key cut
    short, and every later start refused it as malformed. A storage error
    raises AuditKeyStorageError and leaves no file behind."""
    temp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(temp, flags, 0o600), "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        if isinstance(exc, OSError):
            raise AuditKeyStorageError(
                f"The file fallback's audit key couldn't be written to {path}", exc
            ) from exc
        raise
    _chmod_owner_only(path)


def _fallback_path() -> Path:
    # The folder that is set is used as it is. The home folder is looked up
    # only where none is set: the look-up raises for an account that has
    # none, and such an account can still be given a folder by the setting.
    base = os.environ.get("AUTOGPT_SHIM_FALLBACK_DIR")
    if base is None:
        base = str(Path.home() / ".autogpt-local-executor")
    return Path(base) / "audit-key.enc"


def _kdf(passphrase: str, salt: bytes, length: int) -> bytes:
    """Legacy obfuscation stream, without slow password derivation."""
    out = b""
    counter = 0
    while len(out) < length:
        counter += 1
        out += hmac.new(
            passphrase.encode("utf-8"),
            salt + counter.to_bytes(4, "big"),
            sha256,
        ).digest()
    return out[:length]


def _xor_encrypt(passphrase: str, salt: bytes, plaintext: bytes) -> bytes:
    stream = _kdf(passphrase, salt, len(plaintext))
    return bytes(p ^ s for p, s in zip(plaintext, stream))


def _xor_decrypt(passphrase: str, salt: bytes, ciphertext: bytes) -> bytes:
    return _xor_encrypt(passphrase, salt, ciphertext)


class SessionAuditWriter:
    """Bind every write to one session while sharing a single HMAC chain."""

    def __init__(self, writer: AuditWriter, session_id: str) -> None:
        if not session_id:
            raise ValueError("session_id must be nonempty")
        self.writer = writer
        self.session_id = session_id

    @property
    def audit_key(self) -> bytes:
        return self.writer.audit_key

    def set_session_id(self, session_id: str | None) -> None:
        if session_id != self.session_id:
            raise ValueError("A session-bound audit writer cannot change sessions")

    def set_machine_id(self, machine_id: str | None) -> None:
        if machine_id is not None:
            self.writer.set_machine_id(machine_id)

    async def write(
        self,
        op: str,
        *,
        session_id: str | None = None,
        machine_id: str | None = None,
        request_id: str | None,
        details: dict[str, Any],
        result: dict[str, Any] | None = None,
    ) -> None:
        if session_id is not None and session_id != self.session_id:
            raise ValueError("Audit write attempted to cross session boundary")
        await self.writer.write(
            op,
            session_id=self.session_id,
            machine_id=machine_id,
            request_id=request_id,
            details=details,
            result=result,
        )

    async def shim_start(self, machine_id: str) -> None:
        await self.write(
            "SHIM_START",
            machine_id=machine_id,
            request_id=None,
            details={"shim_version": self.writer._shim_version},
        )

    async def shim_stop(self, reason: str = "graceful") -> None:
        await self.write("SHIM_STOP", request_id=None, details={"reason": reason})

    async def ws_connected(self, url: str) -> None:
        await self.write("WS_CONNECTED", request_id=None, details={"url": url})

    async def ws_disconnected(self, reason: str) -> None:
        await self.write("WS_DISCONNECTED", request_id=None, details={"reason": reason})

    async def token_refreshed(self) -> None:
        await self.write("TOKEN_REFRESHED", request_id=None, details={})

    async def config_reloaded(self, granted_capabilities: list[str]) -> None:
        await self.write(
            "CONFIG_RELOADED",
            request_id=None,
            details={"granted_capabilities": granted_capabilities},
        )

    async def jail_violation(self, code: str, path: str, op: str | None = None) -> None:
        await self.write(
            "JAIL_VIOLATION",
            request_id=None,
            details={"code": code, "path": path, "attempted_op": op},
            result={
                "ok": False,
                "exit_code": None,
                "duration_ms": 0,
                "error_code": code,
            },
        )


# ── Helpers ──────────────────────────────────────────────────────────────────


def _detect_shim_version() -> str:
    try:
        from . import __version__  # late import to avoid cycle on cold start

        return __version__
    except Exception:
        return "0.0.0"


def _now_ts() -> float:
    # Plain wall clock; the spec calls for unix epoch seconds. Tests can
    # monkeypatch this if they need determinism.
    return time.time()


def _normalize_result(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure the four result fields per AUDIT_LOG.md exist with the right
    types so JCS canonicalization is stable across writers."""
    out = {
        "ok": bool(result.get("ok", True)),
        "exit_code": result.get("exit_code") if result.get("exit_code") is not None else None,
        "duration_ms": int(result.get("duration_ms", 0)),
        "error_code": result.get("error_code") if result.get("error_code") is not None else None,
    }
    # Coerce exit_code to int when set; the spec types it as int|null.
    if out["exit_code"] is not None:
        try:
            out["exit_code"] = int(out["exit_code"])
        except (TypeError, ValueError):
            out["exit_code"] = None
    return out


def _read_first_ts(path: Path) -> float | None:
    try:
        with open(path, "rb") as f:
            line = f.readline()
        if not line.strip():
            return None
        rec = json.loads(line.decode("utf-8"))
        ts = rec.get("ts") if isinstance(rec, dict) else None
        return float(ts) if ts is not None else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _create_owner_only(path: Path) -> None:
    """Create an empty file at `path` that only its owner can read: 0600 from
    the start, so neither the umask nor a failed chmod can leave it open."""
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    os.close(os.open(path, flags, 0o600))
    _chmod_owner_only(path)


def _chmod_owner_only(path: Path) -> None:
    """0600 on POSIX; no-op on Windows, where the file keeps its folder's ACL.

    A failure is warned about, not fatal: a filesystem without POSIX modes
    (exFAT, an SMB share) refuses every chmod, and the shim still writes the
    log there, readable by whoever the filesystem lets read it."""
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o600)
    except OSError as exc:
        logger.warning(
            "Could not make %s readable by its owner only (%s); other accounts may read it",
            path,
            exc,
        )


def _file_identity(path: Path) -> tuple[int, int, int] | None:
    """Which file is at `path` and how long it is, to notice another writer."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_size


class AuditLockError(RuntimeError):
    """A reader could not take the lock the audit log's writers hold."""


def _lock_path(log: Path) -> Path:
    # The leading dot keeps it out of list_rotated_files.
    return log.with_name(f".{log.name}.lock")


@contextmanager
def holding_log_lock(log: Path) -> Iterator[None]:
    """Hold the lock that every AuditWriter for `log` appends and rotates
    under, so a reader never sees a record half written.

    A reader that can't open the lock file for writing (a read-only volume,
    another account's log) takes the same lock through a read-only handle.
    The read goes ahead unlocked only when the lock file doesn't exist: every
    writer creates it before appending, so then no writer holds it. Any other
    failure raises AuditLockError rather than risk a half-written record.
    """
    lock = _lock_path(log)
    unlocked = False
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(_file_lock(lock))
        except OSError:
            try:
                stack.enter_context(_file_lock(lock, read_only=True))
            except FileNotFoundError:
                unlocked = True
            except OSError as exc:
                raise AuditLockError(f"{lock}: {exc}") from exc
        yield
    # A writer that started meanwhile created the lock file first, and may
    # have been mid-append while this read ran, so the read can't be trusted.
    if unlocked and lock.exists():
        raise AuditLockError(f"{lock}: a writer started during the read; run it again")


@contextmanager
def _file_lock(path: Path, *, read_only: bool = False) -> Iterator[None]:
    """Hold an exclusive lock on `path`, across processes, while the block runs.

    `read_only` opens an existing lock file without creating or writing it;
    flock and msvcrt.locking both lock through a read-only handle. A lock file
    is created 0600: another account that could open it could hold the lock,
    and every audit write would wait on it for good."""
    handle: IO[bytes]
    if read_only:
        handle = open(path, "rb")
    else:
        flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        handle = os.fdopen(os.open(path, flags, 0o600), "a+b")
    with handle:
        if sys.platform == "win32":
            import msvcrt

            # LK_LOCK gives up after ten seconds, so poll LK_NBLCK, which
            # fails with EACCES while another process holds the lock. Any other
            # error is permanent and raised, rather than retried forever.
            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _record_on(line: bytes) -> dict[str, Any] | None:
    """The record a line of the log holds, or None for a line that holds
    none: a blank one, or one that isn't a JSON object."""
    if not line.strip():
        return None
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def removals_recorded(data: bytes) -> list[tuple[int | None, int | None]]:
    """The AUDIT_RECORDS_REMOVED records in a log's contents, each as (its
    seq, the seq of the last record the shim knew before it): what a
    verified log has to say that its chain can't."""
    found: list[tuple[int | None, int | None]] = []
    for line in data.splitlines():
        if b"AUDIT_RECORDS_REMOVED" not in line:
            continue
        record = _record_on(line)
        if record is None or record.get("op") != "AUDIT_RECORDS_REMOVED":
            continue
        details = record.get("details")
        seq, last = (
            record.get("seq"),
            details.get("last_seq") if isinstance(details, dict) else None,
        )
        found.append(
            (seq if isinstance(seq, int) else None, last if isinstance(last, int) else None)
        )
    return found


def _first_hmac(path: Path) -> str | None:
    """The HMAC of the first record in the log at `path`: None for no log,
    an empty one, or a first line that holds no record."""
    try:
        with open(path, "rb") as file:
            for line in file:
                if line.strip():
                    record = _record_on(line)
                    digest = record.get("hmac") if record is not None else None
                    return digest if isinstance(digest, str) else None
    except OSError:
        return None
    return None


def _chain_after(path: Path, last: tuple[int, str], audit_key: bytes) -> tuple[int, str] | None:
    """Where the chain stands in the log at `path`, as the next sequence
    number and the HMAC to chain to, if the log still holds the record
    `last` (its seq and HMAC) and every record after it chains on from it,
    each signed with `audit_key`. None if the record isn't there, or
    something after it doesn't chain on."""
    seq, digest = last
    try:
        needle = digest.encode("ascii")
    except UnicodeEncodeError:
        return None
    found = False
    try:
        with open(path, "rb") as file:
            for line in file:
                if not found:
                    # Parsed only where its HMAC is: the rest of a long log
                    # is read past.
                    if needle in line:
                        record = _record_on(line)
                        found = (
                            record is not None
                            and record.get("seq") == seq
                            and record.get("hmac") == digest
                        )
                    continue
                if not line.strip():
                    continue
                record = _record_on(line)
                if (
                    record is None
                    or record.get("seq") != seq + 1
                    or record.get("prev_hmac") != digest
                    or not _signed(record, audit_key)
                ):
                    return None
                seq, digest = record["seq"], record["hmac"]
    except OSError:
        return None
    return (seq + 1, digest) if found else None


def _signed(record: dict[str, Any], audit_key: bytes) -> bool:
    """Whether a record's HMAC is its own, under `audit_key`."""
    stored = record.get("hmac")
    if not isinstance(stored, str) or not stored.isascii():
        return False
    try:
        canonical = canonical_bytes({k: v for k, v in record.items() if k != "hmac"})
    except (ValueError, RecursionError):
        return False
    return hmac.compare_digest(hmac.new(audit_key, canonical, sha256).hexdigest(), stored)


def _in_a_rotated_file(current: Path, last: tuple[int, str]) -> bool:
    """Whether a rotated file beside the log at `current` holds the record
    `last` (its seq and HMAC): the newest first, as that is where a rotation
    just made puts it."""
    seq, digest = last
    try:
        needle = digest.encode("ascii")
    except UnicodeEncodeError:
        return False
    for rotated in reversed(list_rotated_files(current)):
        try:
            with open(rotated, "rb") as file:
                for line in file:
                    if needle not in line:
                        continue
                    record = _record_on(line)
                    if (
                        record is not None
                        and record.get("seq") == seq
                        and record.get("hmac") == digest
                    ):
                        return True
        except OSError:
            continue
    return False


def list_rotated_files(current: Path) -> list[Path]:
    """Return rotated audit files (oldest first) next to `current`: those
    named as rotation names them, `<log>.YYYYMMDD-HHMMSS` with a `-N` for a
    second rotation within the same second. Any other file is left alone, so
    export doesn't pack it and prune doesn't delete it, and so is a symlink
    or anything else that isn't a regular file, whatever its name."""
    if not current.parent.is_dir():
        return []
    pattern = re.compile(re.escape(current.name) + r"\.(\d{8}-\d{6})(?:-(\d+))?")
    rotated = []
    for path in current.parent.iterdir():
        match = pattern.fullmatch(path.name)
        if match is not None and not path.is_symlink() and path.is_file():
            rotated.append((match.group(1), int(match.group(2) or 0), path))
    return [path for _stamp, _counter, path in sorted(rotated)]


__all__ = [
    "AuditLockError",
    "AuditWriter",
    "ROTATE_MAX_AGE_SECONDS",
    "ROTATE_MAX_BYTES",
    "Violation",
    "SessionAuditWriter",
    "canonical_bytes",
    "get_or_create_audit_key",
    "load_audit_key",
    "holding_log_lock",
    "list_rotated_files",
    "removals_recorded",
]
