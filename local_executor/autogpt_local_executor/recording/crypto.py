"""
At-rest encryption for the recording buffer (§9 "At-rest").

The buffered recording is encrypted on disk under a key DISTINCT from the
audit-chain key — a different trust boundary (§9). Stored in the OS keychain
under its own username, with the same encrypted-file fallback the audit key
uses when no keyring is available.

The cipher itself is the stdlib-only HMAC-stream XOR used elsewhere in the shim
(see audit.py): no extra deps, salt-per-blob, fine against a casual filesystem
snoop. The interpretation route controls whether pixels leave the machine;
structured review data still crosses the shim boundary. This at-rest layer
keeps the retained buffer from sitting in plaintext between capture and review.
"""

from __future__ import annotations

import contextlib
import hmac
import logging
import os
import secrets
import stat
from hashlib import sha256
from pathlib import Path

from ..keychain import SERVICE as KEYCHAIN_SERVICE

logger = logging.getLogger(__name__)

# Under the name the sign-in and the audit key are kept under
# (keychain.SERVICE); a DISTINCT username so the recording key is a separate
# secret from the audit-chain key (§9).
#
# Nothing reads it while recording is not offered: a daemon refuses to start
# with `enable_recording`, and without it no recording begins, so no key is
# asked for (tests/test_keychain_names.py holds a start to that). A key a
# version before keychain.SERVICE made is not carried over: nothing reads a
# recording's buffer back from the disk, so there is nothing an earlier key
# would still open.
KEYCHAIN_RECORDING_KEY_USERNAME = "recording_key"


def _kdf(key: bytes, salt: bytes, length: int) -> bytes:
    """HMAC-SHA256 stream KDF (same construction as audit.py)."""
    out = b""
    counter = 0
    while len(out) < length:
        counter += 1
        out += hmac.new(key, salt + counter.to_bytes(4, "big"), sha256).digest()
    return out[:length]


class RecordingCipher:
    """Symmetric stream cipher over the recording-buffer key.

    `encrypt` prepends a fresh 16-byte salt; `decrypt` reads it back. Both are
    pure functions of (key, salt, data).
    """

    def __init__(self, key: bytes) -> None:
        if len(key) < 16:
            raise ValueError("recording key must be at least 16 bytes")
        self._key = key

    @classmethod
    def create(cls) -> RecordingCipher:
        """Build a cipher over the persisted recording key (minting on first use)."""
        return cls(get_or_create_recording_key())

    def encrypt(self, plaintext: bytes) -> bytes:
        salt = secrets.token_bytes(16)
        stream = _kdf(self._key, salt, len(plaintext))
        ct = bytes(p ^ s for p, s in zip(plaintext, stream))
        return salt + ct

    def decrypt(self, blob: bytes) -> bytes:
        if len(blob) < 16:
            raise ValueError("ciphertext too short")
        salt, ct = blob[:16], blob[16:]
        stream = _kdf(self._key, salt, len(ct))
        return bytes(c ^ s for c, s in zip(ct, stream))


# ── Key storage (distinct from the audit key) ─────────────────────────────────


def get_or_create_recording_key() -> bytes:
    """Return the persisted recording-buffer key, minting one on first use.

    Prefers the OS keychain under a DISTINCT username from the audit key (§9).
    Falls back to an encrypted file gated by AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE,
    symmetric with the audit-key fallback.
    """
    try:
        import keyring

        stored = keyring.get_password(KEYCHAIN_SERVICE, KEYCHAIN_RECORDING_KEY_USERNAME)
        if stored:
            try:
                return bytes.fromhex(stored)
            except ValueError:
                logger.warning("Stored recording key in keychain is not hex; regenerating.")
        key = secrets.token_bytes(32)
        keyring.set_password(KEYCHAIN_SERVICE, KEYCHAIN_RECORDING_KEY_USERNAME, key.hex())
        return key
    except Exception as exc:
        logger.warning("Keychain unavailable for recording key (%s); using fallback.", exc)
        return _fallback_recording_key()


def _fallback_recording_key() -> bytes:
    fallback_path = _fallback_path()
    fallback_path.parent.mkdir(parents=True, exist_ok=True)
    passphrase = os.environ.get("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE")
    if not passphrase:
        raise RuntimeError(
            "No keychain available and AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE is not set. "
            "Either install a keyring backend or set the env var to enable the "
            "encrypted-file fallback for the recording key."
        )
    if fallback_path.is_file():
        try:
            blob = fallback_path.read_text(encoding="utf-8").strip()
            salt_hex, ct_hex = blob.split(":", 1)
            salt = bytes.fromhex(salt_hex)
            stream = _kdf(passphrase.encode("utf-8"), salt, 32)
            return bytes(c ^ s for c, s in zip(bytes.fromhex(ct_hex), stream))
        except (OSError, ValueError) as exc:
            logger.warning("Recording-key fallback unreadable, regenerating: %s", exc)
    key = secrets.token_bytes(32)
    salt = secrets.token_bytes(16)
    stream = _kdf(passphrase.encode("utf-8"), salt, 32)
    ct = bytes(p ^ s for p, s in zip(key, stream))
    _write_owner_only(fallback_path, f"{salt.hex()}:{ct.hex()}".encode("ascii"))
    return key


def _write_owner_only(path: Path, data: bytes) -> None:
    """Write `data` to `path` so that no other local account can ever read it.

    The bytes go into a new temporary file, created owner-only (O_CREAT |
    O_EXCL, mode 0o600) before anything is written to it, and that file then
    replaces `path`. An existing file at `path` is replaced, never rewritten in
    place with its old permissions. If the filesystem leaves the new file
    readable by others anyway, nothing is written and this raises. On Windows
    the mode is a no-op and the file inherits the directory's ACL.
    """
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with open(fd, "wb") as handle:
            if os.name != "nt":
                mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
                if mode & 0o077:
                    raise RuntimeError(
                        f"Refusing to store the recording key in {path.parent}: the "
                        f"filesystem does not keep files private to this user (mode "
                        f"{mode:o}). Install a keyring backend or point "
                        "AUTOGPT_SHIM_FALLBACK_DIR at a directory that supports POSIX "
                        "permissions."
                    )
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _fallback_path() -> Path:
    # The folder that is set is used as it is. The home folder is looked up
    # only where none is set: the look-up raises for an account that has
    # none, and such an account can still be given a folder by the setting.
    base = os.environ.get("AUTOGPT_SHIM_FALLBACK_DIR")
    if base is None:
        base = str(Path.home() / ".autogpt-local-executor")
    return Path(base) / "recording-key.enc"


__all__ = [
    "KEYCHAIN_RECORDING_KEY_USERNAME",
    "RecordingCipher",
    "get_or_create_recording_key",
]
