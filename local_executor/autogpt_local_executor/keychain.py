"""
The names AutoGPT's items in the OS keychain are kept under.

A person reads the first of them: macOS quotes it in the dialog that asks
before a program reads an item ("... wants to use your confidential
information stored in "AutoGPT" in your keychain"), and lists the item by
it in Keychain Access; Windows' Credential Manager shows it as the
credential's address, and a Linux keyring in the item's label ("Password
for 'audit_key' on 'AutoGPT'"). So it is the product's name and never the
name of a part of it.

What is kept under it, each under an account of its own:

- the sign-in for each AutoGPT this computer connects to
  (auth.KeychainTokenStore),
- the key the audit log is signed with (audit.get_or_create_audit_key),
- the key a recording's buffer is encrypted with, which nothing reads while
  recording is not offered (recording.crypto).

Versions before this one kept the same items under EARLIER_SERVICE. What
they left there is carried over the first time it is read, by the module
whose item it is, and each says how: the sign-in is moved, and the audit
log's key is copied and the earlier item left for an older version to find.
Nothing else under the earlier name is read by this version at all.

This module does not import the keyring package: audit.py goes on without
it, and whoever has it hands it to write() and forget().
"""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)

# What a person reads. tests/test_keychain_names.py holds it to the product's
# name, and every keychain call of the package to these two.
SERVICE = "AutoGPT"
# What versions before this one kept their items under.
EARLIER_SERVICE = "autogpt-local-executor"

# macOS's own tool for the keychain, and how long one call of it may take.
_SECURITY = "/usr/bin/security"
_SECURITY_SECONDS = 15.0
# What macOS answers a program that deletes an item another program wrote
# (errSecInvalidOwnerEdit).
_ANOTHERS_ITEM = -25244


def write(keyring: Any, service: str, account: str, value: str) -> None:
    """Store `value`, in the place of whatever the keychain holds there.

    On macOS the keyring package replaces an item by deleting it and adding
    a new one, and macOS refuses a program's delete of an item another
    program wrote (errSecInvalidOwnerEdit), with no dialog to allow it. The
    Mac build has no lasting identity, so to the keychain each version is
    another program: without more, a version could read the sign-in the
    one before it stored, once a person had allowed it, and then not store
    the pair a refresh brought, which loses the sign-in. So where the
    replacement is refused, the item is deleted through macOS's own tool,
    which is asked nothing, and the value stored again.

    Only for that refusal. A keychain that is locked, or one no dialog can
    be shown for, fails the same call, and deleting then would lose what is
    there with nothing stored in its place."""
    try:
        keyring.set_password(service, account, value)
    except keyring.errors.PasswordSetError as exc:
        if not (_is_anothers(exc) and _deleted_by_macos_own_tool(service, account)):
            raise
        keyring.set_password(service, account, value)


def forget(keyring: Any, service: str, account: str) -> None:
    """Delete an item, and do nothing where there is none. On macOS one
    that another version wrote is deleted through macOS's own tool
    (write says why)."""
    try:
        keyring.delete_password(service, account)
    except keyring.errors.PasswordDeleteError as exc:
        # Not there, or, on macOS, not this program's to delete.
        if _is_anothers(exc):
            _deleted_by_macos_own_tool(service, account)


def _is_anothers(exc: BaseException) -> bool:
    """Whether a failed write or delete was macOS refusing this program an
    item another program wrote: the status the keyring package was given,
    which it keeps as the failure's cause."""
    status = getattr(exc.__cause__, "args", ())[:1]
    return sys.platform == "darwin" and status == (_ANOTHERS_ITEM,)


def _deleted_by_macos_own_tool(service: str, account: str) -> bool:
    """Delete an item with `security delete-generic-password` and say
    whether one was deleted.

    The tool reads nothing: it is given the item's two names, and deleting
    shows no secret."""
    try:
        done = _run_security(["delete-generic-password", "-s", service, "-a", account])
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("macOS's keychain tool could not be run: %s", type(exc).__name__)
        return False
    return done.returncode == 0


def _run_security(arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Run macOS's `security` tool. tests/conftest.py keeps every test from
    the real one: it would delete from the keychain of whoever runs them."""
    return subprocess.run(
        [_SECURITY, *arguments],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=_SECURITY_SECONDS,
    )


__all__ = ["EARLIER_SERVICE", "SERVICE", "forget", "write"]
