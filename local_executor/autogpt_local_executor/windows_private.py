"""A folder for the account alone, on Windows.

`os.mkdir(path, mode=0o700)` makes a folder for its owner alone there
(since Python 3.12.4): Windows' own account for the system, the
administrators' group, and "the owner", whoever that is. Who the owner is,
is Windows' to say, and of what a program makes that was started as an
administrator it says the administrators' group, not the account. The
same account's programs, started as any program is, have no way into such
a folder.

So a folder is made here for the account by its own name: the system, the
administrators' group, and the account. That is what the owner's rights
come to wherever the account is the owner, and it holds whichever way the
program was started. What is made in the folder later takes the same from
it.

Windows only: `make` raises OSError anywhere else, and where Windows
refuses.
"""

from __future__ import annotations

import ctypes
import functools
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any

# TOKEN_QUERY, and the account a process runs as among what Windows says
# of what the process runs with (TokenUser in winnt.h).
_TOKEN_QUERY, _TOKEN_USER = 0x0008, 1
# The one revision of a security descriptor written out as text (sddl.h).
_SDDL_REVISION = 1
# What Windows answers where the name is taken already (ERROR_ALREADY_EXISTS
# in winerror.h).
_ALREADY_THERE = 183
# In the text Windows reads a folder's protection from: taking nothing
# from the folder above (P), all rights (FA) for the system (SY), for the
# administrators' group (BA) and for one account more, each handed on to
# what is made inside (OICI).
_FOR = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{account})"


class _SecurityAttributes(ctypes.Structure):
    # SECURITY_ATTRIBUTES (minwinbase.h).
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", wintypes.BOOL),
    ]


def protection(account: str) -> str:
    """What a folder made here is given, as Windows writes it out, for the
    account whose ID is `account`."""
    return _FOR.format(account=account)


@functools.lru_cache(maxsize=1)
def _libraries() -> tuple[Any, Any]:
    """Windows' two libraries this module calls, `advapi32` and `kernel32`,
    with what each call takes and gives: loaded and described once."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.c_void_p]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    return advapi32, kernel32


def make(path: Path) -> None:
    """Make the folder `path` for the account alone. Nothing is done
    where the folder is there already. OSError where Windows could not
    make it, and FileExistsError where something else is there by that
    name."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    advapi32, kernel32 = _libraries()
    described = ctypes.c_void_p()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        protection(_account()), _SDDL_REVISION, ctypes.byref(described), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        given = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), described, False)
        if kernel32.CreateDirectoryW(str(path), ctypes.byref(given)):
            return
        error = ctypes.get_last_error()
    finally:
        kernel32.LocalFree(described)
    if error != _ALREADY_THERE:
        raise ctypes.WinError(error)
    # Made by another start of the program between the caller's look and
    # this call, the same way: taken as it is, as `mkdir(exist_ok=True)`
    # takes one.
    if not path.is_dir():
        raise FileExistsError(error, "A file is where the folder would be", str(path))


@functools.lru_cache(maxsize=1)
def _account() -> str:
    """The ID of the account this process runs as, as Windows writes one
    out (S-1-5-21-…). OSError where Windows gave no answer."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    advapi32, kernel32 = _libraries()
    token = wintypes.HANDLE()
    this = kernel32.GetCurrentProcess()
    if not advapi32.OpenProcessToken(this, _TOKEN_QUERY, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = wintypes.DWORD()
        advapi32.GetTokenInformation(token, _TOKEN_USER, None, 0, ctypes.byref(size))
        held = ctypes.create_string_buffer(size.value)
        if not advapi32.GetTokenInformation(
            token, _TOKEN_USER, held, size.value, ctypes.byref(size)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        # What is held starts with the address of the account's ID.
        account = ctypes.cast(held, ctypes.POINTER(ctypes.c_void_p))[0]
        written = ctypes.c_void_p()
        if not advapi32.ConvertSidToStringSidW(account, ctypes.byref(written)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.wstring_at(written.value)
        finally:
            kernel32.LocalFree(written)
    finally:
        kernel32.CloseHandle(token)


__all__ = ["make", "protection"]
