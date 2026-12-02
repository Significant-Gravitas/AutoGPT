"""Windows job objects: a command and every process it starts, stopped
together.

TerminateProcess ends one process, not the ones it started, so a child that
outlived a command's CTRL_BREAK_EVENT ran on after the command was stopped.
A job holds the command and its descendants, those whose parent has exited
too, and TerminateJobObject ends them all. The command is created suspended
and runs only once it is in its job, so nothing it starts can get out by
starting first. One that can't be put in a job (Windows out of resources,
or an unusual restriction on the job the shim itself runs in) isn't run:
its stop could end it alone, and what it started would run on after a
timeout or a revoked session.

The job doesn't set JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE. With it, closing the
job when a command is done would also end what the command started to
outlive it (`start "" server.exe`), which Linux and macOS leave running. And
it allows JOB_OBJECT_LIMIT_BREAKAWAY_OK: a program that asks for
CREATE_BREAKAWAY_FROM_JOB still starts, and leaves the job, as a POSIX one
may leave its process group.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any

logger = logging.getLogger(__name__)

# The CreateProcess flag that leaves a new process's first thread waiting to
# be resumed (ResumeThread). subprocess doesn't name it.
CREATE_SUSPENDED = 0x00000004

_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_THREAD_SUSPEND_RESUME = 0x0002
_TH32CS_SNAPTHREAD = 0x00000004
# JOBOBJECTINFOCLASS values.
_BASIC_ACCOUNTING_INFORMATION = 1
_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
# ResumeThread's answer when it fails: (DWORD)-1.
_RESUME_FAILED = 0xFFFFFFFF
# The exit code TerminateJobObject gives each process, as Popen.kill() does.
_KILLED_EXIT_CODE = 1


class _ThreadEntry(ctypes.Structure):
    # THREADENTRY32 (tlhelp32.h).
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ThreadID", ctypes.c_uint32),
        ("th32OwnerProcessID", ctypes.c_uint32),
        ("tpBasePri", ctypes.c_int32),
        ("tpDeltaPri", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
    ]


class _BasicAccounting(ctypes.Structure):
    # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION (winnt.h).
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", ctypes.c_uint32),
        ("TotalProcesses", ctypes.c_uint32),
        ("ActiveProcesses", ctypes.c_uint32),
        ("TotalTerminatedProcesses", ctypes.c_uint32),
    ]


class _BasicLimits(ctypes.Structure):
    # JOBOBJECT_BASIC_LIMIT_INFORMATION (winnt.h).
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IoCounters(ctypes.Structure):
    # IO_COUNTERS (winnt.h).
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _ExtendedLimits(ctypes.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (winnt.h). JOB_OBJECT_LIMIT_BREAKAWAY_OK
    # is one of the limits Windows takes only through this structure: in the
    # basic one, SetInformationJobObject refuses it (ERROR_INVALID_PARAMETER).
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_kernel32_lib: Any = None


def _kernel32() -> Any:
    """kernel32, with the signatures of the calls used here."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    global _kernel32_lib
    if _kernel32_lib is None:
        from ctypes import wintypes

        lib = ctypes.WinDLL("kernel32", use_last_error=True)
        handle, dword, boolean = wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL
        signatures: dict[str, tuple[list[Any], Any]] = {
            "CreateJobObjectW": ([ctypes.c_void_p, wintypes.LPCWSTR], handle),
            "SetInformationJobObject": ([handle, ctypes.c_int, ctypes.c_void_p, dword], boolean),
            "QueryInformationJobObject": (
                [handle, ctypes.c_int, ctypes.c_void_p, dword, ctypes.POINTER(dword)],
                boolean,
            ),
            "AssignProcessToJobObject": ([handle, handle], boolean),
            "TerminateJobObject": ([handle, wintypes.UINT], boolean),
            "OpenProcess": ([dword, boolean, dword], handle),
            "OpenThread": ([dword, boolean, dword], handle),
            "ResumeThread": ([handle], dword),
            "CreateToolhelp32Snapshot": ([dword, dword], handle),
            "Thread32First": ([handle, ctypes.c_void_p], boolean),
            "Thread32Next": ([handle, ctypes.c_void_p], boolean),
            "CloseHandle": ([handle], boolean),
        }
        for name, (argtypes, restype) in signatures.items():
            function = getattr(lib, name)
            function.argtypes = argtypes
            function.restype = restype
        _kernel32_lib = lib
    return _kernel32_lib


def _last_error() -> OSError:
    if sys.platform != "win32":
        return OSError("Windows only")
    return ctypes.WinError(ctypes.get_last_error())


class CommandJob:
    """The job object that holds one command's processes."""

    def __init__(self, handle: int) -> None:
        self._handle: int | None = handle

    def has_processes(self) -> bool:
        """Whether any process in the job is still running. True when that
        can't be read, so a stop goes ahead."""
        if self._handle is None:
            return False
        info = _BasicAccounting()
        if not _kernel32().QueryInformationJobObject(
            self._handle,
            _BASIC_ACCOUNTING_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
            None,
        ):
            return True
        return info.ActiveProcesses > 0

    def terminate(self) -> None:
        """End every process in the job."""
        if self._handle is None:
            return
        if not _kernel32().TerminateJobObject(self._handle, _KILLED_EXIT_CODE):
            raise _last_error()

    def close(self) -> None:
        """Let go of the job. Its processes keep running."""
        handle, self._handle = self._handle, None
        if handle is not None:
            _kernel32().CloseHandle(handle)


class JobError(OSError):
    """A command the shim didn't run because it couldn't be put in a job of
    its own, or let run in it. The text is the shim's own, with the system's
    reason, and names no path: it can go to the platform as it is."""


def run_in_job(pid: int) -> CommandJob:
    """Put process `pid`, created suspended (CREATE_SUSPENDED), in a job of
    its own, then let it run. Raises JobError if the job couldn't be made or
    the process couldn't be resumed: the process is then still suspended,
    and a job made for it is ended."""
    kernel32 = _kernel32()
    try:
        job = _job_holding(kernel32, pid)
    except OSError as exc:
        raise JobError(
            f"the command was not run: it could not be put in a job of its own, "
            f"which a stop needs to end what it starts ({exc})"
        ) from exc
    try:
        _resume(kernel32, pid)
    except OSError as exc:
        try:
            job.terminate()
        except OSError as not_ended:
            # Said here and not raised: it would take the place of the
            # failure that kept the command from running, which is what the
            # request is refused for. The process is still suspended, and
            # the caller ends it.
            logger.warning(
                "The job of a command that could not be let run could not be ended: %s",
                not_ended,
            )
        finally:
            job.close()
        raise JobError(
            f"the command was not run: it could not be let run in its job ({exc})"
        ) from exc
    return job


def _job_holding(kernel32: Any, pid: int) -> CommandJob:
    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        raise _last_error()
    job = CommandJob(handle)
    try:
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_BREAKAWAY_OK
        if not kernel32.SetInformationJobObject(
            handle, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise _last_error()
        process = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not process:
            raise _last_error()
        try:
            if not kernel32.AssignProcessToJobObject(handle, process):
                raise _last_error()
        finally:
            kernel32.CloseHandle(process)
    except BaseException:
        job.close()
        raise
    return job


def _resume(kernel32: Any, pid: int) -> None:
    """Resume the threads of process `pid`: a process created suspended has
    one, which subprocess doesn't keep a handle to."""
    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        raise _last_error()
    resumed = 0
    try:
        entry = _ThreadEntry()
        entry.dwSize = ctypes.sizeof(_ThreadEntry)
        more = kernel32.Thread32First(snapshot, ctypes.byref(entry))
        while more:
            if entry.th32OwnerProcessID == pid:
                thread = kernel32.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if thread:
                    try:
                        if kernel32.ResumeThread(thread) != _RESUME_FAILED:
                            resumed += 1
                    finally:
                        kernel32.CloseHandle(thread)
            more = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    if not resumed:
        raise OSError(f"process {pid} could not be resumed")


# The jobs whose processes Windows ends when this process does
# (end_with_this_process), each by the process it was made for, and kept
# open until that one's is settled (let_what_is_left_run, end_what_is_left)
# or this process ends.
_ends_with_this_process: dict[int, int] = {}


def end_with_this_process(pid: int) -> None:
    """Put process `pid` in a job of its own that Windows ends when this
    process ends, however it ends: the tray program's daemon, and what the
    daemon started, must not run on after a tray program that crashed or
    was ended from Task Manager, with nothing left to show or stop them.

    The job is closed with this process's last handle to it, and
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE ends what is in it then. (A
    command's job doesn't have that limit: see the top of this file.) Once
    `pid` has ended, its job is settled one of two ways, and nothing of it
    is left to this process's end: what is in it runs on
    (let_what_is_left_run), or is ended (end_what_is_left).

    A job for each process, and not one for all: what one daemon left
    running is then settled when that daemon ends, by how that daemon
    ended, whatever a daemon before or after it did.

    Like a command's job it allows JOB_OBJECT_LIMIT_BREAKAWAY_OK. What the
    daemon starts outside a command's job is in this one alone (the driver
    of computer use, an app that driver opened, and what the app starts in
    turn), and Windows starts no program for one of those that asks for
    CREATE_BREAKAWAY_FROM_JOB in a job that doesn't allow it
    (ERROR_ACCESS_DENIED)."""
    kernel32 = _kernel32()
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise _last_error()
    try:
        _limit(kernel32, job, _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | _JOB_OBJECT_LIMIT_BREAKAWAY_OK)
        process = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
        if not process:
            raise _last_error()
        try:
            if not kernel32.AssignProcessToJobObject(job, process):
                raise _last_error()
        finally:
            kernel32.CloseHandle(process)
    except OSError:
        # Closed with nothing in it, or with a process that is in it after
        # all and then ends: which is what was asked for.
        kernel32.CloseHandle(job)
        raise
    # A number Windows gave out again, whose first process was never
    # settled: that one's job stays open, under no name, to this process's end.
    _ends_with_this_process[pid] = job


def let_what_is_left_run(pid: int) -> None:
    """Let go of the job that `pid` was put in (end_with_this_process):
    what is still in it runs on, also after this process.

    For a daemon that has stopped by itself. What is in its job then is
    what it left running on purpose: an app that computer use opened for a
    person, a program a command started to outlive it. A daemon under a
    service manager leaves those running too, as Linux and macOS do, and a
    person who quits the tray program, or whose tray program is updated,
    must not lose a document for it. With no job for `pid`, there is
    nothing to do.

    The limit is taken off before the job is closed: closed with it, the
    job would end what it holds. Where it can't be taken off, the job is
    kept as it is, and what is in it ends with this process."""
    job = _ends_with_this_process.get(pid)
    if job is None:
        return
    kernel32 = _kernel32()
    _limit(kernel32, job, _JOB_OBJECT_LIMIT_BREAKAWAY_OK)
    del _ends_with_this_process[pid]
    kernel32.CloseHandle(job)


def end_what_is_left(pid: int) -> None:
    """End everything in the job that `pid` was put in
    (end_with_this_process), now, and let go of the job.

    For a daemon that didn't stop when it was asked and had to be ended.
    It stopped nothing it had under way, and nothing else will: a command
    it was running, the driver of computer use. What it had opened for a
    person goes with those: Windows can't tell the one from the other.
    With no job for `pid`, there is nothing to do."""
    job = _ends_with_this_process.pop(pid, None)
    if job is None:
        return
    kernel32 = _kernel32()
    try:
        if not kernel32.TerminateJobObject(job, _KILLED_EXIT_CODE):
            raise _last_error()
    finally:
        # Which ends what the job holds as well, where the call above
        # could not: the limit is still on it.
        kernel32.CloseHandle(job)


def _limit(kernel32: Any, job: int, flags: int) -> None:
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = flags
    if not kernel32.SetInformationJobObject(
        job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
    ):
        raise _last_error()


__all__ = [
    "CREATE_SUSPENDED",
    "CommandJob",
    "end_what_is_left",
    "end_with_this_process",
    "let_what_is_left_run",
    "run_in_job",
]
