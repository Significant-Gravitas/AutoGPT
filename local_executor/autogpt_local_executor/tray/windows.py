"""The Windows tray: an icon in the notification area, its tooltip, and
the menu, drawn from model.View with a handful of Win32 calls.

No package is needed for it. `Shell_NotifyIconW` puts the icon there and
sends the window a message when it is clicked, `TrackPopupMenu` shows the
menu and returns the entry chosen, and a timer on the window's message
loop is the program's tick. The dialogs are `MessageBoxW`.

The window is never shown. It is a top-level one all the same, and not a
message-only one: Explorer announces a new taskbar (`TaskbarCreated`, at a
sign-in and when Explorer restarts) to top-level windows alone, and the
icon has to be added again then.

A question that comes in parts (the first start's, after Setup) is a
window of the app's own (first_window.py). One with buttons of its own
and no parts is a task dialog, which Windows draws: `TaskDialogIndirect`.

What decides anything is outside the calls and tested without them:
`menu_rows` (what each entry looks like), `login_command` (what starts at
login), `starts` (whose entry one is), `runs_from` (whose program one is),
`button_ids`, `tip`, and `administrator_from` and `same_account` (what
Windows' word of the process comes to).
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from ctypes import wintypes
from pathlib import Path
from typing import Any

from .. import packaged, windows_jobs
from . import first_window, model
from .app import CantStartAtLogin
from .model import LISTED_AS, NAME, Action, Asked, Icon, View

logger = logging.getLogger(__name__)

ICONS = Path(__file__).parent / "icons"
# The app's own icon, in the title bar of a window of its own and on the
# taskbar: the picture the program's file and Setup have
# (packaging/standalone/autogpt-shim.spec, scripts/pack_windows_setup.py).
APP_ICON = ICONS / "connected.ico"
# Where Windows keeps what an account starts at its sign-in, which Task
# Manager and Settings list under Startup apps.
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
# The entry's own name there, which no other AutoGPT program takes: the
# desktop app would write over one named for AutoGPT alone. The one name
# Windows lists the app by, as in the Start menu and among the installed
# apps (model.LISTED_AS).
RUN_NAME = LISTED_AS
# The longest command line Windows runs from an entry there, by its
# documentation of the Run keys.
RUN_CHARACTERS = 260
RUN_TOO_LONG = (
    "AutoGPT can't start at login with the options it was started with: together they are "
    "longer than Windows runs at login. A config file in a folder with a shorter path "
    "would fit."
)
# The longest tooltip the notification area takes, without its ending NUL.
TIP_CHARACTERS = 127

MF_STRING, MF_GRAYED, MF_CHECKED, MF_SEPARATOR = 0x0, 0x1, 0x8, 0x800
_WM_DESTROY, _WM_CLOSE, _WM_TIMER, _WM_NULL = 0x0002, 0x0010, 0x0113, 0x0000
_WM_LBUTTONUP, _WM_RBUTTONUP = 0x0202, 0x0205
# The message the icon's clicks arrive as: WM_APP + 1.
_WM_ICON = 0x8001
_NIM_ADD, _NIM_MODIFY, _NIM_DELETE, _NIM_SETFOCUS = 0, 1, 2, 3
_NIF_MESSAGE, _NIF_ICON, _NIF_TIP = 0x1, 0x2, 0x4
_IMAGE_ICON, _LR_LOADFROMFILE, _SM_CXSMICON, _SM_CYSMICON = 1, 0x10, 49, 50
_TPM_RIGHTBUTTON, _TPM_NONOTIFY, _TPM_RETURNCMD = 0x2, 0x80, 0x100
_MB_OK, _MB_YESNO, _MB_QUESTION, _MB_INFORMATION = 0x0, 0x4, 0x20, 0x40
_MB_DEFBUTTON2, _MB_SETFOREGROUND, _MB_TOPMOST, _IDYES = 0x100, 0x10000, 0x40000, 6
_TICK_MILLISECONDS = 1000
# A task dialog's own buttons are numbered from here, in the order they are
# given: above the numbers Windows keeps for OK, Cancel and the rest, the
# second of which a dialog closed by its corner or by Esc answers with.
FIRST_BUTTON_ID = 100
_TDF_ALLOW_DIALOG_CANCELLATION, _TDF_SIZE_TO_CONTENT = 0x8, 0x1000000
# What a task dialog tells its callback once its window is made, and how a
# window is put in front of the others without being moved or sized.
_TDN_CREATED = 0
_HWND_TOPMOST, _SWP_NOSIZE, _SWP_NOMOVE = -1, 0x0001, 0x0002
# The blue "i" of Windows' own, as MAKEINTRESOURCE(-3).
_TD_INFORMATION_ICON = 0xFFFD
# What a process may ask of what it runs with, the two things asked
# (TOKEN_QUERY; TokenElevation and TokenElevationType in winnt.h), and the
# answer for the full one of an account's two ways of running.
_TOKEN_QUERY, _TOKEN_ELEVATION, _TOKEN_ELEVATION_TYPE, _ELEVATION_FULL = 0x0008, 20, 18, 2
# An account's name as `COMPUTER\name` (NameSamCompatible in secext.h),
# with room for the longest; and, of the desktop a process is on
# (WTS_CURRENT_SESSION in wtsapi32.h), the name of who is signed in to it
# and of that account's computer or domain (WTSUserName, WTSDomainName).
_NAME_SAM_COMPATIBLE, _ACCOUNT_CHARACTERS = 2, 512
_WTS_CURRENT_SESSION, _WTS_USER_NAME, _WTS_DOMAIN_NAME = 0xFFFFFFFF, 5, 7


def menu_rows(view: View) -> list[tuple[int, int, str]]:
    """The menu as `AppendMenuW` takes it: each row's flags, its ID and its
    text. An ID is the entry's place in `view.menu`, from 1; a row that
    can't be chosen has none (0), so nothing happens when it is clicked."""
    rows = []
    for place, entry in enumerate(view.menu, start=1):
        if not entry.label:
            rows.append((MF_SEPARATOR, 0, ""))
            continue
        flags = MF_STRING | (0 if entry.enabled else MF_GRAYED)
        flags |= MF_CHECKED if entry.checked else 0
        chosen = place if entry.enabled and entry.action is not None else 0
        rows.append((flags, chosen, entry.label))
    return rows


def tip(view: View) -> str:
    return view.tooltip[:TIP_CHARACTERS]


def login_command(arguments: Sequence[str]) -> str:
    """What the account's sign-in runs: the tray program, with the options
    that say which platform it is for."""
    return subprocess.list2cmdline([*packaged.tray_command(), *arguments])


def starts(entry: str, program: str) -> bool:
    """Whether `entry`, a command the account's sign-in runs, starts
    `program`, whatever options follow it. Windows compares a path without
    regard to case."""
    entry = entry.strip()
    if entry.startswith('"'):
        named = entry[1:].partition('"')[0]
    else:
        named = entry.partition(" ")[0]
    return bool(named) and os.path.normcase(named) == os.path.normcase(program)


def forget_login_entry(program: str) -> bool:
    """Take away the entry that starts the tray program at the account's
    sign-in, if the one it starts is `program`. Whether it did. For the
    app's removal, where the program's own options are not known."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE
        ) as key:
            value, _kind = winreg.QueryValueEx(key, RUN_NAME)
            if not starts(str(value), program):
                return False
            winreg.DeleteValue(key, RUN_NAME)
    except OSError:
        return False
    return True


def runs_from(program: str, folder: str) -> bool:
    """Whether the file `program` is in `folder` or below it. Windows
    compares a path without regard to case."""
    inside = os.path.normcase(folder).rstrip("\\/") + os.sep
    return os.path.normcase(program).startswith(inside)


def programs_running_from(folder: str, *, but: int) -> list[str]:
    """Each program that is running from `folder` or below it, but for
    process `but`, as `<file> (process <pid>)`. For the app's own folder
    before an update: the updater ends every program it finds there.

    A process that can't be opened is another account's, or has ended:
    not one of an app that is installed for this account and runs as it."""
    if sys.platform != "win32":
        return []
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    room = 4096
    while True:
        pids = (wintypes.DWORD * room)()
        filled = wintypes.DWORD()
        if not kernel32.K32EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(filled)):
            # No list, which must not read as "none".
            raise ctypes.WinError(ctypes.get_last_error())
        count = filled.value // ctypes.sizeof(wintypes.DWORD)
        if count < room:
            break
        # As many as there was room for: there may be more.
        room *= 2
    query_limited = 0x1000
    found = []
    for pid in pids[:count]:
        if pid in (0, but):
            continue
        handle = kernel32.OpenProcess(query_limited, False, pid)
        if not handle:
            continue
        try:
            size = wintypes.DWORD(32768)
            name = ctypes.create_unicode_buffer(size.value)
            asked = kernel32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size))
            if asked and runs_from(name.value, folder):
                found.append(f"{os.path.basename(name.value)} (process {pid})")
        finally:
            kernel32.CloseHandle(handle)
    return sorted(found)


def administrator(
    asked: Callable[[], tuple[bool, int]] | None = None,
    accounts: Callable[[], tuple[str, str]] | None = None,
) -> model.Administrator | None:
    """How this process comes to run as an administrator, if it does, by
    Windows' own word of what it runs with (`asked`: _what_it_runs_with)
    and of whose it is (`accounts`: _accounts). None where it doesn't, and
    where Windows could not be asked: said in the log, and never a warning
    of something that is not known. Nor is the account taken for the
    person's own where Windows did not say whose the desktop is."""
    if asked is None:
        if sys.platform != "win32":
            return None
        asked = _what_it_runs_with
    try:
        elevated, kind = asked()
    except OSError as exc:
        logger.warning("Whether AutoGPT runs as an administrator could not be asked (%s)", exc)
        return None
    own = False
    if elevated and kind == _ELEVATION_FULL:
        try:
            own = same_account(*(accounts or _accounts)())
        except OSError as exc:
            logger.warning("Which account is signed in to Windows could not be asked (%s)", exc)
    return administrator_from(elevated, kind, own)


def administrator_from(elevated: bool, kind: int, own: bool = True) -> model.Administrator | None:
    """What Windows' word of a process comes to: whether what it runs with
    is an administrator's (TokenElevation), which of an account's two ways
    of running that is (TokenElevationType), and whether the account is
    the one signed in to Windows at this desktop (`own`).

    An account whose programs run as the person unless one is started as
    an administrator has both ways, and a process started so has the full
    one: it was started so this once. Where the account is not the one
    that is signed in, its name and password were given to start it (what
    Windows asks of a person who is no administrator), and what belongs to
    the account is not the person's. An account with only one way (no User
    Account Control, or Windows' built-in Administrator) runs every
    program as an administrator."""
    if not elevated:
        return None
    if kind == _ELEVATION_FULL:
        return model.Administrator.THIS_START if own else model.Administrator.AS_ANOTHER_ACCOUNT
    return model.Administrator.ALWAYS


def same_account(runs_as: str, signed_in: str) -> bool:
    """Whether two accounts, each as Windows names one (`COMPUTER\\name`),
    are one: Windows takes no account of capitals in either part. A
    desktop nobody is signed in to has no name, and is nobody's own."""
    name = signed_in.rpartition("\\")[2]
    return bool(name) and runs_as.casefold() == signed_in.casefold()


def _accounts() -> tuple[str, str]:
    """The account this process runs as, and the one that is signed in to
    Windows at the desktop it is on, each as `COMPUTER\\name`. OSError
    where Windows gave no answer."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    secur32 = ctypes.WinDLL("secur32", use_last_error=True)
    wtsapi32 = ctypes.WinDLL("wtsapi32", use_last_error=True)
    secur32.GetUserNameExW.restype = ctypes.c_ubyte
    secur32.GetUserNameExW.argtypes = [
        ctypes.c_int,
        ctypes.c_wchar_p,
        ctypes.POINTER(wintypes.ULONG),
    ]
    wtsapi32.WTSQuerySessionInformationW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.DWORD),
    ]
    wtsapi32.WTSFreeMemory.argtypes = [ctypes.c_void_p]
    name = ctypes.create_unicode_buffer(_ACCOUNT_CHARACTERS)
    size = wintypes.ULONG(len(name))
    if not secur32.GetUserNameExW(_NAME_SAM_COMPATIBLE, name, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())

    def of_this_desktop(what: int) -> str:
        held, length = ctypes.c_void_p(), wintypes.DWORD()
        if not wtsapi32.WTSQuerySessionInformationW(
            None, _WTS_CURRENT_SESSION, what, ctypes.byref(held), ctypes.byref(length)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.wstring_at(held.value) if held.value else ""
        finally:
            wtsapi32.WTSFreeMemory(held)

    signed_in = f"{of_this_desktop(_WTS_DOMAIN_NAME)}\\{of_this_desktop(_WTS_USER_NAME)}"
    return name.value, signed_in


def _what_it_runs_with() -> tuple[bool, int]:
    """Windows' word of this process: whether it runs as an
    administrator, and the kind of what it runs with. OSError where
    Windows gave no answer."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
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
    token = wintypes.HANDLE()
    this = kernel32.GetCurrentProcess()
    if not advapi32.OpenProcessToken(this, _TOKEN_QUERY, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        said = []
        for what in (_TOKEN_ELEVATION, _TOKEN_ELEVATION_TYPE):
            answer, size = wintypes.DWORD(), wintypes.DWORD()
            if not advapi32.GetTokenInformation(
                token, what, ctypes.byref(answer), ctypes.sizeof(answer), ctypes.byref(size)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            said.append(int(answer.value))
    finally:
        kernel32.CloseHandle(token)
    return bool(said[0]), said[1]


def button_ids(asked: Asked) -> list[int]:
    """The number each of a question's buttons answers with."""
    return [FIRST_BUTTON_ID + place for place in range(len(asked.buttons))]


class _TaskDialogButton(ctypes.Structure):
    # TASKDIALOG_BUTTON (commctrl.h), which that header packs to one byte.
    _pack_ = 1
    _fields_ = [("nButtonID", ctypes.c_int), ("pszButtonText", wintypes.LPCWSTR)]


class _TaskDialogConfig(ctypes.Structure):
    # TASKDIALOGCONFIG (commctrl.h), whole and packed as there: 160 bytes.
    _pack_ = 1
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("hwndParent", wintypes.HWND),
        ("hInstance", wintypes.HANDLE),
        ("dwFlags", ctypes.c_int),
        ("dwCommonButtons", ctypes.c_int),
        ("pszWindowTitle", wintypes.LPCWSTR),
        ("pszMainIcon", ctypes.c_void_p),
        ("pszMainInstruction", wintypes.LPCWSTR),
        ("pszContent", wintypes.LPCWSTR),
        ("cButtons", wintypes.UINT),
        ("pButtons", ctypes.POINTER(_TaskDialogButton)),
        ("nDefaultButton", ctypes.c_int),
        ("cRadioButtons", wintypes.UINT),
        ("pRadioButtons", ctypes.c_void_p),
        ("nDefaultRadioButton", ctypes.c_int),
        ("pszVerificationText", wintypes.LPCWSTR),
        ("pszExpandedInformation", wintypes.LPCWSTR),
        ("pszExpandedControlText", wintypes.LPCWSTR),
        ("pszCollapsedControlText", wintypes.LPCWSTR),
        ("pszFooterIcon", ctypes.c_void_p),
        ("pszFooter", wintypes.LPCWSTR),
        ("pfCallback", ctypes.c_void_p),
        ("lpCallbackData", ctypes.c_ssize_t),
        ("cxWidth", wintypes.UINT),
    ]


class _NotifyIconData(ctypes.Structure):
    # NOTIFYICONDATAW (shellapi.h), whole: Windows goes by its size.
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HANDLE),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", ctypes.c_byte * 16),
        ("hBalloonIcon", wintypes.HANDLE),
    ]


class WindowsShell:
    """app.Shell for Windows. Everything but `quit`, the dialogs and the
    start-at-login setting runs on the thread that called `run`."""

    def __init__(self, arguments: Sequence[str] = ()) -> None:
        self._arguments = list(arguments)
        self._window: Any = None
        self._window_procedure: Any = None
        self._taskbar_created = 0
        self._added = False
        # The icon went with a taskbar that was replaced, and is to be put
        # back: tried each second until Windows takes it.
        self._putting_back = False
        self._icons: dict[Icon, Any] = {}
        self._view: View | None = None
        self._menu_open = False
        self._tick: Callable[[], None] = lambda: None
        self._chosen: Callable[[Action], None] = lambda _action: None

    # ── The icon and the menu ────────────────────────────────────────────

    def show(self, view: View) -> bool:
        self._view = view
        if self._window is None:
            return False
        _user32, shell32 = _libraries()
        data = self._icon_data(view)
        if self._added and shell32.Shell_NotifyIconW(_NIM_MODIFY, ctypes.byref(data)):
            return True
        # Not there yet, or gone with a taskbar that was replaced.
        self._added = bool(shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(data)))
        return self._added

    def _icon_data(self, view: View | None) -> _NotifyIconData:
        data = _NotifyIconData()
        data.cbSize = ctypes.sizeof(data)
        data.hWnd, data.uID = self._window, 1
        if view is not None:
            data.uFlags = _NIF_MESSAGE | _NIF_ICON | _NIF_TIP
            data.uCallbackMessage = _WM_ICON
            data.hIcon = self._icon(view.icon)
            data.szTip = tip(view)
        return data

    def _icon(self, icon: Icon) -> Any:
        """The icon's picture at the notification area's size, from the
        `.ico` that holds it at 16 to 48 pixels."""
        if icon not in self._icons:
            user32, _shell32 = _libraries()
            width, height = (user32.GetSystemMetrics(m) for m in (_SM_CXSMICON, _SM_CYSMICON))
            file = str(ICONS / f"{icon.value}.ico")
            self._icons[icon] = user32.LoadImageW(
                None, file, _IMAGE_ICON, width, height, _LR_LOADFROMFILE
            )
            if not self._icons[icon]:
                logger.warning("The icon %s could not be loaded", file)
        return self._icons[icon]

    def _open_menu(self) -> None:
        """Show the menu at the pointer and do what is chosen from it. The
        menu is the view's as it was when the menu opened, so an entry is
        what it said it was however the state moved meanwhile. One menu at
        a time: a click on the icon while one is open arrives in the middle
        of this, and opens no second one."""
        view = self._view
        if view is None or self._menu_open:
            return
        user32, shell32 = _libraries()
        self._menu_open = True
        try:
            menu = user32.CreatePopupMenu()
            for flags, chosen, label in menu_rows(view):
                user32.AppendMenuW(menu, flags, chosen, label)
            point = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(point))
            # Windows closes a menu when its window loses the foreground, so
            # the window has to have it first; the empty message afterwards
            # is what its documentation asks for, for the menu to close at a
            # click away.
            user32.SetForegroundWindow(self._window)
            how = _TPM_RIGHTBUTTON | _TPM_NONOTIFY | _TPM_RETURNCMD
            chosen = user32.TrackPopupMenu(menu, how, point.x, point.y, 0, self._window, None)
            user32.PostMessageW(self._window, _WM_NULL, 0, 0)
            user32.DestroyMenu(menu)
            if not chosen and user32.GetForegroundWindow() == self._window:
                # Closed with nothing picked, by Escape: the keyboard goes
                # back to the notification area, which Windows asks of an
                # icon whose menu is done with, so that the arrow keys go on
                # from the icon. Not once another window is in front: a
                # click there closed the menu, and that window has the
                # keyboard.
                shell32.Shell_NotifyIconW(_NIM_SETFOCUS, ctypes.byref(self._icon_data(None)))
        finally:
            self._menu_open = False
        action = view.menu[chosen - 1].action if chosen else None
        if action is not None:
            self._chosen(action)

    # ── The window and its loop ──────────────────────────────────────────

    def run(self, tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        if sys.platform != "win32":
            raise OSError("Windows only")
        user32, _shell32 = _libraries()
        self._tick, self._chosen = tick, chosen

        class WindowClass(ctypes.Structure):
            # WNDCLASSW (winuser.h).
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", ctypes.c_void_p),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HANDLE),
                ("hIcon", wintypes.HANDLE),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HANDLE),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        procedure = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, wintypes.HANDLE, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        )(self._on_message)
        # Kept: Windows calls it for as long as the window lives.
        self._window_procedure = procedure
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetModuleHandleW.restype = wintypes.HANDLE
        window_class = WindowClass()
        window_class.lpfnWndProc = ctypes.cast(procedure, ctypes.c_void_p)
        window_class.hInstance = kernel32.GetModuleHandleW(None)
        window_class.lpszClassName = "AutoGPTTray"
        user32.RegisterClassW(ctypes.byref(window_class))
        self._taskbar_created = user32.RegisterWindowMessageW("TaskbarCreated")
        self._window = user32.CreateWindowExW(
            0, "AutoGPTTray", NAME, 0, 0, 0, 0, 0, None, None, window_class.hInstance, None
        )
        if not self._window:
            raise ctypes.WinError(ctypes.get_last_error())
        user32.SetTimer(self._window, 1, _TICK_MILLISECONDS, None)
        self._safely(tick)
        message = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(message))
                user32.DispatchMessageW(ctypes.byref(message))
        finally:
            # The class names this object's procedure: it goes with it.
            self._window = None
            user32.UnregisterClassW("AutoGPTTray", window_class.hInstance)

    def _on_message(self, window: Any, message: int, wparam: int, lparam: int) -> int:
        user32, shell32 = _libraries()
        if message == _WM_TIMER:
            if self._putting_back and not self._added and self._view is not None:
                # The program shows the icon again only when what it says
                # has changed: nothing else would bring it back.
                self.show(self._view)
            self._putting_back = self._putting_back and not self._added
            self._safely(self._tick)
        elif message == _WM_ICON and lparam in (_WM_LBUTTONUP, _WM_RBUTTONUP):
            # Either button, and the keyboard's menu key, which arrives as
            # the right one.
            self._safely(self._open_menu)
        elif message == self._taskbar_created:
            self._added = False
            self._putting_back = True
            if self._view is not None:
                self.show(self._view)
        elif message == _WM_CLOSE:
            user32.DestroyWindow(window)
        elif message == _WM_DESTROY:
            shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(self._icon_data(None)))
            self._added = False
            user32.PostQuitMessage(0)
        else:
            return int(user32.DefWindowProcW(window, message, wparam, lparam))
        return 0

    @staticmethod
    def _safely(work: Callable[[], None]) -> None:
        """An error must not leave the window procedure: Windows would get
        no answer to its message."""
        try:
            work()
        except Exception:
            logger.exception("The tray could not do what a message asked")

    def quit(self) -> None:
        """From any thread: the window closes on its own thread's loop,
        which takes the icon away and ends `run`."""
        if self._window is not None:
            user32, _shell32 = _libraries()
            user32.PostMessageW(self._window, _WM_CLOSE, 0, 0)

    # ── Dialogs, folders, start at login ─────────────────────────────────

    def confirm(self, title: str, text: str) -> bool:
        user32, _shell32 = _libraries()
        # No is the button a stray Enter or Space presses: the question
        # comes to the front of whatever the person was typing in.
        how = _MB_YESNO | _MB_DEFBUTTON2 | _MB_QUESTION | _MB_SETFOREGROUND | _MB_TOPMOST
        return bool(user32.MessageBoxW(None, text, title, how) == _IDYES)

    def tell(self, title: str, text: str) -> None:
        user32, _shell32 = _libraries()
        # In front of other windows, as a question is. It has no owner and
        # comes from a thread that isn't the window's, so Windows may not
        # let it take the foreground: a sign-in that failed was then said
        # behind the browser it had opened.
        how = _MB_OK | _MB_INFORMATION | _MB_SETFOREGROUND | _MB_TOPMOST
        user32.MessageBoxW(None, text, title, how)

    def ask(self, asked: Asked) -> str | None:
        """Show `asked` and wait for its answer: the button chosen, or
        None for a dialog that was closed without one.

        A question that comes in parts (the first start's) is a window of
        the app's own. Where that can't be made, it is asked as any other
        is, in a dialog of Windows' own: said in the log, and never left
        unasked."""
        ids = button_ids(asked)
        if asked.window is not None:
            try:
                chosen = first_window.show(asked, ids, icon=APP_ICON)
            except Exception:
                logger.warning("Asked in a dialog of Windows' own", exc_info=True)
            else:
                return asked.buttons[ids.index(chosen)] if chosen in ids else None
        try:
            chosen = self._task_dialog(asked)
        except Exception as exc:
            # No task dialogs in this process: a program that wasn't built
            # to use Windows' newer controls, as a plain Python isn't.
            logger.warning("Asked in a plain dialog (%s)", exc)
            return self._plain_dialog(asked)
        return asked.buttons[ids.index(chosen)] if chosen in ids else None

    def _task_dialog(self, asked: Asked) -> int:
        if sys.platform != "win32":
            raise OSError("Windows only")
        comctl32 = ctypes.WinDLL("comctl32", use_last_error=True)
        show = comctl32.TaskDialogIndirect
        pointer, number = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
        show.argtypes, show.restype = [pointer, number, pointer, pointer], ctypes.c_long
        buttons = (_TaskDialogButton * len(asked.buttons))(
            *(
                _TaskDialogButton(number, text)
                for number, text in zip(button_ids(asked), asked.buttons)
            )
        )
        config = _TaskDialogConfig()
        config.cbSize = ctypes.sizeof(config)
        config.dwFlags = _TDF_ALLOW_DIALOG_CANCELLATION | _TDF_SIZE_TO_CONTENT
        config.pszWindowTitle = asked.title
        config.pszMainIcon = _TD_INFORMATION_ICON
        config.pszMainInstruction = asked.heading
        config.pszContent = asked.text
        config.cButtons = len(asked.buttons)
        config.pButtons = buttons
        config.nDefaultButton = FIRST_BUTTON_ID
        # In front of other windows, as what the program says and asks in a
        # plain dialog is (tell, confirm): this one has no owner either,
        # and the first start's, behind a browser's window, would offer
        # the sign-in to nobody. Kept in a name until the call is over:
        # Windows calls it while the dialog is up.
        callback = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
            ctypes.c_long,
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
            ctypes.c_ssize_t,
        )
        in_front = callback(_in_front)
        config.pfCallback = ctypes.cast(in_front, ctypes.c_void_p)
        chosen = ctypes.c_int()
        failed = show(ctypes.byref(config), ctypes.byref(chosen), None, None)
        if failed:
            raise OSError(f"TaskDialogIndirect: {failed & 0xFFFFFFFF:#010x}")
        return int(chosen.value)

    def _plain_dialog(self, asked: Asked) -> str | None:
        """The same in a message box, whose buttons are Windows' own: Yes
        for the first of two, and OK for an only one.

        OSError where Windows showed none (it answers 0): that is no
        button a person chose, and taken for the second one, a dialog
        that never opened passed for one that was read and closed."""
        user32, _shell32 = _libraries()
        text = f"{asked.heading}\n\n{asked.text}"
        in_front = _MB_INFORMATION | _MB_SETFOREGROUND | _MB_TOPMOST
        two = len(asked.buttons) >= 2
        if two:
            text = f"{text}\n\nYes: {asked.buttons[0]}. No: {asked.buttons[1]}."
        chosen = user32.MessageBoxW(
            None, text, asked.title, (_MB_YESNO if two else _MB_OK) | in_front
        )
        if not chosen:
            raise OSError("MessageBoxW showed no message box")
        if not two:
            return asked.buttons[0] if asked.buttons else None
        return asked.buttons[0 if chosen == _IDYES else 1]

    def open_folder(self, folder: Path) -> None:
        """Open `folder` in Explorer, by Windows' own copy of it and not
        whichever `explorer` a PATH names first."""
        explorer = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe")
        subprocess.Popen([explorer, str(folder)], stdin=subprocess.DEVNULL)

    def own(self, pid: int) -> None:
        windows_jobs.end_with_this_process(pid)

    def leave_running(self, pid: int) -> None:
        windows_jobs.let_what_is_left_run(pid)

    def start_at_login(self) -> bool | None:
        """Whether the account's sign-in starts this tray program, with
        these options: an entry for another copy of it, or another
        platform, is not this one's."""
        if sys.platform != "win32":
            return None
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                value, _kind = winreg.QueryValueEx(key, RUN_NAME)
        except OSError:
            return False
        return bool(value == login_command(self._arguments))

    def why_not_at_login(self) -> str | None:
        if len(login_command(self._arguments)) > RUN_CHARACTERS:
            return RUN_TOO_LONG
        return None

    def set_start_at_login(self, on: bool) -> None:
        if sys.platform != "win32":
            return
        import winreg

        command = login_command(self._arguments)
        if on and self.why_not_at_login() is not None:
            # Written all the same, the entry would read as on here and
            # start nothing at the next sign-in.
            raise CantStartAtLogin(RUN_TOO_LONG)
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            if on:
                winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, command)
                return
            try:
                winreg.DeleteValue(key, RUN_NAME)
            except FileNotFoundError:
                pass


_user32_lib: Any = None
_shell32_lib: Any = None


def _in_front(window: Any, message: int, _wparam: Any, _lparam: Any, _data: Any) -> int:
    """A task dialog's callback: once the dialog's window is made, it is
    put in front of the other windows and stays there. Always S_OK: the
    dialog goes on whatever this could do."""
    if message == _TDN_CREATED:
        try:
            user32, _shell32 = _libraries()
            user32.SetWindowPos(window, _HWND_TOPMOST, 0, 0, 0, 0, _SWP_NOMOVE | _SWP_NOSIZE)
            user32.SetForegroundWindow(window)
        except Exception:
            # Nothing raised may cross back into Windows.
            logger.warning("A dialog could not be put in front", exc_info=True)
    return 0


def _libraries() -> tuple[Any, Any]:
    """user32 and shell32, with the signatures of the calls used here: a
    handle or an LPARAM is wider than the int ctypes assumes."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    global _user32_lib, _shell32_lib
    if _user32_lib is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        handle, uint, integer, text = wintypes.HANDLE, wintypes.UINT, ctypes.c_int, wintypes.LPCWSTR
        wparam, lparam, result = wintypes.WPARAM, wintypes.LPARAM, ctypes.c_ssize_t
        signatures: dict[str, tuple[list[Any], Any]] = {
            "DefWindowProcW": ([handle, uint, wparam, lparam], result),
            "RegisterClassW": ([ctypes.c_void_p], wintypes.ATOM),
            "CreateWindowExW": (
                [wintypes.DWORD, text, text, wintypes.DWORD, *([integer] * 4), *([handle] * 4)],
                handle,
            ),
            "DestroyWindow": ([handle], wintypes.BOOL),
            "UnregisterClassW": ([text, handle], wintypes.BOOL),
            "RegisterWindowMessageW": ([text], uint),
            "SetTimer": ([handle, ctypes.c_size_t, uint, ctypes.c_void_p], ctypes.c_size_t),
            "GetMessageW": ([ctypes.c_void_p, handle, uint, uint], wintypes.BOOL),
            "TranslateMessage": ([ctypes.c_void_p], wintypes.BOOL),
            "DispatchMessageW": ([ctypes.c_void_p], result),
            "PostMessageW": ([handle, uint, wparam, lparam], wintypes.BOOL),
            "PostQuitMessage": ([integer], None),
            "LoadImageW": ([handle, text, uint, integer, integer, uint], handle),
            "GetSystemMetrics": ([integer], integer),
            "CreatePopupMenu": ([], handle),
            "AppendMenuW": ([handle, uint, ctypes.c_size_t, text], wintypes.BOOL),
            "DestroyMenu": ([handle], wintypes.BOOL),
            "GetCursorPos": ([ctypes.c_void_p], wintypes.BOOL),
            "SetForegroundWindow": ([handle], wintypes.BOOL),
            "SetWindowPos": (
                [handle, handle, integer, integer, integer, integer, uint],
                wintypes.BOOL,
            ),
            "GetForegroundWindow": ([], handle),
            "TrackPopupMenu": (
                [handle, uint, integer, integer, integer, handle, ctypes.c_void_p],
                wintypes.BOOL,
            ),
            "MessageBoxW": ([handle, text, text, uint], integer),
        }
        for name, (argtypes, restype) in signatures.items():
            function = getattr(user32, name)
            function.argtypes, function.restype = argtypes, restype
        shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.c_void_p]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL
        _user32_lib, _shell32_lib = user32, shell32
    return _user32_lib, _shell32_lib


__all__ = [
    "APP_ICON",
    "FIRST_BUTTON_ID",
    "ICONS",
    "RUN_CHARACTERS",
    "RUN_KEY",
    "RUN_NAME",
    "RUN_TOO_LONG",
    "WindowsShell",
    "administrator",
    "administrator_from",
    "button_ids",
    "forget_login_entry",
    "login_command",
    "menu_rows",
    "programs_running_from",
    "runs_from",
    "same_account",
    "starts",
    "tip",
]
