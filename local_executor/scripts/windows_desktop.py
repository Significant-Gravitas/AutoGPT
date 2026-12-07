"""A Windows desktop with nobody at it, looked at as a person and as a
screen reader find it. For scripts/check_windows_setup.py, which shows the
installed app's first window on a build machine.

- What a screen reader is told of a window (ScreenReader): through UI
  Automation, which is what Narrator reads. Windows' own client for it is
  a COM library with no command-line face, so the `comtypes` package calls
  it (the one package a check here needs: the workflow installs it, pinned
  by hash, and a check that can't have it says so and fails).
- Pictures of the screen (picture), as `.png` files made here.
- The display's size and its scaling (Display), and whether apps are light
  or dark (apps_dark), each set as Settings sets it and put back after.
- A key as a keyboard sends one (key).

Windows only, but for what makes a `.png` and what compares what was read
with what was asked, which tests/test_windows_setup.py holds on every OS.
"""

from __future__ import annotations

import contextlib
import ctypes
import struct
import sys
import time
import zlib
from collections.abc import Iterator
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The kinds of thing UI Automation has, by its numbers for them, and the
# name the check has for each it meets in the app's window.
KINDS = {50000: "button", 50020: "text", 50006: "image", 50033: "pane", 50032: "window"}
_TITLE_BAR = 50037
# Its numbers for an element's name, for whether a window is a dialog
# (which is what has Narrator read the window's text when it opens), and
# for the way a button is pressed.
_NAME, _IS_DIALOG, _INVOKE = 30005, 30174, 10000
_CHILDREN, _DESCENDANTS = 2, 4
# The scalings Settings offers, in its order: a display's is set as so
# many steps from the one Windows recommends for it.
SCALINGS = (100, 125, 150, 175, 200, 225, 250, 300, 350)
_SPI_GET_SCALING, _SPI_SET_SCALING = 0x009E, 0x009F
PERSONALIZE_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
LIGHT_NAMES = ("AppsUseLightTheme", "SystemUsesLightTheme")
TAB, ENTER, ESCAPE, SPACE, SHIFT = 0x09, 0x0D, 0x1B, 0x20, 0x10


def png(width: int, height: int, bgra: bytes) -> bytes:
    """A `.png` file of a picture `width` by `height`, from its pixels as
    Windows hands them over: four bytes each, blue first, from the top."""
    rgb = bytearray(width * height * 3)
    rgb[0::3], rgb[1::3], rgb[2::3] = bgra[2::4], bgra[1::4], bgra[0::4]
    rows = bytearray()
    for row in range(height):
        rows += b"\0" + rgb[row * width * 3 : (row + 1) * width * 3]

    def chunk(kind: bytes, data: bytes) -> bytes:
        checked = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + checked

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 6))
        + chunk(b"IEND", b"")
    )


@dataclass(frozen=True)
class Read:
    """What a screen reader is told of a window: its name, what kind of
    thing it is called, whether it is a dialog, what it holds in the order
    it is read (each thing's kind and name), and the name of what the
    keyboard is on."""

    name: str
    called: str
    dialog: bool
    holds: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    focus: str = ""


def asked_in_order(dialog: dict[str, Any]) -> list[tuple[str, str]]:
    """What a screen reader should find in the window of a question, from
    the app's own account of what it asks (the `dialog` it writes down):
    the heading, each paragraph of the text and each line of a list in it,
    as text, and then each button."""
    lines = [str(dialog.get("heading") or "")]
    for paragraph in str(dialog.get("text") or "").split("\n\n"):
        lines += paragraph.split("\n")
    said = [("text", line) for line in lines if line]
    return said + [("button", str(button)) for button in dialog.get("buttons") or []]


def _user32() -> Any:
    if sys.platform != "win32":
        raise OSError("Windows only")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    handle = ctypes.c_void_p
    user32.GetDC.restype = handle
    user32.GetDC.argtypes = [handle]
    user32.ReleaseDC.argtypes = [handle, handle]
    user32.GetWindowRect.argtypes = [handle, handle]
    user32.SystemParametersInfoW.argtypes = [ctypes.c_uint, ctypes.c_uint, handle, ctypes.c_uint]
    user32.SendMessageTimeoutW.argtypes = [
        handle,
        ctypes.c_uint,
        ctypes.c_size_t,
        ctypes.c_wchar_p,
        ctypes.c_uint,
        ctypes.c_uint,
        handle,
    ]
    return user32


def see_real_pixels() -> None:
    """Have this process see the screen's own pixels at any scaling: a
    program that doesn't ask is shown a screen of the size it would have
    at 100%, and its pictures would be of that."""
    if sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    with contextlib.suppress(AttributeError, OSError):
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def screen_size() -> tuple[int, int]:
    user32 = _user32()
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def frame_of(window: int) -> tuple[int, int, int, int]:
    """Where a window is drawn on the screen: left, top, width, height.
    As it is seen, without the edge Windows keeps around it for resizing."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    user32 = _user32()
    box = wintypes.RECT()
    with contextlib.suppress(OSError, AttributeError):
        dwmapi = ctypes.WinDLL("dwmapi")
        dwmapi.DwmGetWindowAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        if dwmapi.DwmGetWindowAttribute(window, 9, ctypes.byref(box), ctypes.sizeof(box)) == 0:
            return box.left, box.top, box.right - box.left, box.bottom - box.top
    user32.GetWindowRect(window, ctypes.byref(box))
    return box.left, box.top, box.right - box.left, box.bottom - box.top


def picture(file: Path, window: int | None = None, margin: int = 24) -> bool:
    """Take a picture of the screen, or of `window` with a little of what
    is around it, into `file`. Whether it was taken."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    user32 = _user32()
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    handle = ctypes.c_void_p
    gdi32.CreateCompatibleDC.restype = handle
    gdi32.CreateCompatibleDC.argtypes = [handle]
    gdi32.CreateCompatibleBitmap.restype = handle
    gdi32.CreateCompatibleBitmap.argtypes = [handle, ctypes.c_int, ctypes.c_int]
    gdi32.SelectObject.restype = handle
    gdi32.SelectObject.argtypes = [handle, handle]
    gdi32.BitBlt.argtypes = [
        handle,
        *([ctypes.c_int] * 4),
        handle,
        *([ctypes.c_int] * 2),
        ctypes.c_uint,
    ]
    gdi32.GetDIBits.argtypes = [
        handle,
        handle,
        *([ctypes.c_uint] * 2),
        handle,
        handle,
        ctypes.c_uint,
    ]
    gdi32.DeleteObject.argtypes = [handle]
    gdi32.DeleteDC.argtypes = [handle]
    across, down = screen_size()
    left, top, width, height = 0, 0, across, down
    if window is not None:
        left, top, width, height = frame_of(window)
        left, top = max(0, left - margin), max(0, top - margin)
        width, height = width + 2 * margin, height + 2 * margin
    width, height = min(width, across - left), min(height, down - top)
    if width <= 0 or height <= 0:
        return False
    screen = user32.GetDC(None)
    memory = gdi32.CreateCompatibleDC(screen)
    bitmap = gdi32.CreateCompatibleBitmap(screen, width, height)
    before = gdi32.SelectObject(memory, bitmap)
    # As the screen shows it, with windows that are drawn over others.
    copied = gdi32.BitBlt(memory, 0, 0, width, height, screen, left, top, 0x00CC0020 | 0x40000000)
    gdi32.SelectObject(memory, before)
    described = struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
    pixels = ctypes.create_string_buffer(width * height * 4)
    rows = gdi32.GetDIBits(
        memory, bitmap, 0, height, pixels, ctypes.create_string_buffer(described, 40), 0
    )
    gdi32.DeleteObject(bitmap)
    gdi32.DeleteDC(memory)
    user32.ReleaseDC(None, screen)
    if not copied or rows != height:
        return False
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(png(width, height, pixels.raw))
    return True


def key(code: int, *, shift: bool = False) -> None:
    """Press a key, as a keyboard does: it goes to whatever has the
    keyboard on this desktop."""
    user32 = _user32()
    if shift:
        user32.keybd_event(SHIFT, 0, 0, 0)
    user32.keybd_event(code, 0, 0, 0)
    user32.keybd_event(code, 0, 2, 0)
    if shift:
        user32.keybd_event(SHIFT, 0, 2, 0)
    time.sleep(0.4)


class ScreenReader:
    """UI Automation, as a screen reader has it. OSError where the package
    that calls it is not there, or Windows gave no answer."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("Windows only")
        try:
            import comtypes.client

            comtypes.client.GetModule("UIAutomationCore.dll")
            from comtypes.gen import UIAutomationClient as described
        except Exception as exc:
            raise OSError(
                f"UI Automation could not be reached ({exc!r}). It is called through the "
                "comtypes package: python -m pip install comtypes"
            ) from exc
        self._described = described
        self._automation = comtypes.client.CreateObject(
            described.CUIAutomation, interface=described.IUIAutomation
        )

    def read(self, window: int) -> Read:
        """What a screen reader is told of `window`, and of what it holds
        in the order it is read. Not of its title bar, which is Windows'."""
        automation = self._automation
        element = automation.ElementFromHandle(window)
        children = element.FindAll(_CHILDREN, automation.CreateTrueCondition())
        holds = []
        for place in range(children.Length):
            child = children.GetElement(place)
            if child.CurrentControlType == _TITLE_BAR:
                continue
            kind = KINDS.get(child.CurrentControlType, str(child.CurrentControlType))
            holds.append((kind, str(child.CurrentName or "")))
        focus = ""
        with contextlib.suppress(Exception):
            focus = str(automation.GetFocusedElement().CurrentName or "")
        return Read(
            name=str(element.CurrentName or ""),
            called=str(element.CurrentLocalizedControlType or ""),
            dialog=bool(element.GetCurrentPropertyValue(_IS_DIALOG)),
            holds=tuple(holds),
            focus=focus,
        )

    def press(self, window: int, name: str) -> bool:
        """Press the button called `name` in `window`, as a screen reader
        does for a person. Whether there was one to press."""
        automation, described = self._automation, self._described
        element = automation.ElementFromHandle(window)
        found = element.FindFirst(_DESCENDANTS, automation.CreatePropertyCondition(_NAME, name))
        if not found:
            return False
        pattern = found.GetCurrentPattern(_INVOKE)
        if not pattern:
            return False
        pattern.QueryInterface(described.IUIAutomationInvokePattern).Invoke()
        return True


class _DisplayMode(ctypes.Structure):
    # DEVMODEW (wingdi.h), as it is for a display: 220 bytes.
    _fields_ = [
        ("dmDeviceName", ctypes.c_wchar * 32),
        ("dmSpecVersion", ctypes.c_ushort),
        ("dmDriverVersion", ctypes.c_ushort),
        ("dmSize", ctypes.c_ushort),
        ("dmDriverExtra", ctypes.c_ushort),
        ("dmFields", ctypes.c_ulong),
        ("dmPositionX", ctypes.c_long),
        ("dmPositionY", ctypes.c_long),
        ("dmDisplayOrientation", ctypes.c_ulong),
        ("dmDisplayFixedOutput", ctypes.c_ulong),
        ("dmColor", ctypes.c_short),
        ("dmDuplex", ctypes.c_short),
        ("dmYResolution", ctypes.c_short),
        ("dmTTOption", ctypes.c_short),
        ("dmCollate", ctypes.c_short),
        ("dmFormName", ctypes.c_wchar * 32),
        ("dmLogPixels", ctypes.c_ushort),
        ("dmBitsPerPel", ctypes.c_ulong),
        ("dmPelsWidth", ctypes.c_ulong),
        ("dmPelsHeight", ctypes.c_ulong),
        ("dmDisplayFlags", ctypes.c_ulong),
        ("dmDisplayFrequency", ctypes.c_ulong),
        *[(f"dmUnused{place}", ctypes.c_ulong) for place in range(8)],
    ]


class Display:
    """This desktop's display: its size and its scaling, each changed as
    Settings changes it, for every program at once. `restore` puts both
    back as they were found."""

    def __init__(self) -> None:
        self._user32 = _user32()
        self._size = screen_size()
        self._changed_scaling = False

    def sizes(self) -> dict[tuple[int, int], Any]:
        """The sizes the display can be set to."""
        found: dict[tuple[int, int], Any] = {}
        place = 0
        while True:
            mode = _DisplayMode()
            mode.dmSize = ctypes.sizeof(_DisplayMode)
            if not self._user32.EnumDisplaySettingsW(None, place, ctypes.byref(mode)):
                return found
            if mode.dmBitsPerPel == 32:
                found[(int(mode.dmPelsWidth), int(mode.dmPelsHeight))] = mode
            place += 1

    def resize(self, width: int, height: int) -> bool:
        """Set the display to `width` by `height`. Whether it is now."""
        if screen_size() == (width, height):
            return True
        mode = self.sizes().get((width, height))
        if mode is None:
            return False
        self._user32.ChangeDisplaySettingsExW(None, ctypes.byref(mode), None, 0, None)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and screen_size() != (width, height):
            time.sleep(0.2)
        time.sleep(2)
        return screen_size() == (width, height)

    def scale(self, percent: int) -> bool:
        """Set the display's scaling, as the list in Settings does.
        Whether Windows took the call: what a window then goes by is the
        window's own to say (Windows allows a display no larger scaling
        than it has room for)."""
        recommended = ctypes.c_int(0)
        self._user32.SystemParametersInfoW(_SPI_GET_SCALING, 0, ctypes.byref(recommended), 0)
        # Its answer is where the recommended scaling stands in the list,
        # counted back from the first.
        base = -recommended.value if 0 <= -recommended.value < len(SCALINGS) else 0
        steps = SCALINGS.index(percent) - base
        self._changed_scaling = True
        took = self._user32.SystemParametersInfoW(_SPI_SET_SCALING, steps & 0xFFFFFFFF, None, 1)
        time.sleep(5)
        return bool(took)

    def restore(self) -> None:
        if self._changed_scaling:
            self._user32.SystemParametersInfoW(_SPI_SET_SCALING, 0, None, 1)
            time.sleep(3)
        self.resize(*self._size)


@contextlib.contextmanager
def apps_dark(dark: bool) -> Iterator[None]:
    """For as long as this lasts, the account's apps and its taskbar are
    set to dark, or to light: as Settings sets them, and said to every
    window. Put back afterwards as they were found."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import winreg

    def tell_everyone() -> None:
        # What Settings sends when the choice changes.
        _user32().SendMessageTimeoutW(0xFFFF, 0x001A, 0, "ImmersiveColorSet", 0x2, 3000, None)
        time.sleep(2)

    before: dict[str, int | None] = {}
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, PERSONALIZE_KEY) as key:
        for name in LIGHT_NAMES:
            try:
                before[name] = int(winreg.QueryValueEx(key, name)[0])
            except OSError:
                before[name] = None
            winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, 0 if dark else 1)
    tell_everyone()
    try:
        yield
    finally:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, PERSONALIZE_KEY) as key:
            for name, value in before.items():
                if value is None:
                    with contextlib.suppress(OSError):
                        winreg.DeleteValue(key, name)
                else:
                    winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, value)
        tell_everyone()
