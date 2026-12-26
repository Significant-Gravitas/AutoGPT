"""The first start's window on Windows: a window of the app's own, with
AutoGPT's logo, a heading, what a connected computer lets AutoGPT do as a
list, and its buttons (model.Window).

It is a dialog of Windows' own kind, made here from a template that holds
nothing, and everything a person reads in it is one of Windows' own
controls: each line a `STATIC`, each button a `BUTTON`. That is what a
screen reader goes by. Windows tells it (through UI Automation) the
window's name, each line's text and each button's name, in the order they
are made here, which is the order they are read in; and Windows' own
dialog keys work: Tab and Shift+Tab move between the buttons, Space and
Enter press the one the keyboard is on, and Escape closes the window with
no button chosen, as the cross in its corner does. A window that draws its
own letters (Tk's, which the build also carries) shows a screen reader an
empty pane.

The pictures say nothing the text doesn't, so they are drawn on the
window's own background, where a screen reader finds nothing: the logo,
whose name the window's own name and its heading already say, and the
marks before the list's lines. (As a control of Windows' own, a picture is
read out as "image" with no name.) A warning is text like the rest, in a
box that is drawn behind it: the box says nothing, and its first word says
what it is.

How it looks is decided here and drawn with GDI and GDI+: the product's
colours on a light desktop and their counterparts on a dark one, Windows'
own colours where a person has turned high contrast on, the title bar dark
with the rest, and the app's icon in the title bar and on the taskbar. The
window goes by the scaling of the display it is on (its thread is told to,
whatever the program is), and by a new one when it is moved or the scaling
changes. It is made whole before it is shown, comes up in front of the
other windows, and stays in front only until another window is chosen.

It is never shown with a button under the taskbar. On a screen with less
room than it takes, the room between its parts closes up, then its two
buttons stand side by side, and where that is not enough either there is
no window (`NoRoom`): the question is asked in a dialog of Windows' own,
which sizes itself. The letters are never made smaller.

What decides anything is outside the calls and tested on every OS:
`parts` (what the window holds, in order), `lay_out`, `fitted` and
`has_room` (where each part goes, and whether the screen has room), and
the palettes.
"""

from __future__ import annotations

import ctypes
import logging
import struct
import sys
from collections.abc import Callable, Sequence
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from .. import what_is_on
from .model import Asked

logger = logging.getLogger(__name__)

PICTURES = Path(__file__).parent / "pictures"
# AutoGPT's logo, as the platform's own pages have it: one for a light
# background and one for a dark one (the frontend's
# public/autogpt-logo-light-bg.png and -dark-bg.png, which a test holds
# these to).
LOGO_ON_LIGHT, LOGO_ON_DARK = "logo-on-light.png", "logo-on-dark.png"

# The kinds of thing the window holds: each is drawn in its own way.
PartKind = Literal["logo", "heading", "lead", "warning", "intro", "does", "note", "button"]


@dataclass(frozen=True)
class Part:
    """One thing in the window. A button's `number` is what the window
    answers with when it is pressed."""

    kind: PartKind
    text: str
    number: int = 0


def parts(asked: Asked, numbers: Sequence[int]) -> list[Part]:
    """What the window holds, from the top, each with its kind: how it is
    drawn, and so what the window says in which order. `numbers` is each
    button's own (windows.button_ids)."""
    window = asked.window
    if window is None:
        raise ValueError("a question that is not in parts has no window of its own")
    held = [Part("logo", asked.title), Part("heading", asked.heading), Part("lead", window.lead)]
    if window.warning:
        held.append(Part("warning", window.warning))
    if window.does:
        held.append(Part("intro", window.intro))
        held += [Part("does", line) for line in window.does]
    held += [Part("note", note) for note in window.notes]
    held += [Part("button", text, number) for text, number in zip(asked.buttons, numbers)]
    return held


# ── Where each part goes ─────────────────────────────────────────────────────

# All in the pixels of a display at 100%: the window's inside, the room
# around what it holds, the logo, a button, and the mark before a line of
# the list with the room after it.
WIDTH = 440
MARGIN = 32
TOP, BOTTOM = 28, 26
LOGO = (107, 48)
BUTTON_HEIGHT = 46
MARK, MARK_ROOM = 20, 12
# The letters of each kind: how tall, and how heavy.
LETTERS: dict[PartKind, tuple[int, int]] = {
    "heading": (22, 600),
    "lead": (14, 400),
    "warning": (13, 400),
    "intro": (14, 600),
    "does": (14, 400),
    "note": (12, 400),
    "button": (14, 600),
}
# The room between one part and the next, by their kinds; ROOM where a pair
# is not named.
ROOM = 22
ROOMS: dict[tuple[PartKind, PartKind], int] = {
    ("logo", "heading"): 12,
    ("heading", "lead"): 8,
    ("intro", "does"): 12,
    ("does", "does"): 10,
    ("does", "note"): 14,
    ("note", "note"): 8,
    ("button", "button"): 10,
}
# A warning stands in a box of its own, with this much room between the
# box's edge and its letters, across and down, and corners this round.
WARNING_ROOM, WARNING_CORNER = (14, 11), 8
# How much of that room is kept where the window would be taller than the
# screen has room for: tried in turn (fitted).
TIGHTER = (1.0, 0.8, 0.6, 0.45, 0.3)
# The room between two buttons that stand side by side, which they do
# where the window is too tall for its screen with the least room (fitted).
BESIDE_ROOM = 10


@dataclass(frozen=True)
class Placed:
    """A part and where it is in the window, in the display's pixels."""

    part: Part
    left: int
    top: int
    width: int
    height: int


def lay_out(
    held: Sequence[Part],
    scale: float,
    measure: Callable[[Part, int], int],
    tight: float = 1.0,
    beside: bool = False,
) -> tuple[list[Placed], int]:
    """Where each part goes, one under the other, and how tall the
    window's inside is with them. `scale` is the display's (1.5 at 150%),
    `measure` how tall a part's text is at a width, and `tight` how much
    of the room between the parts is kept. With `beside`, two buttons
    stand side by side, the first on the left, each half as wide: a
    window with one button, or with three, is as it is without."""

    def sized(pixels: float) -> int:
        return round(pixels * scale)

    def room(pixels: float) -> int:
        return round(pixels * scale * tight)

    margin = sized(MARGIN)
    inner = sized(WIDTH) - 2 * margin
    placed: list[Placed] = []
    top = room(TOP)
    before: PartKind | None = None
    beside = beside and [part.kind for part in held].count("button") == 2
    for part in held:
        if beside and part.kind == "button" and before == "button":
            # The second of the two, on the first one's line, to its right.
            first = placed[-1]
            left = margin + inner - first.width
            placed.append(Placed(part, left, first.top, first.width, first.height))
            continue
        if before is not None:
            top += room(ROOMS.get((before, part.kind), ROOM))
        left, width = margin, inner
        if part.kind == "logo":
            width, height = sized(LOGO[0]), sized(LOGO[1])
            left = margin + (inner - width) // 2
        elif part.kind == "button":
            height = sized(BUTTON_HEIGHT)
            if beside:
                width = (inner - sized(BESIDE_ROOM)) // 2
        else:
            if part.kind == "does":
                left += sized(MARK + MARK_ROOM)
                width -= sized(MARK + MARK_ROOM)
            elif part.kind == "warning":
                # Inside its box, which is as wide as the rest.
                left += sized(WARNING_ROOM[0])
                width -= 2 * sized(WARNING_ROOM[0])
                top += sized(WARNING_ROOM[1])
            height = measure(part, width)
        placed.append(Placed(part, left, top, width, height))
        top += height + (sized(WARNING_ROOM[1]) if part.kind == "warning" else 0)
        before = part.kind
    return placed, top + room(BOTTOM)


def fitted(
    held: Sequence[Part],
    scale: float,
    measure: Callable[[Part, int], int],
    room_for: int | None,
) -> tuple[list[Placed], int]:
    """`lay_out`, with as much room between the parts as `room_for`
    pixels of height allow: all of it, or less where the window would not
    fit on the screen (a small display at a large scaling). Where it is
    still too tall with the least room, its two buttons stand side by
    side: one hidden under the taskbar is worse. The letters are never
    made smaller."""
    placed, height = lay_out(held, scale, measure)
    for tight in TIGHTER[1:]:
        if room_for is None or height <= room_for:
            break
        placed, height = lay_out(held, scale, measure, tight)
    if room_for is not None and height > room_for:
        placed, height = lay_out(held, scale, measure, TIGHTER[-1], beside=True)
    return placed, height


def has_room(height: int, room_for: int | None) -> bool:
    """Whether a window that tall inside has room on its screen. Where the
    screen's room is not known, it is taken to have."""
    return room_for is None or height <= room_for


class NoRoom(OSError):
    """The screen has no room for the window, even with the least room
    between its parts and its buttons side by side. It is not shown with
    a button under the taskbar: the one who asked asks in a dialog of
    Windows' own, which sizes itself (windows.WindowsShell.ask)."""


# ── Its colours ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Palette:
    """The window's colours, each as 0xRRGGBB: its background, its text,
    the quieter text of the lead and the notes, the marks before the
    list's lines, the first button and the letters on it, the other
    buttons with their letters and their edge, a warning's box with its
    letters and its edge, and whether the background is a dark one (which
    logo, and whether the title bar is dark)."""

    background: int
    text: int
    quiet: int
    mark: int
    first: int
    on_first: int
    other: int
    on_other: int
    edge: int
    warning: int
    on_warning: int
    warning_edge: int
    dark: bool


# The product's own, from the page that approves the sign-in, and their
# counterparts for a desktop set to dark.
LIGHT = Palette(
    background=0xFCFCFC,
    text=0x141414,
    quiet=0x68686F,
    mark=0x9A9AA1,
    first=0x3E3E43,
    on_first=0xFEFEFE,
    other=0xFEFEFE,
    on_other=0x3E3E43,
    edge=0xDADADC,
    warning=0xFFF4D6,
    on_warning=0x4A3200,
    warning_edge=0xB07A00,
    dark=False,
)
DARK = Palette(
    background=0x1C1C1F,
    text=0xF4F4F5,
    quiet=0xA7A7B0,
    mark=0x8A8A93,
    first=0xF4F4F5,
    on_first=0x1C1C1F,
    other=0x2A2A2E,
    on_other=0xF4F4F5,
    edge=0x4A4A52,
    warning=0x3A2E10,
    on_warning=0xFFE9B8,
    warning_edge=0xA8832A,
    dark=True,
)
# Windows' own colours, by the numbers GetSysColor takes.
_COLOR_WINDOW, _COLOR_WINDOWTEXT, _COLOR_HIGHLIGHT, _COLOR_HIGHLIGHTTEXT = 5, 8, 13, 14
_COLOR_BTNFACE, _COLOR_BTNTEXT = 15, 18


def contrast_palette(colour: Callable[[int], int]) -> Palette:
    """The colours a person chose with Windows' high contrast: every
    letter in the colour Windows has for text on its background, and no
    quieter one. `colour` is a system colour by its number, as
    0xRRGGBB."""
    background, text = colour(_COLOR_WINDOW), colour(_COLOR_WINDOWTEXT)
    return Palette(
        background=background,
        text=text,
        quiet=text,
        mark=text,
        first=colour(_COLOR_HIGHLIGHT),
        on_first=colour(_COLOR_HIGHLIGHTTEXT),
        other=colour(_COLOR_BTNFACE),
        on_other=colour(_COLOR_BTNTEXT),
        edge=colour(_COLOR_BTNTEXT),
        warning=background,
        on_warning=text,
        warning_edge=text,
        dark=luminance(background) < 0.5,
    )


def luminance(colour: int) -> float:
    """How light a colour is, from 0 to 1 (WCAG's relative luminance)."""

    def linear(part: int) -> float:
        share = part / 255
        return share / 12.92 if share <= 0.03928 else ((share + 0.055) / 1.055) ** 2.4

    red, green, blue = (colour >> 16) & 0xFF, (colour >> 8) & 0xFF, colour & 0xFF
    return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)


def contrast(one: int, other: int) -> float:
    """How far apart two colours are for reading one on the other, from 1
    to 21 (WCAG's contrast ratio)."""
    lighter, darker = sorted((luminance(one), luminance(other)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def mixed(colour: int, towards: int, share: float) -> int:
    """`colour`, moved `share` of the way to `towards`."""
    return sum(
        round(((colour >> shift) & 0xFF) * (1 - share) + ((towards >> shift) & 0xFF) * share)
        << shift
        for shift in (16, 8, 0)
    )


# The mark before each line of the list, as a letter of the font of
# pictures Windows comes with (a screen, a folder, a command prompt): the
# ones the page that approves the sign-in has beside the same lines. A line
# with none, or a Windows without the font, gets a plain mark.
MARKS = {
    what_is_on.SEES_AND_CONTROLS_LINE: "",
    what_is_on.WORKS_WITH_FILES_LINE: "",
    what_is_on.RUNS_COMMANDS_LINE: "",
}
MARK_FONTS = ("Segoe Fluent Icons", "Segoe MDL2 Assets")
PLAIN_MARK = "•"
# The letters: Windows 11's own where it is there, and the one every
# Windows since Vista has otherwise. Windows knows a heavier cut of each by
# a name of its own, which it keeps to 31 letters.
TEXT_FONTS = ("Segoe UI Variable Text", "Segoe UI")
HEAVIER_FONTS = ("Segoe UI Variable Text Semibold", "Segoe UI Semibold", "Segoe UI")
HEADING_FONTS = ("Segoe UI Variable Display Semib", "Segoe UI Semibold", "Segoe UI")


# ── The window itself ────────────────────────────────────────────────────────

_WM_DESTROY, _WM_CLOSE, _WM_ERASEBKGND, _WM_SETFONT = 0x0002, 0x0010, 0x0014, 0x0030
_WM_ACTIVATE, _WM_DRAWITEM, _WM_SETICON = 0x0006, 0x002B, 0x0080
_WM_KEYDOWN, _WM_INITDIALOG, _WM_COMMAND = 0x0100, 0x0110, 0x0111
_WM_CTLCOLORBTN, _WM_CTLCOLORDLG, _WM_CTLCOLORSTATIC = 0x0135, 0x0136, 0x0138
_WM_MOUSEMOVE, _WM_MOUSELEAVE, _WM_DPICHANGED = 0x0200, 0x02A3, 0x02E0
_WM_SETTINGCHANGE, _WM_SYSCOLORCHANGE = 0x001A, 0x0015
# The window's own: asked of it once it is on the screen, to come to the
# front and to put the keyboard on its first button.
_WM_COME_FORWARD = 0x8000 + 1
_DM_SETDEFID = 0x0401
_WS_CHILD, _WS_VISIBLE, _WS_TABSTOP, _WS_GROUP = 0x40000000, 0x10000000, 0x00010000, 0x00020000
_WS_CAPTION, _WS_SYSMENU, _WS_MINIMIZEBOX, _WS_CLIPCHILDREN = (
    0x00C00000,
    0x00080000,
    0x00020000,
    0x02000000,
)
# The window's own: a title bar, the cross and the button that sets it
# aside. The one value for what the window is made with and for what its
# frame is measured by, which must be the same.
_STYLE = _WS_CAPTION | _WS_SYSMENU | _WS_MINIMIZEBOX | _WS_CLIPCHILDREN
# A window the taskbar shows, though no other window owns it.
_WS_EX_APPWINDOW = 0x00040000
_SS_CENTER, _SS_NOPREFIX = 0x1, 0x80
_BS_OWNERDRAW = 0xB
_IDCANCEL = 2
_VK_RETURN = 0x0D
_ODS_SELECTED, _ODS_FOCUS, _ODS_NOFOCUSRECT = 0x0001, 0x0010, 0x0200
_DT_CENTER, _DT_VCENTER, _DT_WORDBREAK, _DT_SINGLELINE = 0x1, 0x4, 0x10, 0x20
_DT_CALCRECT, _DT_NOPREFIX = 0x400, 0x800
_SW_SHOWNORMAL = 1
_SWP_NOSIZE, _SWP_NOMOVE, _SWP_NOZORDER, _SWP_NOACTIVATE = 0x1, 0x2, 0x4, 0x10
_HWND_TOPMOST, _HWND_NOTOPMOST = -1, -2
_IMAGE_ICON, _LR_LOADFROMFILE = 1, 0x10
_ICON_SMALL, _ICON_BIG = 0, 1
_SM_CXICON, _SM_CXSMICON = 11, 49
_TME_LEAVE = 0x2
_SRCCOPY = 0x00CC0020
_RDW_INVALIDATE, _RDW_ERASE, _RDW_ALLCHILDREN = 0x1, 0x4, 0x80
_TRANSPARENT = 1
_CLEARTYPE_QUALITY, _DEFAULT_CHARSET = 5, 1
_SPI_GETHIGHCONTRAST, _HCF_HIGHCONTRASTON = 0x0042, 0x1
# The thread's windows go by the scaling of the display each is on.
_PER_MONITOR_AWARE_V2, _PER_MONITOR_AWARE = -4, -3
# What Windows would resize of a dialog by itself when the scaling
# changes: nothing, since the window lays itself out again.
_DDC_DISABLE_ALL = 0x7
_DWMWA_DARK_TITLE_BAR, _DWMWA_DARK_TITLE_BAR_BEFORE_20H1 = 20, 19
_GDIP_ANTIALIAS, _GDIP_BICUBIC, _GDIP_HALF_PIXEL, _GDIP_PIXELS = 4, 7, 4, 2
_GDIP_32BPP_PARGB = 0x000E200B
# Where Windows keeps whether apps are to be light or dark.
PERSONALIZE_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
APPS_LIGHT = "AppsUseLightTheme"


class _DrawItem(ctypes.Structure):
    # DRAWITEMSTRUCT (winuser.h).
    _fields_ = [
        ("CtlType", wintypes.UINT),
        ("CtlID", wintypes.UINT),
        ("itemID", wintypes.UINT),
        ("itemAction", wintypes.UINT),
        ("itemState", wintypes.UINT),
        ("hwndItem", wintypes.HWND),
        ("hDC", wintypes.HDC),
        ("rcItem", wintypes.RECT),
        ("itemData", ctypes.c_size_t),
    ]


class _MonitorInfo(ctypes.Structure):
    # MONITORINFO (winuser.h).
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


class _TrackMouseEvent(ctypes.Structure):
    # TRACKMOUSEEVENT (winuser.h).
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("hwndTrack", wintypes.HWND),
        ("dwHoverTime", wintypes.DWORD),
    ]


class _HighContrast(ctypes.Structure):
    # HIGHCONTRASTW (winuser.h).
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwFlags", wintypes.DWORD),
        ("lpszDefaultScheme", wintypes.LPWSTR),
    ]


class _GdiplusStartupInput(ctypes.Structure):
    _fields_ = [
        ("GdiplusVersion", ctypes.c_uint32),
        ("DebugEventCallback", ctypes.c_void_p),
        ("SuppressBackgroundThread", wintypes.BOOL),
        ("SuppressExternalCodecs", wintypes.BOOL),
    ]


def template(title: str) -> Any:
    """A dialog's description as Windows reads one (DLGTEMPLATE): a window
    with a title bar, the cross and the button that sets it aside, no
    controls, and no size yet. Not shown until it has been filled."""
    # No controls, at 0, 0 and of no size; then no menu, the dialogs' own
    # class, and the title.
    described = struct.pack("<IIHhhhh", _STYLE, _WS_EX_APPWINDOW, 0, 0, 0, 0, 0)
    described += b"\0\0" + b"\0\0" + title.encode("utf-16-le") + b"\0\0"
    return ctypes.create_string_buffer(described, len(described))


def apps_are_dark() -> bool:
    """Whether this account has its apps set to dark. Light where that
    can't be read: it is what Windows starts with."""
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, PERSONALIZE_KEY) as key:
            value, _kind = winreg.QueryValueEx(key, APPS_LIGHT)
    except OSError:
        return False
    return value == 0


def show(
    asked: Asked,
    numbers: Sequence[int],
    *,
    icon: Path,
    dpi: int | None = None,
) -> int | None:
    """Show the first start's window and wait for its answer, on the
    thread that asks: the number of the button that was chosen, or None
    for a window closed without one. `icon` is the app's, for the title
    bar and the taskbar.

    `dpi` is for a picture of the window as a display of another scaling
    shows it (144 for 150%), on a display that can't be set to it: left
    out, the window goes by the display it is on."""
    api = _api()
    # This thread's windows, from here on, are drawn for the display each
    # is on: the program itself was not built to say so, and Windows would
    # stretch a picture of the window at any scaling but 100%.
    aware = None
    if api.SetThreadDpiAwarenessContext is not None:
        aware = api.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
        if not aware:
            aware = api.SetThreadDpiAwarenessContext(_PER_MONITOR_AWARE)
    token = ctypes.c_size_t()
    started = api.GdiplusStartup(
        ctypes.byref(token), ctypes.byref(_GdiplusStartupInput(1, None, False, False)), None
    )
    if started:
        raise OSError(f"GdiplusStartup: {started}")
    try:
        return _Window(api, asked, numbers, icon, dpi).run()
    finally:
        api.GdiplusShutdown(token)
        if aware:
            api.SetThreadDpiAwarenessContext(aware)


class _Window:
    """The window while it is up. Everything here runs on the thread that
    called `show`: Windows calls `_on_message` there, from the loop in
    `run`."""

    def __init__(
        self, api: Any, asked: Asked, numbers: Sequence[int], icon: Path, dpi: int | None
    ) -> None:
        self._api = api
        self._asked = asked
        self._parts = parts(asked, numbers)
        self._icon_file = icon
        self._given_dpi = dpi
        self._window: Any = None
        self._answer: int | None = None
        self._open = False
        self._palette = LIGHT
        self._scale = 1.0
        # Each part's control, by the part's place among the parts: every
        # one but the logo has one.
        self._controls: dict[int, Any] = {}
        self._buttons: dict[int, Part] = {}
        self._colours: dict[int, int] = {}
        self._placed: list[Placed] = []
        self._hot: int | None = None
        # What Windows holds for the window until it closes.
        self._fonts: dict[str, Any] = {}
        self._brush: Any = None
        # The brush for a warning's box, and the control that stands in it.
        self._warning_brush: Any = None
        self._warning: int = 0
        self._logo: Any = None
        self._icons: list[Any] = []
        self._procedure: Any = None
        self._failed: Exception | None = None

    # ── Made, shown, answered ────────────────────────────────────────────

    def run(self) -> int | None:
        if sys.platform != "win32":
            raise OSError("Windows only")
        api = self._api
        self._procedure = api.DLGPROC(self._on_message)
        described = template(self._asked.title)
        # Whatever happens from here on, what Windows holds for the window
        # (its fonts, brushes and icons) is given back: also where the
        # window could not be made, or had no room.
        try:
            self._window = api.CreateDialogIndirectParamW(
                api.GetModuleHandleW(None), described, None, self._procedure, 0
            )
            if not self._window:
                raise ctypes.WinError(ctypes.get_last_error())
            if self._failed is not None:
                # Not shown in part, nor where the screen has no room for it.
                api.DestroyWindow(self._window)
                if isinstance(self._failed, NoRoom):
                    raise self._failed
                raise OSError("The first start's window could not be made") from self._failed
            self._open = True
            api.ShowWindow(self._window, _SW_SHOWNORMAL)
            api.PostMessageW(self._window, _WM_COME_FORWARD, 0, 0)
            message = wintypes.MSG()
            while self._open and api.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if self._ours_first(message):
                    continue
                if not api.IsDialogMessageW(self._window, ctypes.byref(message)):
                    api.TranslateMessage(ctypes.byref(message))
                    api.DispatchMessageW(ctypes.byref(message))
        finally:
            if self._open:
                api.DestroyWindow(self._window)
            self._let_go()
        if self._failed is not None:
            # Closed for something that went wrong in it, which is no
            # answer of a person's.
            raise OSError("The first start's window stopped") from self._failed
        return self._answer

    def _ours_first(self, message: Any) -> bool:
        """What the window does with a message before Windows' own dialog
        keys see it. Whether that was all there is to do with it.

        Enter presses the button the keyboard is on. Windows' dialog keys
        would press the first button whichever has the keyboard: a button
        that is drawn here can't tell them that it is a button to press."""
        button = self._buttons.get(_number(message.hWnd))
        if button is None:
            return False
        if message.message == _WM_KEYDOWN and message.wParam == _VK_RETURN:
            self._answered(button.number)
            return True
        if message.message == _WM_MOUSEMOVE:
            self._point_at(_number(message.hWnd))
        elif message.message == _WM_MOUSELEAVE:
            self._point_at(None)
        return False

    def _point_at(self, button: int | None) -> None:
        """The pointer is on `button` now, or on none: each is drawn again
        as it then looks."""
        api = self._api
        if button == self._hot:
            return
        before, self._hot = self._hot, button
        for changed in (before, button):
            if changed is not None:
                api.InvalidateRect(changed, None, False)
        if button is not None:
            # So that Windows says when the pointer has left it.
            track = _TrackMouseEvent(ctypes.sizeof(_TrackMouseEvent), _TME_LEAVE, button, 0)
            api.TrackMouseEvent(ctypes.byref(track))

    def _answered(self, number: int | None) -> None:
        if self._open:
            self._answer = number
            self._api.DestroyWindow(self._window)

    def _on_message(self, window: Any, message: int, wparam: int, lparam: int) -> int:
        """The dialog's procedure. Nothing raised may cross back into
        Windows: it is kept, and the window is closed for it."""
        try:
            return self._answer_to(window, message, wparam, lparam)
        except Exception as exc:
            if not isinstance(exc, NoRoom):
                logger.exception("The first start's window could not answer a message")
            self._failed = self._failed or exc
            if self._open:
                self._open = False
                self._api.DestroyWindow(window)
            return 0

    def _answer_to(self, window: Any, message: int, wparam: int, lparam: int) -> int:
        api = self._api
        if message == _WM_INITDIALOG:
            self._window = window
            self._fill()
            # The keyboard is put on the first button here, once the window
            # is on the screen, and not by Windows.
            return 0
        if message == _WM_COMMAND:
            number = wparam & 0xFFFF
            if number == _IDCANCEL:
                # Escape, which Windows' dialog keys turn into this.
                self._answered(None)
            elif any(part.number == number for part in self._buttons.values()):
                self._answered(number)
            return 1
        if message == _WM_CLOSE:
            self._answered(None)
            return 1
        if message == _WM_DESTROY:
            self._open = False
            return 0
        if message == _WM_ERASEBKGND:
            self._draw_background(wparam)
            return 1
        if message in (_WM_CTLCOLORDLG, _WM_CTLCOLORBTN):
            return _number(self._brush)
        if message == _WM_CTLCOLORSTATIC:
            palette = self._palette
            api.SetTextColor(wparam, _colorref(self._colours.get(lparam, palette.text)))
            if lparam == self._warning:
                api.SetBkColor(wparam, _colorref(palette.warning))
                return _number(self._warning_brush)
            api.SetBkColor(wparam, _colorref(palette.background))
            return _number(self._brush)
        if message == _WM_DRAWITEM:
            item = ctypes.cast(lparam, ctypes.POINTER(_DrawItem)).contents
            self._draw_button(item)
            return 1
        if message == _WM_DPICHANGED and self._given_dpi is None:
            suggested = ctypes.cast(lparam, ctypes.POINTER(wintypes.RECT)).contents
            self._arrange(wparam & 0xFFFF, at=(suggested.left, suggested.top))
            return 1
        if message in (_WM_SETTINGCHANGE, _WM_SYSCOLORCHANGE) and self._open:
            # Light to dark, or high contrast turned on, while it is up.
            self._colour()
            self._draw_again()
            return 0
        if message == _WM_ACTIVATE and wparam & 0xFFFF and self._open:
            api.PostMessageW(window, _WM_COME_FORWARD, 1, 0)
            return 0
        if message == _WM_COME_FORWARD:
            if not wparam:
                # In front of the other windows now, and not held there:
                # the first start's window, behind a browser's, would offer
                # the sign-in to nobody, and one that stayed in front would
                # be in the way of everything a person did next.
                flags = _SWP_NOMOVE | _SWP_NOSIZE
                api.SetWindowPos(window, _HWND_TOPMOST, 0, 0, 0, 0, flags)
                api.SetWindowPos(window, _HWND_NOTOPMOST, 0, 0, 0, 0, flags)
                api.SetForegroundWindow(window)
            if _number(api.GetFocus()) not in self._buttons and self._buttons:
                api.SetFocus(next(iter(self._buttons)))
            return 1
        return 0

    # ── What it holds ────────────────────────────────────────────────────

    def _fill(self) -> None:
        """Make the window's controls, in the order they are read and the
        keyboard goes through them, and put each in its place."""
        if sys.platform != "win32":
            raise OSError("Windows only")
        api = self._api
        window = self._window
        if api.SetDialogDpiChangeBehavior is not None:
            api.SetDialogDpiChangeBehavior(window, _DDC_DISABLE_ALL, _DDC_DISABLE_ALL)
        instance = api.GetModuleHandleW(None)
        first_button = True
        for place, part in enumerate(self._parts):
            if part.kind == "logo":
                # Drawn on the background (_draw_background).
                continue
            if part.kind == "button":
                style = _WS_CHILD | _WS_VISIBLE | _WS_TABSTOP | _BS_OWNERDRAW
                if first_button:
                    style |= _WS_GROUP
                control = api.CreateWindowExW(
                    0, "BUTTON", part.text, style, 0, 0, 0, 0, window, part.number, instance, None
                )
                if control:
                    self._buttons[_number(control)] = part
                    if first_button:
                        api.SendMessageW(window, _DM_SETDEFID, part.number, 0)
                first_button = False
            else:
                style = _WS_CHILD | _WS_VISIBLE | _SS_NOPREFIX
                if part.kind in ("heading", "lead"):
                    style |= _SS_CENTER
                control = api.CreateWindowExW(
                    0, "STATIC", part.text, style, 0, 0, 0, 0, window, None, instance, None
                )
            if not control:
                raise ctypes.WinError(ctypes.get_last_error())
            self._controls[place] = control
        self._colour()
        # Where the person is: the display the pointer is on.
        point = wintypes.POINT()
        api.GetCursorPos(ctypes.byref(point))
        monitor = api.MonitorFromPoint(point, 1)
        work = self._work_area(monitor)
        if work is not None:
            api.SetWindowPos(
                window,
                None,
                work.left,
                work.top,
                0,
                0,
                _SWP_NOSIZE | _SWP_NOZORDER | _SWP_NOACTIVATE,
            )
        dpi = self._given_dpi
        if dpi is None:
            dpi = api.GetDpiForWindow(window) if api.GetDpiForWindow is not None else 96
        self._arrange(dpi or 96)

    def _work_area(self, monitor: Any) -> Any:
        info = _MonitorInfo()
        info.cbSize = ctypes.sizeof(info)
        if monitor and self._api.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return info.rcWork
        return None

    def _colour(self) -> None:
        """Take the colours for the desktop as it is now: Windows' own
        with high contrast on, else dark or light as apps are set."""
        api = self._api
        contrast_on = _HighContrast()
        contrast_on.cbSize = ctypes.sizeof(contrast_on)
        asked = api.SystemParametersInfoW(
            _SPI_GETHIGHCONTRAST, contrast_on.cbSize, ctypes.byref(contrast_on), 0
        )
        if asked and contrast_on.dwFlags & _HCF_HIGHCONTRASTON:
            self._palette = contrast_palette(lambda index: _rgb(api.GetSysColor(index)))
        else:
            self._palette = DARK if apps_are_dark() else LIGHT
        palette = self._palette
        if self._brush:
            api.DeleteObject(self._brush)
        self._brush = api.CreateSolidBrush(_colorref(palette.background))
        if self._warning_brush:
            api.DeleteObject(self._warning_brush)
        self._warning_brush = api.CreateSolidBrush(_colorref(palette.warning))
        self._colours = {
            _number(control): palette.quiet
            if self._parts[place].kind in ("lead", "note")
            else palette.text
            for place, control in self._controls.items()
        }
        for place, control in self._controls.items():
            if self._parts[place].kind == "warning":
                self._warning = _number(control)
                self._colours[self._warning] = palette.on_warning
        if api.DwmSetWindowAttribute is not None:
            dark = ctypes.c_int(1 if palette.dark else 0)
            for attribute in (_DWMWA_DARK_TITLE_BAR, _DWMWA_DARK_TITLE_BAR_BEFORE_20H1):
                if not api.DwmSetWindowAttribute(
                    self._window, attribute, ctypes.byref(dark), ctypes.sizeof(dark)
                ):
                    break
        if self._placed:
            # Drawn before, for other colours: the logo is one of two.
            self._set_logo()

    def _arrange(self, dpi: int, at: tuple[int, int] | None = None) -> None:
        """Size the letters for a display of `dpi`, put each part in its
        place and make the window as tall as what it holds. Centred on
        its display, or with its corner `at` where Windows suggests one
        (it was moved to a display of another scaling)."""
        api = self._api
        window = self._window
        self._scale = dpi / 96
        self._make_fonts()

        # The frame is Windows' to draw, for the display the window is on:
        # also where the letters are sized for another (a picture).
        frame_dpi = dpi
        if api.GetDpiForWindow is not None:
            frame_dpi = api.GetDpiForWindow(window) or dpi

        def framed(width: int, height: int) -> tuple[int, int]:
            frame = wintypes.RECT(0, 0, width, height)
            if api.AdjustWindowRectExForDpi is not None:
                api.AdjustWindowRectExForDpi(
                    ctypes.byref(frame), _STYLE, False, _WS_EX_APPWINDOW, frame_dpi
                )
            else:
                api.AdjustWindowRectEx(ctypes.byref(frame), _STYLE, False, _WS_EX_APPWINDOW)
            return frame.right - frame.left, frame.bottom - frame.top

        point = wintypes.POINT()
        if at is None:
            api.GetCursorPos(ctypes.byref(point))
        else:
            point.x, point.y = at
        work = self._work_area(api.MonitorFromPoint(point, 1))
        inside = round(WIDTH * self._scale)
        room_for = None
        if work is not None:
            # What the screen has room for, less the window's own frame.
            room_for = (work.bottom - work.top) - (framed(inside, 0)[1])
        device = api.GetDC(window)
        try:
            self._placed, height = fitted(
                self._parts,
                self._scale,
                lambda part, width: self._tall(device, part, width),
                room_for,
            )
        finally:
            api.ReleaseDC(window, device)
        if at is None and not has_room(height, room_for):
            # Before it is shown. Moved later to a display with less room,
            # it stays as it is, from the top of that display.
            raise NoRoom(
                f"The first start's window is {height} pixels tall inside, and this screen "
                f"has room for {room_for}"
            )
        for place, placed in enumerate(self._placed):
            control = self._controls.get(place)
            if control is None:
                continue
            api.SendMessageW(control, _WM_SETFONT, _number(self._fonts[placed.part.kind]), 0)
            api.MoveWindow(control, placed.left, placed.top, placed.width, placed.height, False)
        self._set_logo()
        self._set_icons(dpi)
        width, tall = framed(inside, height)
        left, top = at if at is not None else (0, 0)
        if at is None and work is not None:
            left = work.left + max(0, (work.right - work.left - width) // 2)
            top = work.top + max(0, (work.bottom - work.top - tall) // 2)
        api.SetWindowPos(window, None, left, top, width, tall, _SWP_NOZORDER | _SWP_NOACTIVATE)
        self._draw_again()

    def _draw_again(self) -> None:
        """Have the window and everything in it drawn again: its controls
        too, which a window that leaves them out of its own drawing does
        not have drawn by itself."""
        self._api.RedrawWindow(
            self._window, None, None, _RDW_INVALIDATE | _RDW_ERASE | _RDW_ALLCHILDREN
        )

    def _make_fonts(self) -> None:
        api = self._api
        for font in self._fonts.values():
            api.DeleteObject(font)
        self._fonts = {}
        device = api.GetDC(self._window)
        try:
            for kind, (size, weight) in LETTERS.items():
                faces = TEXT_FONTS if weight <= 400 else HEAVIER_FONTS
                if kind == "heading":
                    faces = HEADING_FONTS
                self._fonts[kind] = self._font(device, faces, size, weight)
            self._fonts["mark"] = self._font(device, MARK_FONTS, MARK - 2, 400, or_none=True)
        finally:
            api.ReleaseDC(self._window, device)

    def _font(
        self, device: Any, faces: Sequence[str], size: int, weight: int, *, or_none: bool = False
    ) -> Any:
        """The first of `faces` this Windows has, `size` pixels tall on a
        display at 100%. Windows gives some other font for a name it
        doesn't have: told by the name of what it gave. With `or_none`,
        nothing where it has none of them; else the last, whatever
        Windows makes of it."""
        api = self._api
        height = -round(size * self._scale)
        made = None
        for face in faces:
            made = api.CreateFontW(
                height,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                _DEFAULT_CHARSET,
                0,
                0,
                _CLEARTYPE_QUALITY,
                0,
                face,
            )
            before = api.SelectObject(device, made)
            given = ctypes.create_unicode_buffer(64)
            api.GetTextFaceW(device, 64, given)
            api.SelectObject(device, before)
            if given.value.casefold() == face.casefold():
                return made
            if face != faces[-1] or or_none:
                api.DeleteObject(made)
                made = None
        return made

    def _tall(self, device: Any, part: Part, width: int) -> int:
        """How tall `part`'s text is at `width`, as its control breaks it
        into lines."""
        api = self._api
        before = api.SelectObject(device, self._fonts[part.kind])
        box = wintypes.RECT(0, 0, width, 0)
        api.DrawTextW(
            device, part.text, -1, ctypes.byref(box), _DT_CALCRECT | _DT_WORDBREAK | _DT_NOPREFIX
        )
        api.SelectObject(device, before)
        return int(box.bottom - box.top)

    def _set_logo(self) -> None:
        """Make the logo's picture at the size it has now, on the window's
        background: the one for a dark background or the one for a light
        one."""
        api = self._api
        for placed in self._placed:
            if placed.part.kind != "logo":
                continue
            file = PICTURES / (LOGO_ON_DARK if self._palette.dark else LOGO_ON_LIGHT)
            picture = self._picture(file, placed.width, placed.height)
            if self._logo:
                api.DeleteObject(self._logo)
            self._logo = picture

    def _picture(self, file: Path, width: int, height: int) -> Any:
        """The picture in `file`, `width` by `height`, on the window's
        background, as a bitmap Windows draws. Nothing where it could not
        be read: the window is shown without it."""
        api = self._api
        source, canvas, graphics = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        made = wintypes.HANDLE()
        background = 0xFF000000 | self._palette.background
        try:
            if api.GdipCreateBitmapFromFile(str(file), ctypes.byref(source)):
                logger.warning("The picture %s could not be read", file)
                return None
            api.GdipCreateBitmapFromScan0(
                width, height, 0, _GDIP_32BPP_PARGB, None, ctypes.byref(canvas)
            )
            api.GdipGetImageGraphicsContext(canvas, ctypes.byref(graphics))
            api.GdipGraphicsClear(graphics, background)
            api.GdipSetInterpolationMode(graphics, _GDIP_BICUBIC)
            api.GdipSetPixelOffsetMode(graphics, _GDIP_HALF_PIXEL)
            api.GdipDrawImageRectI(graphics, source, 0, 0, width, height)
            api.GdipCreateHBITMAPFromBitmap(canvas, ctypes.byref(made), background)
        finally:
            if graphics:
                api.GdipDeleteGraphics(graphics)
            for image in (canvas, source):
                if image:
                    api.GdipDisposeImage(image)
        return made if made else None

    def _set_icons(self, dpi: int) -> None:
        """The app's icon, in the title bar and on the taskbar."""
        api = self._api
        made = []
        for which, metric in ((_ICON_SMALL, _SM_CXSMICON), (_ICON_BIG, _SM_CXICON)):
            if api.GetSystemMetricsForDpi is not None:
                size = api.GetSystemMetricsForDpi(metric, dpi)
            else:
                size = api.GetSystemMetrics(metric)
            icon = api.LoadImageW(
                None, str(self._icon_file), _IMAGE_ICON, size, size, _LR_LOADFROMFILE
            )
            if not icon:
                logger.warning("The icon %s could not be loaded", self._icon_file)
                continue
            api.SendMessageW(self._window, _WM_SETICON, which, _number(icon))
            made.append(icon)
        for icon in self._icons:
            api.DestroyIcon(icon)
        self._icons = made

    # ── Drawn here ───────────────────────────────────────────────────────

    def _draw_background(self, device: Any) -> None:
        """The window's background, and on it the logo and the mark before
        each line of the list: a picture where Windows has the font of
        them, else a plain mark."""
        api = self._api
        area = wintypes.RECT()
        api.GetClientRect(self._window, ctypes.byref(area))
        api.FillRect(device, ctypes.byref(area), self._brush)
        for placed in self._placed:
            if placed.part.kind == "logo" and self._logo:
                aside = api.CreateCompatibleDC(device)
                before = api.SelectObject(aside, self._logo)
                api.BitBlt(
                    device,
                    placed.left,
                    placed.top,
                    placed.width,
                    placed.height,
                    aside,
                    0,
                    0,
                    _SRCCOPY,
                )
                api.SelectObject(aside, before)
                api.DeleteDC(aside)
        for placed in self._placed:
            if placed.part.kind == "warning":
                self._draw_box(device, placed)
        pictures = self._fonts.get("mark")
        api.SetBkMode(device, _TRANSPARENT)
        api.SetTextColor(device, _colorref(self._palette.mark))
        for placed in self._placed:
            if placed.part.kind != "does":
                continue
            mark = MARKS.get(placed.part.text) if pictures else None
            font = pictures if mark else self._fonts.get("does")
            before = api.SelectObject(device, font)
            # Beside the line's first row of letters.
            row = min(placed.height, round((LETTERS["does"][0] + 6) * self._scale))
            left = round(MARGIN * self._scale)
            box = wintypes.RECT(
                left, placed.top, left + round(MARK * self._scale), placed.top + row
            )
            api.DrawTextW(
                device,
                mark or PLAIN_MARK,
                -1,
                ctypes.byref(box),
                _DT_CENTER | _DT_VCENTER | _DT_SINGLELINE | _DT_NOPREFIX,
            )
            api.SelectObject(device, before)

    def _draw_box(self, device: Any, placed: Placed) -> None:
        """The box a warning stands in: around its letters, as wide as
        the rest of the window's text, filled and with an edge."""
        api = self._api
        across = round(WARNING_ROOM[0] * self._scale)
        down = round(WARNING_ROOM[1] * self._scale)
        left, top = placed.left - across + 0.5, placed.top - down + 0.5
        width, height = placed.width + 2 * across - 1.0, placed.height + 2 * down - 1.0
        corner = 2.0 * round(WARNING_CORNER * self._scale)
        graphics, path = ctypes.c_void_p(), ctypes.c_void_p()
        if api.GdipCreateFromHDC(device, ctypes.byref(graphics)):
            return
        try:
            api.GdipSetSmoothingMode(graphics, _GDIP_ANTIALIAS)
            api.GdipSetPixelOffsetMode(graphics, _GDIP_HALF_PIXEL)
            if api.GdipCreatePath(0, ctypes.byref(path)):
                return
            right, bottom = left + width - corner, top + height - corner
            api.GdipAddPathArc(path, left, top, corner, corner, 180.0, 90.0)
            api.GdipAddPathArc(path, right, top, corner, corner, 270.0, 90.0)
            api.GdipAddPathArc(path, right, bottom, corner, corner, 0.0, 90.0)
            api.GdipAddPathArc(path, left, bottom, corner, corner, 90.0, 90.0)
            api.GdipClosePathFigure(path)
            brush, pen = ctypes.c_void_p(), ctypes.c_void_p()
            if not api.GdipCreateSolidFill(0xFF000000 | self._palette.warning, ctypes.byref(brush)):
                api.GdipFillPath(graphics, brush, path)
                api.GdipDeleteBrush(brush)
            edge = 0xFF000000 | self._palette.warning_edge
            if not api.GdipCreatePen1(edge, 1.0, _GDIP_PIXELS, ctypes.byref(pen)):
                api.GdipDrawPath(graphics, pen, path)
                api.GdipDeletePen(pen)
        finally:
            if path:
                api.GdipDeletePath(path)
            api.GdipDeleteGraphics(graphics)

    def _draw_button(self, item: Any) -> None:
        """A button, as the page that approves the sign-in draws one: a
        rounded bar, the first one filled and the others with an edge,
        lighter under the pointer and while pressed, and with a ring
        inside it while the keyboard is on it."""
        api = self._api
        part = self._buttons.get(_number(item.hwndItem))
        if part is None:
            return
        palette = self._palette
        first = part.number == next(iter(self._buttons.values())).number
        fill, letters = (
            (palette.first, palette.on_first) if first else (palette.other, palette.on_other)
        )
        if item.itemState & _ODS_SELECTED:
            fill = mixed(fill, letters, 0.22)
        elif _number(item.hwndItem) == self._hot:
            fill = mixed(fill, letters, 0.1)
        width = item.rcItem.right - item.rcItem.left
        height = item.rcItem.bottom - item.rcItem.top
        # Drawn aside and put on the screen in one piece, so that nothing
        # flickers under the pointer.
        aside = api.CreateCompatibleDC(item.hDC)
        bitmap = api.CreateCompatibleBitmap(item.hDC, width, height)
        before = api.SelectObject(aside, bitmap)
        try:
            whole = wintypes.RECT(0, 0, width, height)
            api.FillRect(aside, ctypes.byref(whole), self._brush)
            graphics = ctypes.c_void_p()
            if not api.GdipCreateFromHDC(aside, ctypes.byref(graphics)):
                api.GdipSetSmoothingMode(graphics, _GDIP_ANTIALIAS)
                api.GdipSetPixelOffsetMode(graphics, _GDIP_HALF_PIXEL)
                self._bar(graphics, 0.5, 0.5, width - 1.0, height - 1.0, fill=fill)
                if not first:
                    self._bar(graphics, 0.5, 0.5, width - 1.0, height - 1.0, edge=palette.edge)
                if item.itemState & _ODS_FOCUS and not item.itemState & _ODS_NOFOCUSRECT:
                    inset = round(3 * self._scale) + 0.5
                    self._bar(
                        graphics,
                        inset,
                        inset,
                        width - 2 * inset,
                        height - 2 * inset,
                        edge=letters,
                        pen=max(2.0, round(2 * self._scale)),
                    )
                api.GdipDeleteGraphics(graphics)
            font = api.SelectObject(aside, self._fonts["button"])
            api.SetBkMode(aside, _TRANSPARENT)
            api.SetTextColor(aside, _colorref(letters))
            api.DrawTextW(
                aside,
                part.text,
                -1,
                ctypes.byref(whole),
                _DT_CENTER | _DT_VCENTER | _DT_SINGLELINE | _DT_NOPREFIX,
            )
            api.SelectObject(aside, font)
            api.BitBlt(
                item.hDC, item.rcItem.left, item.rcItem.top, width, height, aside, 0, 0, _SRCCOPY
            )
        finally:
            api.SelectObject(aside, before)
            api.DeleteObject(bitmap)
            api.DeleteDC(aside)

    def _bar(
        self,
        graphics: Any,
        left: float,
        top: float,
        width: float,
        height: float,
        *,
        fill: int | None = None,
        edge: int | None = None,
        pen: float = 1.0,
    ) -> None:
        """A bar with round ends: filled, or its edge alone."""
        api = self._api
        path = ctypes.c_void_p()
        if api.GdipCreatePath(0, ctypes.byref(path)):
            return
        try:
            across = min(height, width)
            api.GdipAddPathArc(path, left, top, across, across, 90.0, 180.0)
            api.GdipAddPathArc(path, left + width - across, top, across, across, 270.0, 180.0)
            api.GdipClosePathFigure(path)
            if fill is not None:
                brush = ctypes.c_void_p()
                if not api.GdipCreateSolidFill(0xFF000000 | fill, ctypes.byref(brush)):
                    api.GdipFillPath(graphics, brush, path)
                    api.GdipDeleteBrush(brush)
            if edge is not None:
                drawn = ctypes.c_void_p()
                if not api.GdipCreatePen1(
                    0xFF000000 | edge, pen, _GDIP_PIXELS, ctypes.byref(drawn)
                ):
                    api.GdipDrawPath(graphics, drawn, path)
                    api.GdipDeletePen(drawn)
        finally:
            api.GdipDeletePath(path)

    def _let_go(self) -> None:
        """Give back what Windows held for the window."""
        api = self._api
        for held in (*self._fonts.values(), self._brush, self._warning_brush, self._logo):
            if held:
                api.DeleteObject(held)
        for icon in self._icons:
            api.DestroyIcon(icon)
        self._fonts, self._brush, self._logo, self._icons = {}, None, None, []
        self._warning_brush = None


def _number(handle: Any) -> int:
    """A handle as a number, whichever way ctypes gave it; 0 for none."""
    value = handle.value if hasattr(handle, "value") else handle
    return int(value) if value else 0


def _colorref(colour: int) -> int:
    """0xRRGGBB as GDI takes a colour: 0x00BBGGRR."""
    return ((colour & 0xFF) << 16) | (colour & 0xFF00) | ((colour >> 16) & 0xFF)


def _rgb(colorref: int) -> int:
    """A colour as GDI gives one (0x00BBGGRR), as 0xRRGGBB. The same swap
    of red and blue as `_colorref`, which undoes itself."""
    return _colorref(colorref)


_api_made: Any = None


def _api() -> Any:
    """The calls the window is made of, each with its signature: a handle
    or an LPARAM is wider than the int ctypes assumes. A call that only a
    later Windows has is None where it is missing."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    global _api_made
    if _api_made is not None:
        return _api_made
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    gdiplus = ctypes.WinDLL("gdiplus", use_last_error=True)
    handle, uint, integer, text = wintypes.HANDLE, wintypes.UINT, ctypes.c_int, wintypes.LPCWSTR
    wparam, lparam, result = wintypes.WPARAM, wintypes.LPARAM, ctypes.c_ssize_t
    pointer, real, dword, boolean = ctypes.c_void_p, ctypes.c_float, wintypes.DWORD, wintypes.BOOL
    api = SimpleNamespace()
    api.DLGPROC = ctypes.WINFUNCTYPE(result, handle, uint, wparam, lparam)

    def take(
        library: Any, name: str, argtypes: list[Any], restype: Any, *, later: bool = False
    ) -> None:
        function = getattr(library, name, None)
        if function is None:
            if not later:
                raise OSError(f"Windows has no {name}")
            setattr(api, name, None)
            return
        function.argtypes, function.restype = argtypes, restype
        setattr(api, name, function)

    take(kernel32, "GetModuleHandleW", [text], handle)
    take(
        user32, "CreateDialogIndirectParamW", [handle, pointer, handle, api.DLGPROC, lparam], handle
    )
    take(
        user32,
        "CreateWindowExW",
        [dword, text, text, dword, *([integer] * 4), handle, handle, handle, pointer],
        handle,
    )
    take(user32, "DestroyWindow", [handle], boolean)
    take(user32, "SendMessageW", [handle, uint, wparam, lparam], result)
    take(user32, "PostMessageW", [handle, uint, wparam, lparam], boolean)
    take(user32, "GetMessageW", [pointer, handle, uint, uint], integer)
    take(user32, "IsDialogMessageW", [handle, pointer], boolean)
    take(user32, "TranslateMessage", [pointer], boolean)
    take(user32, "DispatchMessageW", [pointer], result)
    take(user32, "ShowWindow", [handle, integer], boolean)
    take(user32, "SetWindowPos", [handle, handle, *([integer] * 4), uint], boolean)
    take(user32, "MoveWindow", [handle, *([integer] * 4), boolean], boolean)
    take(user32, "SetForegroundWindow", [handle], boolean)
    take(user32, "SetFocus", [handle], handle)
    take(user32, "GetFocus", [], handle)
    take(user32, "GetDC", [handle], handle)
    take(user32, "ReleaseDC", [handle, handle], integer)
    take(user32, "DrawTextW", [handle, text, integer, pointer, uint], integer)
    take(user32, "FillRect", [handle, pointer, handle], integer)
    take(user32, "GetClientRect", [handle, pointer], boolean)
    take(user32, "InvalidateRect", [handle, pointer, boolean], boolean)
    take(user32, "RedrawWindow", [handle, pointer, handle, uint], boolean)
    take(user32, "GetCursorPos", [pointer], boolean)
    take(user32, "MonitorFromPoint", [wintypes.POINT, dword], handle)
    take(user32, "GetMonitorInfoW", [handle, pointer], boolean)
    take(user32, "AdjustWindowRectEx", [pointer, dword, boolean, dword], boolean)
    take(user32, "GetSystemMetrics", [integer], integer)
    take(user32, "LoadImageW", [handle, text, uint, integer, integer, uint], handle)
    take(user32, "DestroyIcon", [handle], boolean)
    take(user32, "TrackMouseEvent", [pointer], boolean)
    take(user32, "SystemParametersInfoW", [uint, uint, pointer, uint], boolean)
    take(user32, "GetSysColor", [integer], dword)
    # Windows 10's, from its 2016 and 2017 updates on.
    take(user32, "GetDpiForWindow", [handle], uint, later=True)
    take(
        user32,
        "AdjustWindowRectExForDpi",
        [pointer, dword, boolean, dword, uint],
        boolean,
        later=True,
    )
    take(user32, "GetSystemMetricsForDpi", [integer, uint], integer, later=True)
    take(user32, "SetThreadDpiAwarenessContext", [handle], handle, later=True)
    take(user32, "SetDialogDpiChangeBehavior", [handle, integer, integer], boolean, later=True)
    take(
        gdi32,
        "CreateFontW",
        [*([integer] * 5), *([dword] * 8), text],
        handle,
    )
    take(gdi32, "SelectObject", [handle, handle], handle)
    take(gdi32, "DeleteObject", [handle], boolean)
    take(gdi32, "CreateSolidBrush", [dword], handle)
    take(gdi32, "SetTextColor", [handle, dword], dword)
    take(gdi32, "SetBkColor", [handle, dword], dword)
    take(gdi32, "SetBkMode", [handle, integer], integer)
    take(gdi32, "GetTextFaceW", [handle, integer, wintypes.LPWSTR], integer)
    take(gdi32, "CreateCompatibleDC", [handle], handle)
    take(gdi32, "CreateCompatibleBitmap", [handle, integer, integer], handle)
    take(gdi32, "BitBlt", [handle, *([integer] * 4), handle, integer, integer, dword], boolean)
    take(gdi32, "DeleteDC", [handle], boolean)
    take(gdiplus, "GdiplusStartup", [pointer, pointer, pointer], integer)
    take(gdiplus, "GdiplusShutdown", [ctypes.c_size_t], None)
    take(gdiplus, "GdipCreateBitmapFromFile", [text, pointer], integer)
    take(
        gdiplus,
        "GdipCreateBitmapFromScan0",
        [integer, integer, integer, integer, pointer, pointer],
        integer,
    )
    take(gdiplus, "GdipGetImageGraphicsContext", [pointer, pointer], integer)
    take(gdiplus, "GdipCreateFromHDC", [handle, pointer], integer)
    take(gdiplus, "GdipDeleteGraphics", [pointer], integer)
    take(gdiplus, "GdipGraphicsClear", [pointer, ctypes.c_uint32], integer)
    take(gdiplus, "GdipSetInterpolationMode", [pointer, integer], integer)
    take(gdiplus, "GdipSetPixelOffsetMode", [pointer, integer], integer)
    take(gdiplus, "GdipSetSmoothingMode", [pointer, integer], integer)
    take(gdiplus, "GdipDrawImageRectI", [pointer, pointer, *([integer] * 4)], integer)
    take(gdiplus, "GdipCreateHBITMAPFromBitmap", [pointer, pointer, ctypes.c_uint32], integer)
    take(gdiplus, "GdipDisposeImage", [pointer], integer)
    take(gdiplus, "GdipCreatePath", [integer, pointer], integer)
    take(gdiplus, "GdipAddPathArc", [pointer, *([real] * 6)], integer)
    take(gdiplus, "GdipClosePathFigure", [pointer], integer)
    take(gdiplus, "GdipDeletePath", [pointer], integer)
    take(gdiplus, "GdipFillPath", [pointer, pointer, pointer], integer)
    take(gdiplus, "GdipDrawPath", [pointer, pointer, pointer], integer)
    take(gdiplus, "GdipCreateSolidFill", [ctypes.c_uint32, pointer], integer)
    take(gdiplus, "GdipDeleteBrush", [pointer], integer)
    take(gdiplus, "GdipCreatePen1", [ctypes.c_uint32, real, integer, pointer], integer)
    take(gdiplus, "GdipDeletePen", [pointer], integer)
    api.DwmSetWindowAttribute = None
    try:
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
    except OSError:
        pass
    else:
        take(
            dwmapi,
            "DwmSetWindowAttribute",
            [handle, dword, pointer, dword],
            ctypes.c_long,
            later=True,
        )
    _api_made = api
    return api


__all__ = [
    "DARK",
    "LIGHT",
    "LOGO_ON_DARK",
    "LOGO_ON_LIGHT",
    "MARKS",
    "PICTURES",
    "NoRoom",
    "Palette",
    "Part",
    "Placed",
    "apps_are_dark",
    "contrast",
    "contrast_palette",
    "fitted",
    "has_room",
    "lay_out",
    "parts",
    "show",
    "template",
]
