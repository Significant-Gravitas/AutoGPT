"""The first start's window on Windows (tray/first_window.py): what it
holds and in which order, where each part goes at each scaling, its
colours, and, on Windows, the window itself: the controls a screen reader
reads, the keys, and the answer.

What UI Automation says of the window, which is what Narrator reads, and
how it looks are held by the check of the installed app, on a Windows
build machine (scripts/check_windows_setup.py)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import what_is_on
from autogpt_local_executor.tray import first_window, model, windows
from autogpt_local_executor.tray.first_window import (
    BUTTON_HEIGHT,
    DARK,
    LETTERS,
    LIGHT,
    LOGO,
    MARGIN,
    MARK,
    MARK_ROOM,
    WIDTH,
    Part,
    contrast,
    contrast_palette,
    fitted,
    lay_out,
    parts,
)

on_windows = pytest.mark.skipif(sys.platform != "win32", reason="the window is Windows'")
FRONTEND = Path(__file__).resolve().parents[2] / "autogpt_platform" / "frontend"


def _asked(**given: Any) -> model.Asked:
    return model.welcome(**{"signed_in": False, "starts_at_login": True, **given})


def _held(**given: Any) -> list[Part]:
    asked = _asked(**given)
    return parts(asked, windows.button_ids(asked))


def _measure(scale: float = 1.0) -> Callable[[Part, int], int]:
    """How tall a part's text is at a width, near enough: so many letters
    to a line, and a line a little taller than its letters."""

    def tall(part: Part, width: int) -> int:
        size = LETTERS[part.kind][0] * scale
        to_a_line = max(1, int(width / (size * 0.5)))
        return round(-(-len(part.text) // to_a_line) * size * 1.35)

    return tall


# ── What it holds ────────────────────────────────────────────────────────────


def test_the_window_holds_its_parts_in_the_order_they_are_read() -> None:
    held = _held()

    assert [(part.kind, part.text) for part in held] == [
        ("logo", "AutoGPT"),
        ("heading", "AutoGPT is on this computer"),
        ("lead", "Sign in to connect it to your AutoGPT account."),
        ("intro", "While Otto is working for you, AutoGPT can:"),
        ("does", "See your screen and control the mouse and keyboard"),
        ("does", "Read and change files in the folders you choose"),
        ("does", "Run commands"),
        ("note", "To turn Computer use or Commands off, choose AutoGPT's icon by the clock."),
        (
            "note",
            "Its icon is in the notification area, by the clock. Windows may keep a new icon "
            "out of sight: choose the arrow there to see it. In the Start menu it is AutoGPT "
            "Local PC.",
        ),
        (
            "note",
            "AutoGPT now starts when you sign in to Windows. To turn that off, choose its "
            "icon, then Start at login.",
        ),
        ("button", "Sign in"),
        ("button", "Not now"),
    ]
    # Each button answers with its own number, and nothing else has one.
    assert [part.number for part in held if part.kind == "button"] == [100, 101]
    assert {part.number for part in held if part.kind != "button"} == {0}


def test_every_word_of_the_question_is_in_the_window_and_none_twice() -> None:
    """Whatever the first start has to say (model.welcome), for every case
    of it: nothing is left out of the window, and nothing is added."""
    for signed_in in (True, False):
        for at_login, could_not in ((True, False), (False, True), (False, False)):
            for computer_use in (True, False):
                for commands in (True, False):
                    for administrator in (None, *model.Administrator):
                        asked = _asked(
                            signed_in=signed_in,
                            starts_at_login=at_login,
                            could_not=could_not,
                            allowed=model.Allowed(computer_use=computer_use, commands=commands),
                            administrator=administrator,
                        )
                        window = asked.window
                        assert window is not None
                        held = parts(asked, windows.button_ids(asked))

                        assert [part.text for part in held] == [
                            asked.title,
                            asked.heading,
                            window.lead,
                            *([window.warning] if window.warning else []),
                            window.intro,
                            *window.does,
                            *window.notes,
                            *asked.buttons,
                        ]
                        assert (window.warning is None) is (administrator is None)


def test_a_question_that_is_not_in_parts_has_no_window_of_its_own() -> None:
    plain = model.Asked("AutoGPT", "A heading", "Some text.", ("OK",))

    with pytest.raises(ValueError, match="not in parts"):
        parts(plain, [100])


def test_each_line_of_the_list_has_its_mark() -> None:
    """The picture the page that approves the sign-in has beside the same
    line. A line with none would get the plain mark, and say so of a line
    somebody added without one."""
    lines = what_is_on.listed(computer_use=True, commands=True)

    assert set(first_window.MARKS) == set(lines)
    assert len(set(first_window.MARKS.values())) == len(lines)


# ── Where each part goes ─────────────────────────────────────────────────────


def test_the_parts_are_one_under_the_other_inside_the_windows_margins() -> None:
    placed, height = lay_out(_held(), 1.0, _measure())

    for above, below in zip(placed, placed[1:]):
        assert below.top >= above.top + above.height, (above.part, below.part)
    for part in placed:
        assert part.left >= MARGIN and part.left + part.width <= WIDTH - MARGIN, part.part
        assert part.height > 0
    assert placed[0].top > 0
    assert height > placed[-1].top + placed[-1].height


def test_the_logo_is_centred_the_list_stands_in_and_the_buttons_are_as_wide_as_the_text() -> None:
    placed, _height = lay_out(_held(), 1.0, _measure())
    by_kind: dict[str, list[Any]] = {}
    for part in placed:
        by_kind.setdefault(part.part.kind, []).append(part)
    inner = WIDTH - 2 * MARGIN
    [logo] = by_kind["logo"]

    assert (logo.width, logo.height) == LOGO
    assert logo.left - MARGIN == (inner - LOGO[0]) // 2
    for line in by_kind["does"]:
        # Room for the mark before it.
        assert line.left == MARGIN + MARK + MARK_ROOM
        assert line.left + line.width == WIDTH - MARGIN
    for kind in ("heading", "lead", "intro", "note", "button"):
        for part in by_kind[kind]:
            assert (part.left, part.width) == (MARGIN, inner), kind
    assert {button.height for button in by_kind["button"]} == {BUTTON_HEIGHT}


@pytest.mark.parametrize("scale", [1.25, 1.5, 1.75, 2.0, 3.0])
def test_a_display_at_a_larger_scaling_gets_the_same_window_larger(scale: float) -> None:
    """Everything in step: nothing that stays the size it has at 100%."""
    at_100, tall_at_100 = lay_out(_held(), 1.0, _measure())
    scaled, tall = lay_out(_held(), scale, _measure(scale))

    assert abs(tall - tall_at_100 * scale) <= len(scaled) + 2
    for small, large in zip(at_100, scaled):
        assert abs(large.left - small.left * scale) <= 1, small.part
        assert abs(large.width - small.width * scale) <= 2, small.part
        assert abs(large.top - small.top * scale) <= len(scaled) + 2, small.part


def test_a_window_too_tall_for_its_screen_closes_up_and_keeps_its_letters() -> None:
    """A small display at a large scaling. The room between the parts is
    what gives: never the size of the letters, and never the buttons."""
    held = _held()
    roomy, tall = fitted(held, 1.0, _measure(), None)
    assert (roomy, tall) == lay_out(held, 1.0, _measure())
    assert fitted(held, 1.0, _measure(), tall) == (roomy, tall)

    asked_for: list[tuple[str, int]] = []

    def measure(part: Part, width: int) -> int:
        asked_for.append((part.text, width))
        return _measure()(part, width)

    closer, less_tall = fitted(held, 1.0, measure, tall - 40)

    assert less_tall <= tall - 40
    assert [(part.left, part.width, part.height) for part in closer] == [
        (part.left, part.width, part.height) for part in roomy
    ]
    # And no part over another, however little room there is.
    tightest, _least = fitted(held, 1.0, _measure(), 1)
    for above, below in zip(tightest, tightest[1:]):
        beside = above.top == below.top and below.left >= above.left + above.width
        assert beside or below.top > above.top + above.height, (above.part, below.part)
    # The loosest that fits is taken: not the tightest there is.
    assert less_tall > lay_out(held, 1.0, _measure(), first_window.TIGHTER[-1])[1]
    assert {width for _text, width in asked_for} <= {WIDTH - 2 * MARGIN, WIDTH - 2 * MARGIN - 32}


def test_a_window_with_no_room_even_so_is_one_the_screen_has_no_room_for() -> None:
    """What decides that there is no window at all, and that the question
    is asked in a dialog of Windows' own (NoRoom): its height inside, with
    the least room and the buttons side by side, against the screen's."""
    held = _held(administrator=model.Administrator.THIS_START)
    _least, tall = fitted(held, 1.0, _measure(), 1)

    assert first_window.has_room(tall, tall) and first_window.has_room(tall, tall + 1)
    assert not first_window.has_room(tall, tall - 1)
    # A screen whose room Windows did not say is taken to have it.
    assert first_window.has_room(tall, None)
    # Raised as a failure to make the window is, to the one who asked.
    assert issubclass(first_window.NoRoom, OSError)


def test_a_window_still_too_tall_with_the_least_room_has_its_buttons_side_by_side() -> None:
    """The tallest window there is (the warning with both its sentences)
    on a display with little room: a button under the taskbar is worse
    than two on one line. Only then, and only where there are two."""
    held = _held(administrator=model.Administrator.THIS_START)
    closest, tall = lay_out(held, 1.0, _measure(), first_window.TIGHTER[-1])

    assert fitted(held, 1.0, _measure(), tall) == (closest, tall)
    beside, less_tall = fitted(held, 1.0, _measure(), tall - 1)

    sign_in, not_now = (part for part in beside if part.part.kind == "button")
    assert (sign_in.part.text, not_now.part.text) == ("Sign in", "Not now")
    assert sign_in.top == not_now.top and sign_in.height == not_now.height == BUTTON_HEIGHT
    # The first on the left, each half as wide, with room between them,
    # from the text's left edge to its right one.
    assert sign_in.left == MARGIN and not_now.left + not_now.width == WIDTH - MARGIN
    assert sign_in.width == not_now.width
    assert not_now.left - (sign_in.left + sign_in.width) >= first_window.BESIDE_ROOM
    # Shorter by the one button and the room that was under it.
    saved = BUTTON_HEIGHT + round(10 * first_window.TIGHTER[-1])
    assert less_tall == tall - saved
    # Everything above the buttons is where it was.
    assert beside[:-2] == closest[:-2]
    # A window with one button has it as wide as the text, however little
    # room there is.
    alone = _held(signed_in=True, administrator=model.Administrator.THIS_START)
    [only] = [part for part in fitted(alone, 1.0, _measure(), 1)[0] if part.part.kind == "button"]
    assert (only.left, only.width) == (MARGIN, WIDTH - 2 * MARGIN)


# ── Its colours ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("palette", [LIGHT, DARK], ids=["light", "dark"])
def test_every_letter_can_be_read_on_what_it_is_on(palette: first_window.Palette) -> None:
    """At least 4.5 to 1, which is what WCAG asks of text this size."""
    for letters, on in (
        (palette.text, palette.background),
        (palette.quiet, palette.background),
        (palette.on_first, palette.first),
        (palette.on_other, palette.other),
    ):
        assert contrast(letters, on) >= 4.5, (hex(letters), hex(on))
    assert palette.dark is (first_window.luminance(palette.background) < 0.5)


def test_with_high_contrast_on_the_colours_are_windows_own() -> None:
    """What a person chose there: every letter in Windows' colour for text
    on its background, with no quieter one, and the logo for a dark
    background on a dark one."""
    chosen = {5: 0x000000, 8: 0xFFFFFF, 13: 0x1AEBFF, 14: 0x000000, 15: 0x202020, 18: 0xFFFF00}

    palette = contrast_palette(chosen.__getitem__)

    assert (palette.background, palette.text, palette.quiet, palette.mark) == (
        0x000000,
        0xFFFFFF,
        0xFFFFFF,
        0xFFFFFF,
    )
    assert (palette.first, palette.on_first) == (0x1AEBFF, 0x000000)
    assert (palette.other, palette.on_other, palette.edge) == (0x202020, 0xFFFF00, 0xFFFF00)
    assert palette.dark is True
    light = contrast_palette({**chosen, 5: 0xFFFFFF, 8: 0x000000}.__getitem__)
    assert light.dark is False


def test_a_colour_is_handed_to_windows_the_way_round_it_takes_one() -> None:
    assert first_window._colorref(0x112233) == 0x332211
    assert first_window._rgb(0x332211) == 0x112233
    assert first_window.mixed(0x000000, 0xFFFFFF, 0.5) == 0x808080
    assert first_window.mixed(0x3E3E43, 0xFEFEFE, 0.0) == 0x3E3E43


# ── What the build carries for it ────────────────────────────────────────────


def test_the_logo_is_the_platforms_own_for_a_light_and_for_a_dark_background() -> None:
    """Byte for byte the files the platform's pages have, where this
    checkout has the platform's frontend: no second drawing of the logo."""
    files = {
        first_window.LOGO_ON_LIGHT: "autogpt-logo-light-bg.png",
        first_window.LOGO_ON_DARK: "autogpt-logo-dark-bg.png",
    }

    assert sorted(file.name for file in first_window.PICTURES.iterdir()) == sorted(files)
    for ours, theirs in files.items():
        held = (first_window.PICTURES / ours).read_bytes()
        assert held.startswith(b"\x89PNG\r\n\x1a\n"), ours
        width, height = struct.unpack(">II", held[16:24])
        # The shape the window gives it room for.
        assert abs(width / height - LOGO[0] / LOGO[1]) < 0.02, (ours, width, height)
        # And large enough for a display at 300%.
        assert width >= 3 * LOGO[0]
        source = FRONTEND / "public" / theirs
        if source.is_file():
            assert hashlib.sha256(held).digest() == hashlib.sha256(source.read_bytes()).digest()
    light, dark = (first_window.PICTURES / name for name in files)
    assert light.read_bytes() != dark.read_bytes()


def test_the_dialogs_description_is_a_window_with_a_title_bar_and_nothing_in_it() -> None:
    described = first_window.template("AutoGPT").raw
    style, extended, controls, left, top, width, height = struct.unpack("<IIHhhhh", described[:18])

    # A title bar with the cross and the button that sets the window
    # aside; not shown before it is filled; on the taskbar.
    assert style & 0x00C00000 and style & 0x00080000 and style & 0x00020000
    assert not style & 0x10000000
    assert extended & 0x00040000
    assert (controls, left, top, width, height) == (0, 0, 0, 0, 0)
    # No menu, the dialogs' own class, then the title.
    assert described[18:22] == b"\0\0\0\0"
    assert described[22:].decode("utf-16-le") == "AutoGPT\0"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has the window")
def test_off_windows_there_is_no_window_and_that_is_said() -> None:
    asked = _asked()

    with pytest.raises(OSError, match="Windows only"):
        first_window.show(asked, windows.button_ids(asked), icon=windows.APP_ICON)
    assert first_window.apps_are_dark() is False


# ── The window, on Windows ───────────────────────────────────────────────────

DIALOG = "#32770"
_WM_CLOSE, _WM_KEYDOWN, _WM_KEYUP, _WM_GETICON, _DM_GETDEFID = 0x10, 0x100, 0x101, 0x7F, 0x400
_TAB, _ENTER, _ESCAPE, _SPACE = 0x09, 0x0D, 0x1B, 0x20
# How long a key is given to do what it does (_Up.key).
KEY_SECONDS = 5.0


class _Up:
    """The window, shown on a thread of its own as the app shows it, and
    looked at from outside as another program would."""

    def __init__(self, asked: model.Asked, **given: Any) -> None:
        self.asked = asked
        self.answer: list[Any] = []
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
        handle = ctypes.c_void_p
        self.user32.SendMessageW.restype = ctypes.c_ssize_t
        self.user32.SendMessageW.argtypes = [
            handle,
            ctypes.c_uint,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        ]
        self.user32.PostMessageW.argtypes = [
            handle,
            ctypes.c_uint,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        ]
        self.user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        self.user32.GetWindowLongPtrW.argtypes = [handle, ctypes.c_int]
        self.user32.GetClassNameW.argtypes = [handle, ctypes.c_wchar_p, ctypes.c_int]
        self.user32.GetWindowTextW.argtypes = [handle, ctypes.c_wchar_p, ctypes.c_int]
        self.user32.IsWindowVisible.argtypes = [handle]
        self.user32.GetWindowThreadProcessId.argtypes = [handle, ctypes.c_void_p]
        self.user32.GetClientRect.argtypes = [handle, ctypes.c_void_p]
        self.before = set(self._dialogs())

        def run() -> None:
            try:
                ids = windows.button_ids(asked)
                self.answer.append(first_window.show(asked, ids, icon=windows.APP_ICON, **given))
            except BaseException as exc:
                self.answer.append(exc)

        self.thread = threading.Thread(target=run, name="first-window", daemon=True)
        self.thread.start()
        self.window = 0
        give_up = time.monotonic() + 30
        while time.monotonic() < give_up and not self.window and not self.answer:
            new = [window for window in self._dialogs() if window not in self.before]
            self.window = new[0] if new else 0
            time.sleep(0.05)
        # Shown, and the keyboard put on its first button.
        give_up = time.monotonic() + 10
        while time.monotonic() < give_up and self.window and not self.focus():
            time.sleep(0.05)

    def _dialogs(self) -> list[int]:
        found: list[int] = []

        def look(window: int, _unused: int) -> bool:
            pid = ctypes.c_ulong()
            self.user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            if pid.value == os.getpid() and self.user32.IsWindowVisible(window):
                if self._kind(window) == DIALOG:
                    found.append(window)
            return True

        each = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)  # type: ignore[attr-defined]
        self.user32.EnumWindows(each(look), None)
        return found

    def _kind(self, window: int) -> str:
        kind = ctypes.create_unicode_buffer(64)
        self.user32.GetClassNameW(window, kind, 64)
        return kind.value

    def text(self, window: int) -> str:
        text = ctypes.create_unicode_buffer(1024)
        self.user32.GetWindowTextW(window, text, 1024)
        return text.value

    def controls(self) -> list[tuple[int, str, str, bool]]:
        """Each control in the window, in the order Windows keeps them,
        which is the order a screen reader reads them in and the keyboard
        goes through them: its handle, its kind, its text, and whether
        Tab stops on it."""
        found: list[tuple[int, str, str, bool]] = []

        def look(control: int, _unused: int) -> bool:
            stops = bool(self.user32.GetWindowLongPtrW(control, -16) & 0x00010000)
            found.append((control, self._kind(control).upper(), self.text(control), stops))
            return True

        each = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)  # type: ignore[attr-defined]
        self.user32.EnumChildWindows(self.window, each(look), None)
        return found

    def focus(self) -> int:
        """The control the keyboard is on, in the window's own thread."""

        class Info(ctypes.Structure):
            _fields_ = [
                ("cbSize", ctypes.c_ulong),
                ("flags", ctypes.c_ulong),
                *[
                    (name, ctypes.c_void_p)
                    for name in ("active", "focus", "capture", "menu", "move", "caret")
                ],
                ("rcCaret", ctypes.c_long * 4),
            ]

        info = Info()
        info.cbSize = ctypes.sizeof(info)
        thread = self.user32.GetWindowThreadProcessId(self.window, None)
        self.user32.GetGUIThreadInfo(thread, ctypes.byref(info))
        return int(info.focus or 0)

    def key(self, code: int) -> None:
        """A key, to the control the keyboard is on, as the keyboard's
        own arrive there, and waited for by what it does: Tab until the
        keyboard is on another control, and a key that answers the window
        until the window is gone. For a few seconds at most, however slow
        the machine is, and no longer than the key takes."""
        on = self.focus() or self.window
        self.user32.PostMessageW(on, _WM_KEYDOWN, code, 0)
        self.user32.PostMessageW(on, _WM_KEYUP, code, 0xC0000001)
        give_up = time.monotonic() + KEY_SECONDS
        if code == _TAB:
            while self.focus() == on and time.monotonic() < give_up:
                time.sleep(0.01)
            assert self.focus() != on, "Tab did not move the keyboard"
        else:
            while self.thread.is_alive() and time.monotonic() < give_up:
                time.sleep(0.01)

    def answered(self) -> Any:
        self.thread.join(15)
        assert not self.thread.is_alive(), "the window did not close"
        [answer] = self.answer
        if isinstance(answer, BaseException):
            raise answer
        ids = windows.button_ids(self.asked)
        return self.asked.buttons[ids.index(answer)] if answer in ids else None

    def close(self) -> None:
        if self.thread.is_alive() and self.window:
            self.user32.PostMessageW(self.window, _WM_CLOSE, 0, 0)
        self.thread.join(15)


@pytest.fixture
def up() -> Iterator[Callable[..., _Up]]:
    shown: list[_Up] = []

    def show(asked: model.Asked | None = None, **given: Any) -> _Up:
        shown.append(_Up(asked or _asked(), **given))
        assert shown[-1].window, f"no window came up ({shown[-1].answer})"
        return shown[-1]

    yield show
    for window in shown:
        window.close()


@on_windows
def test_on_windows_a_screen_reader_finds_each_line_and_each_button_in_order(
    up: Callable[..., _Up],
) -> None:
    """Each line is a control of Windows' own with the line as its text,
    and each button one with its name: what Windows tells a screen reader
    of a window. In the order the window is read in. The logo and the
    marks are no controls, and add nothing to be read out."""
    window = up()
    held = parts(window.asked, windows.button_ids(window.asked))

    assert window._kind(window.window) == DIALOG
    assert window.text(window.window) == "AutoGPT"
    assert [(kind, text) for _control, kind, text, _stops in window.controls()] == [
        ("BUTTON" if part.kind == "button" else "STATIC", part.text)
        for part in held
        if part.kind != "logo"
    ]
    # Tab stops on the buttons and on nothing else.
    assert [text for _control, _kind, text, stops in window.controls() if stops] == [
        "Sign in",
        "Not now",
    ]


@on_windows
def test_on_windows_the_window_opens_with_the_keyboard_on_its_first_button(
    up: Callable[..., _Up],
) -> None:
    window = up()
    buttons = {
        text: control for control, kind, text, _stops in window.controls() if kind == "BUTTON"
    }

    assert window.focus() == buttons["Sign in"]
    # Which is also the one Windows has as the window's default.
    answered = window.user32.SendMessageW(window.window, _DM_GETDEFID, 0, 0)
    assert ((answered >> 16) & 0xFFFF, answered & 0xFFFF) == (0x534B, 100)
    # It has the app's icon, for the title bar and for the taskbar.
    assert window.user32.SendMessageW(window.window, _WM_GETICON, 0, 0)
    assert window.user32.SendMessageW(window.window, _WM_GETICON, 1, 0)
    # In front when it opens, and not held in front of everything after.
    assert not window.user32.GetWindowLongPtrW(window.window, -20) & 0x00000008


@on_windows
@pytest.mark.parametrize(
    ("keys", "answer"),
    [
        ([_ENTER], "Sign in"),
        ([_SPACE], "Sign in"),
        ([_TAB, _ENTER], "Not now"),
        ([_TAB, _SPACE], "Not now"),
        ([_TAB, _TAB, _ENTER], "Sign in"),
        ([_ESCAPE], None),
        ([_TAB, _ESCAPE], None),
    ],
)
def test_on_windows_the_keyboard_alone_answers_the_window(
    up: Callable[..., _Up], keys: list[int], answer: str | None
) -> None:
    """Tab goes from button to button and round again, Enter and Space
    press the one the keyboard is on, and Escape closes the window with no
    button chosen. Enter on Not now must never be Sign in: Windows' own
    dialog keys would press the first button whichever has the keyboard,
    of buttons that are drawn by the app."""
    window = up()

    for code in keys:
        window.key(code)

    assert window.answered() == answer


@on_windows
def test_on_windows_tab_moves_the_keyboard_between_the_buttons(up: Callable[..., _Up]) -> None:
    window = up()
    buttons = {
        text: control for control, kind, text, _stops in window.controls() if kind == "BUTTON"
    }

    window.key(_TAB)
    assert window.focus() == buttons["Not now"]
    window.key(_TAB)
    assert window.focus() == buttons["Sign in"]


@on_windows
def test_on_windows_the_cross_closes_the_window_with_no_button_chosen(
    up: Callable[..., _Up],
) -> None:
    window = up()

    window.user32.PostMessageW(window.window, _WM_CLOSE, 0, 0)

    assert window.answered() is None


@on_windows
def test_on_windows_a_computer_that_is_signed_in_has_one_button(up: Callable[..., _Up]) -> None:
    window = up(_asked(signed_in=True))

    assert [text for _c, kind, text, _s in window.controls() if kind == "BUTTON"] == ["OK"]
    assert "This computer is signed in to AutoGPT." in [
        text for _c, _k, text, _s in window.controls()
    ]
    window.key(_ENTER)
    assert window.answered() == "OK"


@on_windows
@pytest.mark.parametrize("how", [None, model.Administrator.THIS_START], ids=["plain", "warned"])
@pytest.mark.parametrize("dpi", [96, 120, 144, 192])
def test_on_windows_the_window_is_drawn_for_the_scaling_it_is_given(
    dpi: int, how: model.Administrator | None
) -> None:
    """As wide inside as the scaling makes it, with every control inside
    it and none over another, and all of it clear of the taskbar: with
    less room between its parts, and its two buttons side by side, where
    this machine's screen needs that.

    Where the screen has no room for it even so (the letters of a display
    at 200%, on a small display that is set to 100%), there is no window,
    and the one who asked is told so."""
    window = _Up(_asked(administrator=how), dpi=dpi)
    try:
        if not window.window:
            assert dpi != 96, "at 100% the smallest screen has room for the window"
            with pytest.raises(first_window.NoRoom):
                window.answered()
            return
        inside = (ctypes.c_long * 4)()
        window.user32.GetClientRect(window.window, ctypes.byref(inside))

        assert inside[2] == round(WIDTH * dpi / 96)
        window.user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        window.user32.ScreenToClient.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        window.user32.SystemParametersInfoW.argtypes = [
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        boxes = []
        for control, _kind, text, _stops in window.controls():
            box = (ctypes.c_long * 4)()
            window.user32.GetWindowRect(control, ctypes.byref(box))
            corner = (ctypes.c_long * 2)(box[0], box[1])
            window.user32.ScreenToClient(window.window, ctypes.byref(corner))
            left, top = corner[0], corner[1]
            boxes.append((left, top, left + box[2] - box[0], top + box[3] - box[1], text))
            assert left >= round(MARGIN * dpi / 96) - 1, text
            assert left + box[2] - box[0] <= inside[2] - round(MARGIN * dpi / 96) + 1, text
        for above, below in zip(boxes, boxes[1:]):
            beside = below[1] == above[1] and below[0] >= above[2]
            assert beside or below[1] >= above[3], (above, below)
        sign_in, not_now = boxes[-2], boxes[-1]
        assert (sign_in[4], not_now[4]) == ("Sign in", "Not now")
        assert not_now[3] < inside[3]
        # The part of the screen that windows have (SPI_GETWORKAREA), and
        # the window with its frame: none of it is under the taskbar.
        room, outer = (ctypes.c_long * 4)(), (ctypes.c_long * 4)()
        window.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(room), 0)
        window.user32.GetWindowRect(window.window, ctypes.byref(outer))
        assert outer[1] >= room[1] and outer[3] <= room[3], (list(outer), list(room))
    finally:
        window.close()


@on_windows
def test_on_windows_a_window_that_cant_be_filled_is_not_shown_and_is_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raised to the one who asked, who then asks in a dialog of Windows'
    own (WindowsShell.ask): never a window with part of what it says."""

    def fails(self: Any) -> None:
        raise RuntimeError("no letters")

    monkeypatch.setattr(first_window._Window, "_fill", fails)
    window = _Up(_asked())

    assert not window.window
    with pytest.raises(OSError, match="could not be made"):
        window.answered()


def _let_go_is_watched(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """How many fonts Windows held for a window when it gave back what it
    held, and how many after: one pair for each time it did."""
    seen: list[tuple[int, int]] = []
    real = first_window._Window._let_go

    def let_go(self: Any) -> None:
        before = len(self._fonts)
        real(self)
        seen.append((before, len(self._fonts)))

    monkeypatch.setattr(first_window._Window, "_let_go", let_go)
    return seen


@on_windows
def test_on_windows_a_window_that_cant_be_made_gives_back_what_windows_held_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its fonts are made by then, and its brushes and icons may be: a
    window that is never shown still gives each back, once."""
    seen = _let_go_is_watched(monkeypatch)

    def fails(self: Any) -> None:
        raise RuntimeError("no logo")

    monkeypatch.setattr(first_window._Window, "_set_logo", fails)
    window = _Up(_asked())

    assert not window.window
    with pytest.raises(OSError, match="could not be made"):
        window.answered()
    [(held, left)] = seen
    assert held > 0 and left == 0


@on_windows
def test_on_windows_a_screen_with_no_room_gets_no_window_and_that_is_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A screen with 300 lines for windows, whatever this machine's has:
    the window would have a button under the taskbar however it is laid
    out, so it is not shown, and the one who asked is told why, to ask in
    a dialog of Windows' own instead. What Windows held is given back."""
    from ctypes import wintypes

    seen = _let_go_is_watched(monkeypatch)
    monkeypatch.setattr(
        first_window._Window, "_work_area", lambda self, monitor: wintypes.RECT(0, 0, 1024, 300)
    )
    window = _Up(_asked())

    assert not window.window
    with pytest.raises(first_window.NoRoom, match="has room for"):
        window.answered()
    assert len(seen) == 1 and seen[0][1] == 0


# ── A warning ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("how", list(model.Administrator))
def test_a_warning_stands_between_the_sign_in_and_the_list(how: model.Administrator) -> None:
    held = _held(administrator=how)

    assert [part.kind for part in held][:5] == ["logo", "heading", "lead", "warning", "intro"]
    assert held[3].text == model.as_administrator(how)
    # And only where there is something to warn of.
    assert "warning" not in [part.kind for part in _held()]


def test_a_warnings_box_is_as_wide_as_the_text_with_its_letters_off_its_edge() -> None:
    placed, _height = lay_out(_held(administrator=model.Administrator.THIS_START), 1.0, _measure())
    by_kind = {part.part.kind: part for part in placed}
    lead, warning, intro = by_kind["lead"], by_kind["warning"], by_kind["intro"]
    across, down = first_window.WARNING_ROOM

    assert warning.left == MARGIN + across
    assert warning.left + warning.width == WIDTH - MARGIN - across
    # The box, which is the letters with that room around them, is as far
    # from what is above it and from what is below as any two parts are.
    assert warning.top - down == lead.top + lead.height + first_window.ROOM
    assert intro.top == warning.top + warning.height + down + first_window.ROOM


@pytest.mark.parametrize("palette", [LIGHT, DARK], ids=["light", "dark"])
def test_a_warning_can_be_read_in_its_box_and_the_box_is_seen(
    palette: first_window.Palette,
) -> None:
    assert contrast(palette.on_warning, palette.warning) >= 4.5
    # The box's edge is what sets it apart for someone who can't tell its
    # colour from the window's: 3 to 1, which WCAG asks of such an edge.
    assert contrast(palette.warning_edge, palette.background) >= 3
    assert contrast(palette.warning_edge, palette.warning) >= 3
    assert palette.warning != palette.background


def test_with_high_contrast_on_a_warning_is_in_windows_own_colours_too() -> None:
    chosen = {5: 0x000000, 8: 0xFFFFFF, 13: 0x1AEBFF, 14: 0x000000, 15: 0x202020, 18: 0xFFFF00}

    palette = contrast_palette(chosen.__getitem__)

    assert (palette.warning, palette.on_warning, palette.warning_edge) == (
        0x000000,
        0xFFFFFF,
        0xFFFFFF,
    )


@on_windows
@pytest.mark.parametrize("how", list(model.Administrator))
def test_on_windows_a_screen_reader_finds_the_warning_as_text_in_its_place(
    up: Callable[..., _Up], how: model.Administrator
) -> None:
    """A line like the others, after the sign-in and before the list. The
    box it stands in is drawn behind it and is nothing to be read. And the
    window is answered as it is without one."""
    window = up(_asked(administrator=how))
    texts = [text for _control, _kind, text, _stops in window.controls()]

    assert texts[:4] == [
        "AutoGPT is on this computer",
        "Sign in to connect it to your AutoGPT account.",
        model.as_administrator(how),
        "While Otto is working for you, AutoGPT can:",
    ]
    assert [(kind, stops) for _c, kind, _t, stops in window.controls()][2] == ("STATIC", False)
    window.key(_TAB)
    window.key(_ENTER)
    assert window.answered() == "Not now"
