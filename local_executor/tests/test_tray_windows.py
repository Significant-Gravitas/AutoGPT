"""The Windows tray (tray.windows) and its icons.

What decides anything there is plain data, and is tested on every OS: how
a menu's rows look, what starts at login, the icons' files. The calls
into Windows are tested on Windows, where the test jobs run them for
real: a window that takes messages and quits, the account's own Run key,
and the job that ends the daemon with the tray program."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from autogpt_local_executor import local_state, packaged, windows_jobs
from autogpt_local_executor.tray import model, windows
from autogpt_local_executor.tray.app import CantStartAtLogin
from autogpt_local_executor.tray.model import Action, Entry, Icon, View
from autogpt_local_executor.tray.windows import (
    MF_CHECKED,
    MF_GRAYED,
    MF_SEPARATOR,
    MF_STRING,
    WindowsShell,
)

ROOT = Path(__file__).resolve().parent.parent
on_windows = pytest.mark.skipif(sys.platform != "win32", reason="calls into Windows")

VIEW = View(
    Icon.CONNECTED,
    "AutoGPT\nConnected since 10:00.",
    (
        Entry("Connected since 10:00.", enabled=False),
        Entry(),
        Entry("Sign out", Action.SIGN_OUT),
        Entry("Pause", Action.PAUSE, enabled=False),
        Entry("Computer use", Action.COMPUTER_USE, checked=True),
        Entry("Start at login", Action.START_AT_LOGIN, enabled=False, checked=True),
        Entry("Quit", Action.QUIT),
    ),
)


# ── What decides, on every OS ────────────────────────────────────────────────


def test_a_menus_rows_are_greyed_and_ticked_as_the_view_says() -> None:
    assert windows.menu_rows(VIEW) == [
        # A line of text can't be chosen: it has no ID.
        (MF_STRING | MF_GRAYED, 0, "Connected since 10:00."),
        (MF_SEPARATOR, 0, ""),
        (MF_STRING, 3, "Sign out"),
        (MF_STRING | MF_GRAYED, 0, "Pause"),
        (MF_STRING | MF_CHECKED, 5, "Computer use"),
        (MF_STRING | MF_GRAYED | MF_CHECKED, 0, "Start at login"),
        (MF_STRING, 7, "Quit"),
    ]


def test_a_rows_id_is_its_entrys_place_in_the_menu() -> None:
    for _flags, chosen, label in windows.menu_rows(VIEW):
        if chosen:
            assert VIEW.menu[chosen - 1].label == label
            assert VIEW.menu[chosen - 1].action is not None


def test_a_tooltip_is_cut_to_what_the_notification_area_takes() -> None:
    long = View(Icon.PAUSED, "AutoGPT\n" + "x" * 300, ())

    assert windows.tip(VIEW) == VIEW.tooltip
    assert len(windows.tip(long)) == 127


def test_what_starts_at_login_is_the_tray_program_with_its_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tray = r"C:\Users\A Person\autogpt-shim\autogpt-tray.exe"
    monkeypatch.setattr(packaged, "tray_command", lambda: [tray])

    command = windows.login_command(["--platform-url", "https://autogpt.example.test"])

    assert command == (
        r'"C:\Users\A Person\autogpt-shim\autogpt-tray.exe" '
        "--platform-url https://autogpt.example.test"
    )
    assert "start" not in command.split(), "the tray program, not the daemon alone"


def test_a_command_too_long_for_windows_to_run_at_login_is_refused_in_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows runs a Run entry of 260 characters at most. A longer one was
    written all the same, and read back as on: start at login showed its
    tick and nothing started. It is refused before anything is written."""
    monkeypatch.setattr(sys, "platform", "win32")
    written: list[Any] = []
    registry = ModuleType("winreg")
    registry.HKEY_CURRENT_USER = 1  # type: ignore[attr-defined]
    registry.CreateKey = lambda *_key: written.append("opened")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(packaged, "tray_command", lambda: [r"C:\AutoGPT\autogpt-tray.exe"])
    config = "C:\\" + "a-long-folder-name\\" * 14 + "config.toml"
    shell = WindowsShell(["--config", config])
    assert len(windows.login_command(["--config", config])) > windows.RUN_CHARACTERS

    # Asked first, it says so and changes nothing: what it would replace
    # is then left in place.
    assert shell.why_not_at_login() == windows.RUN_TOO_LONG
    assert WindowsShell(["--config", r"C:\AutoGPT\config.toml"]).why_not_at_login() is None
    with pytest.raises(CantStartAtLogin) as refused:
        shell.set_start_at_login(True)

    assert str(refused.value) == windows.RUN_TOO_LONG and written == []


def test_what_the_tray_program_says_or_asks_comes_in_front_of_other_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dialog of the tray program's has no owner, and most come from a
    thread that isn't the window's. One that only asked for the foreground
    could open behind the browser a sign-in had just used, and the word
    that the sign-in failed was never seen."""
    shown: list[tuple[str, str, int]] = []

    class Dialogs:
        def MessageBoxW(self, _owner: Any, text: str, title: str, how: int) -> int:
            shown.append((title, text, how))
            return windows._IDYES

    monkeypatch.setattr(windows, "_libraries", lambda: (Dialogs(), None))
    shell = WindowsShell()

    shell.tell("AutoGPT", "The sign-in didn't finish.")
    assert shell.confirm("AutoGPT", "Turn computer use on?") is True

    assert [(title, text) for title, text, _how in shown] == [
        ("AutoGPT", "The sign-in didn't finish."),
        ("AutoGPT", "Turn computer use on?"),
    ]
    assert windows._MB_TOPMOST == 0x40000 and windows._MB_SETFOREGROUND == 0x10000  # winuser.h
    for _title, _text, how in shown:
        assert how & windows._MB_TOPMOST and how & windows._MB_SETFOREGROUND
    # A question's second button, No, is the one a stray Enter presses.
    assert shown[1][2] & windows._MB_DEFBUTTON2 and not shown[0][2] & windows._MB_DEFBUTTON2


class _User32:
    """Stands in for user32 where the menu is shown: it writes down the
    rows it is given, and answers with the entry a person picks."""

    def __init__(self, picks: int, during: Any = None) -> None:
        self.picks, self.during = picks, during
        self.rows: list[tuple[int, int, str]] = []
        self.menus_shown = 0
        self.messages_passed_on = 0
        # The window in front when the menu has closed: the tray's own (1,
        # as _a_click makes it) unless a click on another closed the menu.
        self.in_front = 1
        self.notified: list[int] = []
        # Whether the notification area takes an icon that is added.
        self.takes_icons = True

    def CreatePopupMenu(self) -> int:
        return 1

    def AppendMenuW(self, _menu: int, flags: int, chosen: int, label: str) -> int:
        self.rows.append((flags, chosen, label))
        return 1

    def TrackPopupMenu(self, *_how: Any) -> int:
        self.menus_shown += 1
        if self.during is not None:
            self.during()
        return self.picks

    def DefWindowProcW(self, *_message: Any) -> int:
        self.messages_passed_on += 1
        return 0

    def GetForegroundWindow(self) -> int:
        return self.in_front

    def Shell_NotifyIconW(self, what: int, _data: Any) -> int:
        self.notified.append(what)
        return int(self.takes_icons or what != windows._NIM_ADD)

    def __getattr__(self, _name: str) -> Any:
        return lambda *_arguments: 1


def _a_click(monkeypatch: pytest.MonkeyPatch, user32: _User32) -> tuple[WindowsShell, list[Action]]:
    chosen: list[Action] = []
    shell = WindowsShell()
    shell._view, shell._chosen, shell._window = VIEW, chosen.append, 1
    monkeypatch.setattr(windows, "_libraries", lambda: (user32, user32))
    return shell, chosen


@pytest.mark.parametrize("button", [windows._WM_LBUTTONUP, windows._WM_RBUTTONUP])
def test_a_click_on_the_icon_shows_the_menu_and_does_what_is_picked(
    monkeypatch: pytest.MonkeyPatch, button: int
) -> None:
    user32 = _User32(picks=3)
    shell, chosen = _a_click(monkeypatch, user32)

    assert shell._on_message(1, windows._WM_ICON, 0, button) == 0

    assert user32.rows == windows.menu_rows(VIEW)
    assert chosen == [Action.SIGN_OUT]
    assert user32.messages_passed_on == 0


def test_a_menu_closed_with_nothing_picked_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    user32 = _User32(picks=0)
    shell, chosen = _a_click(monkeypatch, user32)

    shell._on_message(1, windows._WM_ICON, 0, windows._WM_RBUTTONUP)
    # And a movement of the pointer over the icon is no click.
    shell._on_message(1, windows._WM_ICON, 0, 0x0200)

    assert chosen == [] and user32.menus_shown == 1


@pytest.mark.parametrize(
    ("picks", "in_front", "focus_returned"),
    [(0, 1, True), (0, 2, False), (3, 1, False)],
    ids=["closed with Escape", "closed by a click on another window", "an entry picked"],
)
def test_a_menu_closed_from_the_keyboard_gives_the_keyboard_back_to_the_icons(
    monkeypatch: pytest.MonkeyPatch, picks: int, in_front: int, focus_returned: bool
) -> None:
    """The menu needs the tray's hidden window in front. Left there after
    Escape, the keyboard was in a window nobody can see, and the arrow keys
    no longer went from icon to icon. A window a person clicked on keeps it."""
    user32 = _User32(picks=picks)
    user32.in_front = in_front
    shell, _chosen = _a_click(monkeypatch, user32)

    shell._on_message(1, windows._WM_ICON, 0, windows._WM_RBUTTONUP)

    assert (windows._NIM_SETFOCUS in user32.notified) is focus_returned


def test_a_click_while_the_menu_is_open_opens_no_second_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user32 = _User32(picks=7)
    shell, chosen = _a_click(monkeypatch, user32)
    user32.during = lambda: shell._on_message(1, windows._WM_ICON, 0, windows._WM_LBUTTONUP)

    shell._on_message(1, windows._WM_ICON, 0, windows._WM_RBUTTONUP)

    assert user32.menus_shown == 1 and chosen == [Action.QUIT]
    # The next click opens it again.
    user32.during = None
    shell._on_message(1, windows._WM_ICON, 0, windows._WM_RBUTTONUP)
    assert user32.menus_shown == 2


def test_what_is_picked_is_the_entry_the_menu_showed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The state can move while a menu is open. The entry picked is the one
    that was drawn, not whatever has its place by then."""
    user32 = _User32(picks=3)
    shell, chosen = _a_click(monkeypatch, user32)
    moved = View(VIEW.icon, VIEW.tooltip, (*VIEW.menu[:2], Entry("Sign in…", Action.SIGN_IN)))
    user32.during = lambda: setattr(shell, "_view", moved)

    shell._on_message(1, windows._WM_ICON, 0, windows._WM_RBUTTONUP)

    assert chosen == [Action.SIGN_OUT]


def test_an_icon_that_a_new_taskbar_didnt_take_is_put_back_at_the_next_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explorer restarted, and the new taskbar didn't take the icon at
    once. The program had shown it and shows it again only when what it
    says has changed: the icon, and the menu with it, stayed away until the
    connection's state moved. The tray's own timer puts it back."""
    user32 = _User32(picks=0)
    shell, _chosen = _a_click(monkeypatch, user32)
    shell._taskbar_created, shell._added = 0xC0DE, True
    ticks: list[int] = []
    shell._tick = lambda: ticks.append(1)

    user32.takes_icons = False
    shell._on_message(1, shell._taskbar_created, 0, 0)
    shell._on_message(1, windows._WM_TIMER, 0, 0)
    assert not shell._added and user32.notified.count(windows._NIM_ADD) == 2

    user32.takes_icons = True
    shell._on_message(1, windows._WM_TIMER, 0, 0)
    assert shell._added and user32.notified.count(windows._NIM_ADD) == 3

    # Back, and left alone: the program's own ticks went on all the while.
    shell._on_message(1, windows._WM_TIMER, 0, 0)
    assert user32.notified.count(windows._NIM_ADD) == 3 and len(ticks) == 3


def test_other_messages_are_windows_own_to_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    user32 = _User32(picks=0)
    shell, _chosen = _a_click(monkeypatch, user32)

    shell._on_message(1, 0x0081, 0, 0)

    assert user32.messages_passed_on == 1 and user32.menus_shown == 0


def _icon_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "make_tray_icons", ROOT / "scripts" / "make_tray_icons.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("icon", list(Icon))
def test_each_icon_is_the_file_its_script_draws(icon: Icon) -> None:
    """The files are committed, with the script that made them: a picture
    changed in one and not the other fails here."""
    file = windows.ICONS / f"{icon.value}.ico"

    assert file.read_bytes() == _icon_script().ico(icon.value)


@pytest.mark.parametrize("icon", list(Icon))
def test_each_icon_holds_the_five_sizes_windows_asks_for(icon: Icon) -> None:
    data = (windows.ICONS / f"{icon.value}.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data)
    sizes = []
    for index in range(count):
        width, height, _colours, _reserved, _planes, bits, length, offset = struct.unpack_from(
            "<BBBBHHII", data, 6 + 16 * index
        )
        assert width == height and bits == 32
        # Each picture is where the directory says, with its mask.
        header_size, bitmap_width, bitmap_height = struct.unpack_from("<Iii", data, offset)
        assert (header_size, bitmap_width, bitmap_height) == (40, width, 2 * height)
        assert length == 40 + width * height * 4 + height * ((width + 31) // 32 * 4)
        sizes.append(width)

    assert (reserved, kind) == (0, 1)
    assert sizes == [16, 20, 24, 32, 48]


def test_the_four_icons_differ_and_the_one_to_notice_is_the_largest() -> None:
    script = _icon_script()
    drawn = {icon: script.pixels(icon.value, 16) for icon in Icon}

    assert len({tuple(pixels) for pixels in drawn.values()}) == len(Icon)
    filled = {icon: sum(pixel[3] for pixel in pixels) for icon, pixels in drawn.items()}
    assert max(filled, key=lambda icon: filled[icon]) is Icon.IN_USE
    # Each differs by shape too, with no colour to go by: by which of its
    # pixels are clear, white or dark.
    shapes = {
        tuple((pixel[3] == 0, min(pixel[:3]) > 200, max(pixel[:3]) < 60) for pixel in pixels)
        for pixels in drawn.values()
    }
    assert len(shapes) == len(Icon)


def test_the_package_ships_the_icons() -> None:
    """The wheel and the standalone build take every file under the package."""
    assert sorted(file.name for file in windows.ICONS.iterdir()) == sorted(
        f"{icon.value}.ico" for icon in Icon
    )


# ── The calls, on Windows ────────────────────────────────────────────────────


@on_windows
def test_the_window_takes_its_messages_and_quits() -> None:
    shell = WindowsShell()
    ticks: list[bool] = []

    def tick() -> None:
        # Whether the notification area took the icon depends on the
        # machine having a taskbar; that it answered at all is the test.
        ticks.append(shell.show(VIEW))
        if len(ticks) == 2:
            shell.quit()

    # Should the timer never come, the test fails and doesn't hang.
    gives_up = threading.Timer(60, shell.quit)
    gives_up.start()
    try:
        shell.run(tick, lambda _action: None)
    finally:
        gives_up.cancel()

    assert len(ticks) == 2
    assert all(isinstance(shown, bool) for shown in ticks)
    assert shell._icons[Icon.CONNECTED], "the icon's file was loaded"
    assert not shell._added, "the icon was taken away as the window closed"


@on_windows
def test_start_at_login_is_the_accounts_own_run_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real key, under a name of this test's own, taken away again."""
    import os
    import winreg

    monkeypatch.setattr(windows, "RUN_NAME", f"AutoGPT-test-{os.getpid()}")
    shell = WindowsShell(["--platform-url", "https://autogpt.example.test"])
    try:
        assert shell.start_at_login() is False

        shell.set_start_at_login(True)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, windows.RUN_KEY) as key:
            value, kind = winreg.QueryValueEx(key, windows.RUN_NAME)
        assert kind == winreg.REG_SZ
        assert value == windows.login_command(["--platform-url", "https://autogpt.example.test"])
        assert shell.start_at_login() is True
        # An entry for another platform's tray program is not this one's.
        assert WindowsShell([]).start_at_login() is False
    finally:
        shell.set_start_at_login(False)

    assert shell.start_at_login() is False
    # Turning off what is off is no error.
    shell.set_start_at_login(False)


@on_windows
def test_what_the_tray_program_owns_ends_with_it() -> None:
    """A process stands in for the tray program: it starts another, has
    Windows tie that one to itself, and exits without stopping it."""
    owner = (
        "import subprocess, sys\n"
        "from autogpt_local_executor import windows_jobs\n"
        "nothing = subprocess.DEVNULL\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(600)'],\n"
        "    stdin=nothing, stdout=nothing, stderr=nothing,\n"
        ")\n"
        "windows_jobs.end_with_this_process(child.pid)\n"
        "print(child.pid, flush=True)\n"
    )
    ran = subprocess.run(
        [sys.executable, "-c", owner], capture_output=True, text=True, timeout=120, check=True
    )
    owned = int(ran.stdout)

    give_up = time.monotonic() + 60
    try:
        while local_state.process_runs(owned):
            assert time.monotonic() < give_up, "the owned process outlived its owner"
            time.sleep(0.05)
    finally:
        if local_state.process_runs(owned):
            subprocess.run(["taskkill", "/PID", str(owned), "/F"], capture_output=True, check=False)
    assert callable(windows_jobs.end_with_this_process)


# A daemon's stand-in: once it is told to, it starts a program that goes on
# running, with the flags it is given, says which, and ends.
_DAEMON = (
    "import subprocess, sys\n"
    "nothing = subprocess.DEVNULL\n"
    "sys.stdin.readline()\n"
    "try:\n"
    "    started = subprocess.Popen(\n"
    "        [sys.executable, '-c', 'import time; time.sleep(600)'],\n"
    "        stdin=nothing, stdout=nothing, stderr=nothing, creationflags=int(sys.argv[1]),\n"
    "    )\n"
    "    print(started.pid, flush=True)\n"
    "except OSError as exc:\n"
    "    print('not started:', exc, flush=True)\n"
)
# And the tray program's: it starts that daemon, has Windows tie it to
# itself, and only then lets it start anything. Once the daemon has ended it
# ends too: in order (having said that what is left may run on), or just so.
_TRAY = (
    "import subprocess, sys\n"
    "from autogpt_local_executor import windows_jobs\n"
    "daemon = subprocess.Popen(\n"
    "    [sys.executable, '-c', sys.argv[1], sys.argv[2]],\n"
    "    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,\n"
    ")\n"
    "windows_jobs.end_with_this_process(daemon.pid)\n"
    "daemon.stdin.write('now\\n')\n"
    "daemon.stdin.flush()\n"
    "started = daemon.stdout.readline()\n"
    "daemon.wait()\n"
    "if sys.argv[3] == 'in order':\n"
    "    windows_jobs.let_what_is_left_run(daemon.pid)\n"
    "print(started, flush=True)\n"
)
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def _started_under_a_tray_program(ends: str, flags: int = 0) -> int:
    """The process number of what a daemon started and left running, under
    a tray program that has ended by the time this returns."""
    ran = subprocess.run(
        [sys.executable, "-c", _TRAY, _DAEMON, str(flags), ends],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    said = ran.stdout.strip()
    assert said.isdigit(), said
    return int(said)


def _has_ended(pid: int) -> None:
    give_up = time.monotonic() + 60
    try:
        while local_state.process_runs(pid):
            assert time.monotonic() < give_up, "it outlived the tray program"
            time.sleep(0.05)
    finally:
        _end(pid)


def _runs_on(pid: int) -> None:
    """Still there some seconds after the tray program ended: Windows ends
    a job's processes within a moment of the job's close."""
    try:
        give_up = time.monotonic() + 3
        while time.monotonic() < give_up:
            assert local_state.process_runs(pid), "it ended with the tray program"
            time.sleep(0.05)
    finally:
        _end(pid)


def _end(pid: int) -> None:
    if local_state.process_runs(pid):
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, check=False)


@on_windows
def test_what_the_owned_one_started_ends_with_the_tray_program_too() -> None:
    """Also once the owned one has ended itself: what it left is nobody's."""
    _has_ended(_started_under_a_tray_program("just so"))


@on_windows
def test_what_is_left_runs_on_after_a_tray_program_that_ended_in_order() -> None:
    """An app that computer use opened for a person was the daemon's
    driver's child, in the tray program's job with all the daemon started,
    and Quit, or an update of the tray program, closed it."""
    _runs_on(_started_under_a_tray_program("in order"))


@on_windows
def test_a_program_that_asks_to_leave_the_tray_programs_job_is_started_and_leaves() -> None:
    """Windows starts no program that asks for CREATE_BREAKAWAY_FROM_JOB
    from a job that doesn't allow it. A command's job allows it, and so
    does this one, which holds what the daemon started outside any
    command's."""
    _runs_on(_started_under_a_tray_program("just so", _CREATE_BREAKAWAY_FROM_JOB))


class _Kernel32:
    """Stands in for kernel32's job calls, and keeps what was asked."""

    def __init__(self) -> None:
        self.jobs = 70
        self.limits: list[tuple[int, int]] = []
        self.held: list[tuple[int, int]] = []
        self.done: list[tuple[str, int]] = []
        self.refuses: set[str] = set()

    def CreateJobObjectW(self, _attributes: Any, _name: Any) -> int:
        self.jobs += 1
        return self.jobs

    def SetInformationJobObject(self, job: int, _kind: int, limits: Any, _size: int) -> int:
        if "limit" in self.refuses:
            return 0
        self.limits.append((job, limits._obj.BasicLimitInformation.LimitFlags))
        return 1

    def OpenProcess(self, _access: int, _inherit: bool, pid: int) -> int:
        return 1000 + pid

    def AssignProcessToJobObject(self, job: int, process: int) -> int:
        self.held.append((job, process))
        return 1

    def TerminateJobObject(self, job: int, _code: int) -> int:
        self.done.append(("ended", job))
        return 1

    def CloseHandle(self, handle: int) -> int:
        self.done.append(("closed", handle))
        return 1


@pytest.fixture
def kernel32(monkeypatch: pytest.MonkeyPatch) -> _Kernel32:
    stand_in = _Kernel32()
    monkeypatch.setattr(windows_jobs, "_kernel32", lambda: stand_in)
    monkeypatch.setattr(windows_jobs, "_last_error", lambda: OSError(5, "Access is denied"))
    monkeypatch.setattr(windows_jobs, "_ends_with_this_process", {})
    return stand_in


ENDS_WITH_IT, MAY_BE_LEFT = 0x2000, 0x800  # winnt.h


def test_each_process_the_tray_program_owns_has_a_job_of_its_own(kernel32: _Kernel32) -> None:
    """One job for all of them was settled once, at the tray program's
    end, for every daemon it had kept by then."""
    assert (
        windows_jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        windows_jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK,
    ) == (ENDS_WITH_IT, MAY_BE_LEFT)

    windows_jobs.end_with_this_process(4)
    windows_jobs.end_with_this_process(5)

    # Each ends what it holds with this process, and lets a program leave
    # that asks to.
    assert kernel32.limits == [(71, ENDS_WITH_IT | MAY_BE_LEFT), (72, ENDS_WITH_IT | MAY_BE_LEFT)]
    assert kernel32.held == [(71, 1004), (72, 1005)]
    # Neither job is closed: closing one ends what it holds.
    assert [done for done in kernel32.done if done[1] in (71, 72)] == []


def test_what_one_process_left_is_let_go_without_the_others(kernel32: _Kernel32) -> None:
    windows_jobs.end_with_this_process(4)
    windows_jobs.end_with_this_process(5)

    windows_jobs.let_what_is_left_run(4)

    # The limit comes off before the job is closed: closed with it, the
    # job would end what it holds.
    assert kernel32.limits[-1] == (71, MAY_BE_LEFT)
    assert [done for done in kernel32.done if done[1] in (71, 72)] == [("closed", 71)]
    # Once, and with no job there is nothing to do.
    windows_jobs.let_what_is_left_run(4)
    windows_jobs.let_what_is_left_run(99)
    assert len(kernel32.limits) == 3


def test_a_job_whose_limit_cant_be_taken_off_is_kept_and_not_closed(kernel32: _Kernel32) -> None:
    """Closed with the limit on it, it would end what it was to let go."""
    windows_jobs.end_with_this_process(4)
    kernel32.refuses.add("limit")

    with pytest.raises(OSError, match="Access is denied"):
        windows_jobs.let_what_is_left_run(4)

    assert ("closed", 71) not in kernel32.done
    # Still there for another try, or for this process's end.
    kernel32.refuses.clear()
    windows_jobs.let_what_is_left_run(4)
    assert ("closed", 71) in kernel32.done


def test_a_process_that_cant_be_put_in_its_job_leaves_no_job_behind(kernel32: _Kernel32) -> None:
    kernel32.refuses.add("limit")

    with pytest.raises(OSError, match="Access is denied"):
        windows_jobs.end_with_this_process(4)

    assert kernel32.done == [("closed", 71)] and kernel32.held == []
    kernel32.refuses.clear()
    windows_jobs.let_what_is_left_run(4)
    assert kernel32.done == [("closed", 71)]


def test_a_commands_job_ends_what_it_holds_with_the_shim_until_the_command_is_done(
    kernel32: _Kernel32, caplog: pytest.LogCaptureFixture
) -> None:
    """A shim that crashed, or was ended from outside, left its commands
    running, with nothing to show or stop them: the job was closed with
    the shim's last handle to it, and held nothing to that. It does while
    the command runs. Done in order, the command is let go of as before:
    what it started to outlive it keeps running."""
    job = windows_jobs._job_holding(kernel32, 9)

    assert kernel32.limits == [(71, ENDS_WITH_IT | MAY_BE_LEFT)]
    assert kernel32.held == [(71, 1009)]

    job.close()

    # The limit comes off, and only then is the job closed.
    assert kernel32.limits[-1] == (71, MAY_BE_LEFT)
    assert kernel32.done[-1] == ("closed", 71)
    job.close()
    assert kernel32.done.count(("closed", 71)) == 1

    # Where it can't be taken off, the job is closed all the same, and said.
    kernel32.refuses.clear()
    other = windows_jobs._job_holding(kernel32, 10)
    kernel32.refuses.add("limit")
    with caplog.at_level("WARNING", logger=windows_jobs.logger.name):
        other.close()
    assert kernel32.done[-1] == ("closed", 72)
    assert "ends with its job" in caplog.text


def test_the_windows_tray_does_these_through_the_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    done: list[str] = []
    for name in ("end_with_this_process", "let_what_is_left_run"):
        monkeypatch.setattr(windows_jobs, name, lambda pid, name=name: done.append(f"{name} {pid}"))
    shell = WindowsShell([])

    shell.own(7)
    shell.leave_running(7)

    assert done == ["end_with_this_process 7", "let_what_is_left_run 7"]


# ── A question with buttons of its own ───────────────────────────────────────


def _first() -> Any:
    """The first start's question, which comes in parts."""
    from autogpt_local_executor.tray import model

    return model.welcome(signed_in=False, starts_at_login=True)


def _asked() -> Any:
    """A question with buttons of its own and no parts: asked in a dialog
    that Windows draws."""
    return dataclasses.replace(_first(), window=None)


@pytest.mark.parametrize(("chosen", "answer"), [(100, "Sign in"), (101, "Not now"), (None, None)])
def test_a_question_in_parts_is_asked_in_the_apps_own_window(
    monkeypatch: pytest.MonkeyPatch, chosen: int | None, answer: str | None
) -> None:
    """The first start's: in the window of the app's own, with the app's
    icon, and in no dialog of Windows' as well."""
    shown: list[tuple[Any, list[int], Path]] = []

    def show(asked: Any, numbers: Any, *, icon: Path) -> int | None:
        shown.append((asked, list(numbers), icon))
        return chosen

    shell = WindowsShell()
    monkeypatch.setattr(windows.first_window, "show", show)
    monkeypatch.setattr(shell, "_task_dialog", lambda asked: pytest.fail("a second dialog"))

    assert shell.ask(_first()) == answer
    assert shown == [(_first(), [100, 101], windows.APP_ICON)]
    assert windows.APP_ICON.is_file()


@pytest.mark.parametrize(
    "why",
    [OSError("no window"), windows.first_window.NoRoom("no room on this screen")],
    ids=["could not be made", "no room on the screen"],
)
def test_where_the_apps_own_window_cant_be_made_the_question_is_still_asked(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, why: Exception
) -> None:
    """In a dialog that Windows draws, with the same words: a first start
    that showed nothing would offer the sign-in to nobody. So too where
    the screen has no room for the window, however it is laid out:
    Windows' own dialog sizes itself."""

    def fails(asked: Any, numbers: Any, *, icon: Path) -> int | None:
        raise why

    shell = WindowsShell()
    asked_plainly: list[Any] = []
    monkeypatch.setattr(windows.first_window, "show", fails)
    monkeypatch.setattr(shell, "_task_dialog", lambda asked: asked_plainly.append(asked) or 101)

    with caplog.at_level("WARNING", logger="autogpt_local_executor.tray.windows"):
        assert shell.ask(_first()) == "Not now"

    assert asked_plainly == [_first()]
    assert "Asked in a dialog of Windows' own" in caplog.text


def test_a_task_dialogs_description_is_the_size_windows_goes_by() -> None:
    """Windows reads the structure by the size it gives for itself, and
    its header packs it to one byte: laid out as ctypes would by default,
    it is larger, and every field after the first is read from the wrong
    place."""
    import ctypes

    pointer = ctypes.sizeof(ctypes.c_void_p)
    assert ctypes.sizeof(windows._TaskDialogButton) == 4 + pointer
    # Eight 4-byte numbers and sixteen pointers, with no gaps between.
    assert ctypes.sizeof(windows._TaskDialogConfig) == 8 * 4 + 16 * pointer
    if pointer == 8:
        assert ctypes.sizeof(windows._TaskDialogConfig) == 160


def test_a_dialogs_buttons_are_numbered_above_windows_own() -> None:
    """A dialog closed by its corner, or by Esc, answers with Cancel's
    number: 2. No button of the dialog's own may have it."""
    assert windows.button_ids(_asked()) == [100, 101]
    assert windows.FIRST_BUTTON_ID > 9


@pytest.mark.parametrize(("chosen", "answer"), [(100, "Sign in"), (101, "Not now"), (2, None)])
def test_the_answer_is_the_button_that_was_chosen(
    monkeypatch: pytest.MonkeyPatch, chosen: int, answer: str | None
) -> None:
    shell = WindowsShell()
    monkeypatch.setattr(shell, "_task_dialog", lambda asked: chosen)

    assert shell.ask(_asked()) == answer


@pytest.mark.parametrize(
    "failure", [OSError("no comctl32 v6"), AttributeError("TaskDialogIndirect"), TypeError("x")]
)
def test_where_windows_has_no_task_dialog_the_question_is_still_asked(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """In a plain message box: a first start that showed nothing would
    leave a person with an icon Windows keeps out of sight."""
    shell = WindowsShell()

    def fails(asked: Any) -> int:
        raise failure

    asked_plainly: list[Any] = []
    monkeypatch.setattr(shell, "_task_dialog", fails)
    monkeypatch.setattr(
        shell, "_plain_dialog", lambda asked: asked_plainly.append(asked) or "Not now"
    )

    assert shell.ask(_asked()) == "Not now"
    assert asked_plainly == [_asked()]


def test_the_plain_dialog_says_which_button_is_which(monkeypatch: pytest.MonkeyPatch) -> None:
    class User32:
        def __init__(self) -> None:
            self.shown: list[tuple[str, str, int]] = []
            self.pressed = 6  # Yes

        def MessageBoxW(self, _window: Any, text: str, title: str, how: int) -> int:  # noqa: N802
            self.shown.append((title, text, how))
            return self.pressed

    user32 = User32()
    monkeypatch.setattr(windows, "_libraries", lambda: (user32, None))
    shell = WindowsShell()

    assert shell._plain_dialog(_asked()) == "Sign in"
    user32.pressed = 7  # No
    assert shell._plain_dialog(_asked()) == "Not now"

    title, text, how = user32.shown[0]
    assert title == "AutoGPT" and text.startswith("AutoGPT is on this computer\n\n")
    assert text.endswith("Yes: Sign in. No: Not now.")
    assert how & 0x4, "Yes and No"
    assert how & windows._MB_TOPMOST and how & windows._MB_SETFOREGROUND, "in front of the rest"


@pytest.mark.parametrize("buttons", [("Sign in", "Not now"), ("OK",)])
def test_a_message_box_windows_could_not_show_is_no_button_chosen(
    monkeypatch: pytest.MonkeyPatch, buttons: tuple[str, ...]
) -> None:
    """Windows answers 0 where it showed none. Taken for the second
    button, a first start's dialog that never opened passed for one that
    was read and closed, and nothing was written of it."""

    class User32:
        def MessageBoxW(self, _window: Any, _text: str, _title: str, _how: int) -> int:  # noqa: N802
            return 0

    monkeypatch.setattr(windows, "_libraries", lambda: (User32(), None))
    asked = dataclasses.replace(_asked(), buttons=buttons)

    with pytest.raises(OSError, match="showed no message box"):
        WindowsShell()._plain_dialog(asked)


def test_the_task_dialogs_call_is_described_as_it_is_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ctypes refuses a call that is given more arguments than it was told
    of, before Windows sees it: the four the call takes are the four it is
    described with. With a stand-in for the library, on any OS."""
    import ctypes
    from types import SimpleNamespace

    class Show:
        argtypes: Any = None
        restype: Any = None

        def __call__(self, *given: Any) -> int:
            assert len(given) == len(self.argtypes) == 4
            config = given[0]._obj
            assert config.cbSize == ctypes.sizeof(config) and config.cButtons == 2
            assert (config.pszWindowTitle, config.pszMainInstruction) == (
                "AutoGPT",
                "AutoGPT is on this computer",
            )
            assert [config.pButtons[place].pszButtonText for place in range(2)] == [
                "Sign in",
                "Not now",
            ]
            # Windows tells the dialog's callback when its window is made,
            # and of much else, which changes nothing.
            assert config.pfCallback, "the dialog is given no callback"
            told = ctypes.cast(config.pfCallback, in_front_kind)
            assert told(7, windows._TDN_CREATED + 3, 0, 0, 0) == 0 and put_in_front == []
            assert told(7, windows._TDN_CREATED, 0, 0, 0) == 0
            given[1]._obj.value = 101
            return 0

    put_in_front: list[tuple[Any, ...]] = []

    class User32:
        def SetWindowPos(self, *given: Any) -> int:  # noqa: N802
            put_in_front.append(("placed", *given))
            return 1

        def SetForegroundWindow(self, window: Any) -> int:  # noqa: N802
            put_in_front.append(("to the front", window))
            return 1

    in_front_kind = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_size_t,
        ctypes.c_ssize_t,
        ctypes.c_ssize_t,
    )
    monkeypatch.setattr(windows, "_libraries", lambda: (User32(), None))
    show = Show()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        ctypes,
        "WinDLL",
        lambda name, **_options: SimpleNamespace(TaskDialogIndirect=show),
        raising=False,
    )

    assert WindowsShell()._task_dialog(_asked()) == 101
    assert show.restype is ctypes.c_long
    # Above the other windows, where it is, at the size it has; and in front.
    assert put_in_front == [("placed", 7, -1, 0, 0, 0, 0, 0x1 | 0x2), ("to the front", 7)]


def _dialog_of_this_process(title: str) -> int | None:
    """The dialog titled `title` that this process is showing, if it is.
    Asked of Windows by its title alone, any program's dialog of that name
    was found: on a desktop where the app itself runs, the test pressed a
    button of the app's dialog, and waited for its own until its time ran
    out."""
    import ctypes

    user32 = ctypes.WinDLL("user32")
    found: list[int] = []

    def look(window: int, _unused: int) -> bool:
        owner = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(ctypes.c_void_p(window), ctypes.byref(owner))
        kind, text = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(ctypes.c_void_p(window), kind, 256)
        user32.GetWindowTextW(ctypes.c_void_p(window), text, 256)
        if (int(owner.value), kind.value, text.value) == (os.getpid(), "#32770", title):
            found.append(window)
        return True

    each = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)  # type: ignore[attr-defined]
    user32.EnumWindows(each(look), None)
    return found[0] if found else None


@on_windows
def test_the_task_dialog_is_called_with_the_arguments_it_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real dialog, shown and answered: the call's four arguments as
    ctypes is told of them (a call given one too many is refused before
    Windows sees it), and the structure as Windows reads it. A window
    nobody answers would hold the test, so the second button is pressed
    from this thread as soon as the dialog is up, and the plain dialog,
    which is what a refused call falls back to, is not shown at all."""
    import ctypes

    shell = WindowsShell()
    monkeypatch.setattr(shell, "_plain_dialog", lambda asked: "asked in a plain dialog")
    asked = _asked()
    answer: list[Any] = []
    thread = threading.Thread(target=lambda: answer.append(shell.ask(asked)), daemon=True)
    thread.start()
    user32 = ctypes.WinDLL("user32")
    give_up = time.monotonic() + 60
    # Pressed until the dialog has closed: a press that arrives while the
    # dialog is still being put together is not taken.
    user32.GetWindowLongW.argtypes = [ctypes.c_void_p, ctypes.c_int]
    topmost: list[bool] = []
    while thread.is_alive() and time.monotonic() < give_up:
        window = _dialog_of_this_process(asked.title)
        if window is not None:
            # GWL_EXSTYLE, and WS_EX_TOPMOST in it: above the other windows.
            topmost.append(bool(user32.GetWindowLongW(ctypes.c_void_p(window), -20) & 0x8))
            # TDM_CLICK_BUTTON, with the second button's number.
            user32.PostMessageW(ctypes.c_void_p(window), 0x0400 + 102, 101, 0)
        thread.join(0.2)

    assert not thread.is_alive()
    assert answer == ["Not now"]
    assert topmost and all(topmost), "the dialog was not above the other windows"


# ── Which programs run from the app's folder ─────────────────────────────────

_APP = r"C:\Users\Ada\AppData\Local\AutoGPTLocalPC"


@pytest.mark.parametrize(
    ("program", "from_the_folder"),
    [
        (_APP + r"\current\autogpt-shim.exe", True),
        (_APP + r"\current\_internal\cua_driver\bin\cua-driver.exe", True),
        (_APP + r"\Update.exe", True),
        (_APP.upper() + r"\CURRENT\AUTOGPT-TRAY.EXE", True),
        (_APP.replace("\\", "/") + "/current/autogpt-shim.exe", True),
        # A folder whose name only begins the same.
        (_APP + r"-other\current\autogpt-shim.exe", False),
        (_APP + "2" + r"\autogpt-shim.exe", False),
        # The download unpacked elsewhere, and a pipx install.
        (r"C:\Users\Ada\AppData\Local\autogpt-local-executor\autogpt-shim\autogpt-shim.exe", False),
        (r"C:\Users\Ada\.local\bin\autogpt-shim.exe", False),
        (_APP, False),
        ("", False),
    ],
)
def test_a_program_is_the_apps_when_its_file_is_in_the_apps_folder(
    program: str, from_the_folder: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ntpath

    monkeypatch.setattr(windows.os.path, "normcase", ntpath.normcase)
    monkeypatch.setattr(windows.os, "sep", "\\")

    assert windows.runs_from(program, _APP) is from_the_folder
    assert windows.runs_from(program, _APP + "\\") is from_the_folder


@pytest.mark.skipif(sys.platform == "win32", reason="the list of processes is Windows'")
def test_off_windows_no_program_is_listed() -> None:
    assert windows.programs_running_from("/", but=0) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' list of processes")
def test_the_programs_running_from_a_folder_are_listed_but_for_the_one_left_out() -> None:
    """This test's own process, by the file Windows says it runs."""
    import ctypes
    import os

    name = ctypes.create_unicode_buffer(32768)
    ctypes.WinDLL("kernel32").GetModuleFileNameW(None, name, len(name))
    # As Windows itself names the file: in full, whatever it was started as.
    folder = os.path.dirname(os.path.realpath(name.value))
    this = f"(process {os.getpid()})"

    def lists_this(programs: list[str]) -> bool:
        return any(program.endswith(this) for program in programs)

    listed = windows.programs_running_from(folder, but=0)
    assert lists_this(listed), (folder, listed)
    assert all(program.lower().startswith("python") for program in listed if program.endswith(this))
    assert not lists_this(windows.programs_running_from(folder, but=os.getpid()))
    elsewhere = os.path.join(folder, "no-such-folder")
    assert not lists_this(windows.programs_running_from(elsewhere, but=0))
    assert listed == sorted(listed)


# ── Run as an administrator ──────────────────────────────────────────────────


PERSON, OTHER = "DESKTOP\\person", "DESKTOP\\administrator"


@pytest.mark.parametrize(
    ("elevated", "kind", "signed_in", "how"),
    [
        # An account that is no administrator, and an administrator's
        # program started as any program is.
        (False, 1, PERSON, None),
        (False, 3, PERSON, None),
        # Started as an administrator, by an account that has both ways:
        # the one that is signed in to Windows.
        (True, 2, PERSON, model.Administrator.THIS_START),
        (True, 2, "desktop\\Person", model.Administrator.THIS_START),
        # And with another account's name and password, at a desktop that
        # is not that account's, or is nobody's.
        (True, 2, OTHER, model.Administrator.AS_ANOTHER_ACCOUNT),
        (True, 2, "\\", model.Administrator.AS_ANOTHER_ACCOUNT),
        # An account with one way only, which is an administrator's.
        (True, 1, PERSON, model.Administrator.ALWAYS),
        (True, 1, OTHER, model.Administrator.ALWAYS),
    ],
)
def test_what_windows_says_of_a_process_is_how_it_runs(
    elevated: bool, kind: int, signed_in: str, how: Any
) -> None:
    own = windows.same_account(PERSON, signed_in)

    assert windows.administrator_from(elevated, kind, own) is how
    assert windows.administrator(lambda: (elevated, kind), lambda: (PERSON, signed_in)) is how


def test_whose_the_desktop_is_is_asked_only_of_a_start_made_as_an_administrator() -> None:
    """The one case it decides anything for."""

    def never() -> tuple[str, str]:
        raise AssertionError("asked")

    assert windows.administrator(lambda: (False, 3), never) is None
    assert windows.administrator(lambda: (True, 1), never) is model.Administrator.ALWAYS


def test_where_windows_wont_say_whose_the_desktop_is_the_account_is_not_taken_for_the_persons(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The warning is still true and is still said. How to run the app as
    oneself is not: it is true only of the person's own account."""

    def no_answer() -> tuple[str, str]:
        raise OSError("no answer")

    with caplog.at_level("WARNING", logger="autogpt_local_executor.tray.windows"):
        how = windows.administrator(lambda: (True, 2), no_answer)

    assert how is model.Administrator.AS_ANOTHER_ACCOUNT
    assert "could not be asked (no answer)" in caplog.text


def test_where_windows_cant_be_asked_nothing_is_warned_of(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Said in the log: a warning of something that is not known would be
    one more thing on the screen that is not true."""

    def no_answer() -> tuple[bool, int]:
        raise OSError("no answer")

    with caplog.at_level("WARNING", logger="autogpt_local_executor.tray.windows"):
        assert windows.administrator(no_answer) is None

    assert "could not be asked (no answer)" in caplog.text


@pytest.mark.skipif(sys.platform == "win32", reason="Windows says")
def test_off_windows_nothing_runs_as_an_administrator() -> None:
    assert windows.administrator() is None
    with pytest.raises(OSError, match="Windows only"):
        windows._what_it_runs_with()
    with pytest.raises(OSError, match="Windows only"):
        windows._accounts()


@on_windows
def test_on_windows_how_the_process_runs_is_windows_own_word() -> None:
    """Held to another answer of Windows' for the same thing: whether the
    administrators' group is on for this process."""
    import ctypes

    is_one = bool(ctypes.WinDLL("shell32").IsUserAnAdmin())  # type: ignore[attr-defined]

    assert (windows.administrator() is not None) is is_one
    elevated, kind = windows._what_it_runs_with()
    assert elevated is is_one and kind in (1, 2, 3)
    # The account it runs as, by the name the account's own programs are
    # given for it; and whoever is signed in to the desktop, if anyone.
    runs_as, signed_in = windows._accounts()
    assert runs_as.rpartition("\\")[2].casefold() == os.environ["USERNAME"].casefold()
    assert "\\" in signed_in
