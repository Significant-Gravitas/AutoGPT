"""When a Mac's window for what macOS has to allow is up, what it holds
and what its buttons do (tray/walk.py), and how the app's first window
goes on to it (tray/app.py).

macOS is a stand-in here: what it allows is what a test says, each look
at it is counted, and a look that would have had macOS put its question up
unasked is caught. tests/test_macos_grants.py has the looks themselves,
and tests/test_tray_macos.py how the window is drawn.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import local_state, macos_grants
from autogpt_local_executor.local_state import CONNECTED, CONNECTING, STOPPED, State
from autogpt_local_executor.tray import app, model, step, walk
from autogpt_local_executor.tray.model import Asked, Doing, Facts, Manner
from autogpt_local_executor.tray.step import Need
from autogpt_local_executor.tray.walk import Shown, Walk
from tests.test_tray_app import (
    _daemon_says,
    _Desk,
    _first_start,
    _Shell,
    _the_stand_ins_run,
    _until,
)

NOW = 1_700_000_000.0
PICTURE = b"\x89PNG\r\n\x1a\n" + b"what the screen showed"


class _Macos:
    """What macOS allows this app, and what it was asked."""

    def __init__(self) -> None:
        self.control = self.see = False
        # None for what macOS has not been asked yet: a look at it is
        # what has macOS put its question up.
        self.folders: bool | None = None
        self.scripts: bool | None = None
        # What a person answers macOS's question with: None for nobody.
        self.answers: dict[str, bool | None] = {"folders": True, "scripts": True}
        # Whether computer use's driver can do what macOS allows.
        self.driver_works = True
        self.version = (26, 6)
        # Whether a look can be made at all.
        self.can_look = True
        # Whether the look that proves, through the driver, comes back.
        self.can_prove = True
        # Whether System Events runs. Only then does macOS say anything of
        # scripts with nobody asked, and a script that asks it starts it.
        self.events_run = False
        # This program, as macOS tells programs apart.
        self.program = "this build"
        # What macOS has answered for since the app last started: of the
        # folders, only that may a look nobody pressed for look at.
        self.answered_this_run: set[str] = set()
        self.looks: list[tuple[str, tuple[str, ...]]] = []
        self.opened: list[str] = []
        self.drivers: list[str | None] = []

    def look(
        self, what: str, also: Sequence[str] = (), driver: str | None = None
    ) -> macos_grants.Looked | None:
        self.looks.append((what, tuple(also)))
        self.drivers.append(driver)
        if not self.can_look:
            return None
        if what == macos_grants.PROVE and not self.can_prove:
            return None
        if what == macos_grants.PROVE:
            took = self.see and self.driver_works
            return macos_grants.Looked(
                accessibility=self.control,
                screen_recording=self.see,
                read_a_window=(self.control and self.driver_works) if self.control else None,
                took_a_picture=took if self.see else None,
                picture=PICTURE if took else None,
            )
        if what == macos_grants.ASK_CONTROL:
            return macos_grants.Looked(accessibility=self.control)
        if what == macos_grants.ASK_SEE:
            return macos_grants.Looked(screen_recording=self.see)
        if what == macos_grants.ASK_FOLDERS:
            return macos_grants.Looked(folders=self._asked("folders"))
        if what == macos_grants.ASK_SCRIPTS:
            self.events_run = True
            return macos_grants.Looked(scripts=self._asked("scripts"))
        assert what == macos_grants.GRANTS
        # A look nobody pressed for: it must not be able to have macOS ask.
        assert set(also) <= {"folders"}, f"a look nobody pressed for was told to look at {also}"
        if "folders" in also:
            assert "folders" in self.answered_this_run, (
                "a look at the folders before macOS answered for them in this run: "
                "macOS may put its question up, unasked"
            )
        return macos_grants.Looked(
            accessibility=self.control,
            screen_recording=self.see,
            folders=self.folders if "folders" in also else None,
            # What macOS says of scripts with nobody asked.
            scripts=self.scripts if self.events_run else None,
            scripts_unasked=self.events_run and self.scripts is None,
        )

    def _asked(self, name: str) -> bool | None:
        if getattr(self, name) is None:
            setattr(self, name, self.answers[name])
        answer: bool | None = getattr(self, name)
        if answer is not None:
            self.answered_this_run.add(name)
        return answer

    def restarted(self) -> None:
        """The app starts again: nothing was answered in its new run."""
        self.answered_this_run.clear()

    def open_settings(self, page: str) -> bool:
        self.opened.append(page)
        return True

    def made(self, what: str) -> int:
        return sum(1 for kind, _also in self.looks if kind == what)


class _A:
    """A walk with its stand-ins: macOS, the window, a clock, and the
    folders it keeps things in."""

    def __init__(self, tmp_path: Path, macos: _Macos | None = None) -> None:
        self.own, self.where = tmp_path / "tray", tmp_path / "state"
        self.own.mkdir(exist_ok=True)
        self.where.mkdir(exist_ok=True)
        self.macos = macos or _Macos()
        self.windows: list[Shown | None] = []
        self.now = 100.0
        self.signed_in = 0
        self.walk = self.again()

    def again(self, **more: Any) -> Walk:
        """The app, started again: what it remembers is what it kept."""
        self.windows.clear()
        self.macos.restarted()
        options: dict[str, Any] = {
            "look": self.macos.look,
            "open_settings": self.macos.open_settings,
            "version": lambda: self.macos.version,
            "program": lambda: self.macos.program,
            "monotonic": lambda: self.now,
            # At once: what a look found is there for the next tick.
            "in_a_thread": lambda work: work(),
            **more,
        }
        self.walk = Walk(
            self.windows.append,
            own=self.own,
            where=self.where,
            sign_in=self._sign_in,
            **options,
        )
        return self.walk

    def _sign_in(self) -> None:
        self.signed_in += 1

    @property
    def window(self) -> Shown | None:
        """What the window holds now: None while there is none."""
        return self.windows[-1] if self.windows else None

    @property
    def step(self) -> step.Step:
        shown = self.window
        assert shown is not None and shown.step is not None, "the step is not up"
        return shown.step

    def rows(self) -> dict[Need, step.Row]:
        return {row.need: row for row in self.step.rows}

    def tick(self, facts: Facts | None = None, *, seconds: float = walk.LOOK_SECONDS) -> None:
        """Long enough for a look: it is made at one tick, and what it
        found is taken up at the next. And for the proof a window that is
        about to come waits for, which is a look of its own."""
        self.now += seconds
        for _tick in range(3):
            self.walk.tick(facts or connected())

    def kept(self) -> dict[str, Any]:
        held = json.loads((self.own / walk.KEPT).read_bytes())
        assert isinstance(held, dict)
        return held


def _state(phase: str = CONNECTED, **more: Any) -> State:
    fields: dict[str, Any] = {
        "phase": phase,
        "since": NOW - 600,
        "why": None,
        "signed_in": True,
        "computer_use": True,
        "commands": True,
        "busy": False,
        "last_work_at": None,
        "pid": 1,
        "written_at": NOW,
        "live": phase != STOPPED,
    }
    return State(**{**fields, **more})


def connected(**more: Any) -> Facts:
    """A Mac whose own connection is up, with computer use."""
    said = {name: more.pop(name) for name in list(more) if name in ("computer_use_problem",)}
    facts: dict[str, Any] = {
        "state": _state(**said),
        "now": NOW,
        "keeping": True,
        "paused": False,
        "signed_in": True,
        "computer_use": True,
        "start_at_login": True,
    }
    return Facts(**{**facts, **more})


FIRST = model.welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)


# ── When it comes ────────────────────────────────────────────────────────────


def test_the_step_comes_by_itself_once_the_mac_is_connected(tmp_path: Path) -> None:
    """A person signs in, and the Mac connects. Nobody has to find a
    switch: the window is there, with a row for each thing macOS has to be
    told, and it is the step and no first window."""
    a = _A(tmp_path)

    a.tick()

    shown = a.window
    assert shown is not None and shown.asked is None and shown.picture is None
    assert a.step.heading == step.HEADING
    assert [row.need for row in a.step.rows] == list(Need)
    assert [row.button for row in a.step.rows] == [step.ASK_NOW] * 4
    assert a.step.buttons == (model.NOT_NOW, step.DONE) and not a.step.done_enabled
    assert a.walk.up and a.kept()["up"] is True


@pytest.mark.parametrize(
    "facts",
    [
        connected(state=_state(CONNECTING)),
        connected(state=_state(computer_use=False)),
        connected(state=None),
        # A connection the app did not start: one from a terminal.
        connected(keeping=False),
    ],
)
def test_no_step_while_the_mac_is_not_connected_or_computer_use_is_off(
    tmp_path: Path, facts: Facts
) -> None:
    """The window's first sentence says that this Mac is connected, and
    its rows are for computer use. What macOS allows a connection that
    something else started is that program's to ask for."""
    a = _A(tmp_path)

    a.tick(facts)
    a.tick(facts)

    assert a.window is None and not a.walk.up
    assert a.macos.looks == [], "macOS is asked nothing for a step that can't come"
    assert a.walk.seen_in(facts) == facts


def test_a_person_who_turns_computer_use_on_later_gets_the_step_then(tmp_path: Path) -> None:
    a = _A(tmp_path)
    off = connected(state=_state(computer_use=False), computer_use=False)
    a.tick(off)
    assert a.window is None

    a.tick(connected())

    assert a.step.heading == step.HEADING


def test_computer_use_turned_off_takes_the_window_away_and_keeps_it_unanswered(
    tmp_path: Path,
) -> None:
    a = _A(tmp_path)
    a.tick()
    assert a.walk.up

    a.walk.tick(connected(state=_state(computer_use=False), computer_use=False))

    assert a.window is None and not a.walk.up
    assert (a.kept()["up"], a.kept()["answered"]) == (False, None)
    # Turned on again, it is back: it was never answered.
    a.tick()
    assert a.walk.up and a.step.heading == step.HEADING


def test_a_connection_that_drops_for_a_moment_leaves_the_window_up(tmp_path: Path) -> None:
    """The connection closes and comes back to be given computer use, once
    macOS allows it: the window a person is reading stays."""
    a = _A(tmp_path)
    a.tick()
    before = a.window

    a.walk.tick(connected(state=_state(CONNECTING)))

    assert a.walk.up and a.window == before


# ── The rows ─────────────────────────────────────────────────────────────────


def test_a_row_changes_by_itself_once_macos_says_yes(tmp_path: Path) -> None:
    """A person turns the switch on in System Settings and comes back to
    nothing to press: within a look, the row says that it is working, and
    that it was checked by reading the front window."""
    a = _A(tmp_path)
    a.tick()
    assert a.rows()[Need.CONTROL].button == step.ASK_NOW

    a.macos.control = True
    a.tick()

    row = a.rows()[Need.CONTROL]
    assert (row.done, row.line, row.button) == (step.WORKING, step.CONTROL_CHECKED, "")
    assert a.macos.made(macos_grants.PROVE) == 1, "checked by doing it, through the driver"
    assert a.rows()[Need.SEE].button == step.ASK_NOW
    # Kept as something that works, though the window was not answered:
    # taken back before it is, it is something that was lost.
    assert a.kept()["had"] == ["control"] and a.kept()["answered"] is None


def _pass(a: _A, seconds: int) -> int:
    """Let `seconds` pass, with a tick each second as the app has them,
    and say how many looks at what macOS allows were made meanwhile."""
    before = a.macos.made(macos_grants.GRANTS)
    for _second in range(seconds):
        a.now += 1.0
        a.walk.tick(connected())
    return a.macos.made(macos_grants.GRANTS) - before


def test_the_window_asks_macos_often_only_for_a_while_after_someone_was_at_it(
    tmp_path: Path,
) -> None:
    """Each look is a process started for it. Every two seconds for two
    minutes after a person last did something at the window, so that a row
    changes as its switch is turned. Then every ten seconds for ten
    minutes, as the connection's own look does, and once a minute from
    then on: a window nobody is at is not worth a process every two
    seconds for as long as it stays up."""
    a = _A(tmp_path)
    a.tick()

    assert _pass(a, 120) == walk.QUICK_LOOKS == 60
    assert _pass(a, 600) == walk.SLOWER_LOOKS == 60
    assert _pass(a, 600) == 10
    assert (walk.LOOK_SECONDS, walk.SLOWER_SECONDS, walk.SLOWEST_SECONDS) == (2.0, 10.0, 60.0)


def test_someone_at_the_window_again_brings_the_quick_looks_back(tmp_path: Path) -> None:
    """A switch that is turned on, and a button that is pressed, are a
    person at this Mac: the rows follow within two seconds again."""
    a = _A(tmp_path)
    a.tick()
    _pass(a, 120 + 600)
    assert _pass(a, 60) == 1

    # The switch is turned on. The slow look that is due next sees it.
    a.macos.control = True
    assert _pass(a, 60) == 1
    assert _pass(a, 20) == 10
    assert a.rows()[Need.CONTROL].done == step.WORKING

    _pass(a, 120 + 600)
    assert _pass(a, 60) == 1
    a.walk.pressed(Need.FOLDERS.value)
    assert _pass(a, 20) == 10


def test_with_every_row_done_macos_is_asked_no_more(tmp_path: Path) -> None:
    """The window can stay up on its last page for as long as a person
    leaves it there. Nothing is left to look for, so no process is
    started: not until the connection says something new."""
    a = _A(tmp_path)
    _all_done(a)
    assert a.step.done_enabled and a.walk.up

    assert _pass(a, 600) == 0

    looks = a.macos.made(macos_grants.GRANTS)
    a.walk.tick(connected(computer_use_problem="screen_recording"))
    assert a.macos.made(macos_grants.GRANTS) == looks + 1


def test_macos_is_asked_once_while_no_window_is_up(tmp_path: Path) -> None:
    """A look is a process started for it. With the step answered and no
    window up, the app looks once after the Mac connects, and again only
    when the connection says something new about computer use."""
    a = _A(tmp_path)
    a.tick()
    a.walk.pressed(model.NOT_NOW)
    a.again()

    for _second in range(120):
        a.now += 1.0
        a.walk.tick(connected())
    assert a.macos.made(macos_grants.GRANTS) == 2, "one for the window, one after the start"
    assert a.macos.made(macos_grants.PROVE) == 0, "no driver is started for a window nobody sees"

    a.walk.tick(connected(computer_use_problem="accessibility"))
    assert a.macos.made(macos_grants.GRANTS) == 3


def test_no_driver_is_started_for_a_window_that_is_not_coming(tmp_path: Path) -> None:
    """Everything is allowed and the step was ended with Done. The look at
    a start is macOS's two answers, and nothing is started to prove what
    no window will show."""
    a = _A(tmp_path)
    _all_done(a)
    a.walk.pressed(step.DONE)
    proved = a.macos.made(macos_grants.PROVE)

    a.again()
    for _look in range(3):
        a.tick()

    assert a.window is None
    assert a.macos.made(macos_grants.PROVE) == proved
    assert a.macos.looks[-1][0] == macos_grants.GRANTS


def test_a_look_that_cant_be_made_is_tried_again_less_and_less_often(tmp_path: Path) -> None:
    a = _A(tmp_path)
    a.macos.can_look = False

    for _second in range(600):
        a.now += 1.0
        a.walk.tick(connected())

    assert a.window is None
    # 2, 4, 8, 16, 32 seconds apart, then once a minute.
    assert 12 <= a.macos.made(macos_grants.GRANTS) <= 18
    assert walk.LOOK_AGAIN_SECONDS == 60.0


@pytest.mark.parametrize("need", list(Need))
def test_an_ask_that_could_not_be_made_leaves_the_row_to_ask_again(
    tmp_path: Path, need: Need
) -> None:
    """macOS lists the app under a switch only once it was asked. A row
    that sent a person to System Settings after an ask that never reached
    macOS would send them to a page with no AutoGPT on it."""
    a = _A(tmp_path)
    a.tick()

    a.macos.can_look = False
    a.walk.pressed(need.value)
    a.macos.can_look = True
    a.tick()

    assert a.rows()[need].button == step.ASK_NOW
    assert a.kept()["asked"] == []
    a.walk.pressed(need.value)
    a.walk.tick(connected())
    assert a.macos.made(walk._ASKS[need]) == 2
    assert a.kept()["asked"] == [need.value]


@pytest.mark.parametrize("need", list(Need))
def test_ask_now_pressed_twice_has_macos_asked_once(tmp_path: Path, need: Need) -> None:
    """A second press before the first has shown anything is the same
    press: macOS is not asked twice for one thing."""
    a = _A(tmp_path)
    a.tick()

    a.walk.pressed(need.value)
    a.walk.pressed(need.value)

    assert a.macos.made(walk._ASKS[need]) == 1
    # Once its answer was taken up, the row can be pressed again.
    a.walk.tick(connected())
    assert need not in a.walk._asking


def test_ask_now_has_macos_show_its_question_and_the_row_then_opens_settings(
    tmp_path: Path,
) -> None:
    """macOS shows its question for controlling the Mac, and for seeing
    its screen, once. The row sets it off, and from then on opens the page
    the switch is on: also after the app has started again."""
    a = _A(tmp_path)
    a.tick()

    a.walk.pressed(Need.CONTROL.value)
    a.walk.tick(connected())

    assert a.macos.made(macos_grants.ASK_CONTROL) == 1
    assert a.rows()[Need.CONTROL].button == step.OPEN_SETTINGS
    assert a.rows()[Need.SEE].button == step.ASK_NOW
    a.walk.pressed(Need.CONTROL.value)
    assert a.macos.opened == ["control"] and a.macos.made(macos_grants.ASK_CONTROL) == 1

    a.walk.pressed(Need.SEE.value)
    a.walk.tick(connected())
    a.walk.pressed(Need.SEE.value)
    assert a.macos.made(macos_grants.ASK_SEE) == 1 and a.macos.opened == ["control", "see"]
    assert a.kept()["asked"] == ["control", "see"]

    a.again()
    a.tick()
    assert [a.rows()[need].button for need in (Need.CONTROL, Need.SEE)] == [step.OPEN_SETTINGS] * 2


def test_the_folders_are_listed_only_once_macos_has_answered_for_them_in_this_run(
    tmp_path: Path,
) -> None:
    """Listing Desktop, Documents or Downloads is what has macOS ask. So no
    look goes near them until a person pressed the row's button and macOS
    has its answer; after that every look does, and a switch turned off in
    System Settings shows in the row."""
    a = _A(tmp_path)
    for _look in range(5):
        a.tick()
    assert all(also == () for _what, also in a.macos.looks)

    a.walk.pressed(Need.FOLDERS.value)
    a.walk.tick(connected())

    assert a.macos.made(macos_grants.ASK_FOLDERS) == 1
    assert (a.rows()[Need.FOLDERS].done, a.rows()[Need.FOLDERS].button) == (step.ALLOWED, "")
    assert (a.kept()["asked"], a.kept()["folders"]) == (["folders"], True)
    a.tick()
    assert a.macos.looks[-1] == (macos_grants.GRANTS, ("folders",))

    # Turned off in System Settings, with the window up.
    a.macos.folders = False
    a.tick()
    assert a.rows()[Need.FOLDERS].button == step.OPEN_SETTINGS
    assert Need.FOLDERS in a.walk.lost and a.kept()["folders"] is False
    # macOS has its answer: the row's button opens the page, and asks no more.
    a.walk.pressed(Need.FOLDERS.value)
    a.walk.tick(connected())
    assert a.macos.opened == ["folders"] and a.macos.made(macos_grants.ASK_FOLDERS) == 1


def test_after_a_restart_no_look_lists_a_folder_or_runs_a_script(tmp_path: Path) -> None:
    """macOS has no way to say what it allows of the folders without asking
    a person. So after a start the app goes by what macOS last answered,
    for the same program: the rows are as they were, and every look the
    app makes by itself asks only what macOS answers with nobody asked."""
    a = _A(tmp_path)
    _all_done(a)
    a.walk.pressed(step.DONE)
    assert (a.kept()["program"], a.kept()["folders"], a.kept()["scripts"]) == (
        "this build",
        True,
        True,
    )
    a.again()
    a.macos.looks.clear()

    a.walk.want()
    for _look in range(5):
        a.tick()

    assert set(a.macos.looks) == {(macos_grants.GRANTS, ()), (macos_grants.PROVE, ())}
    assert [row.done for row in a.step.rows] == [
        step.WORKING,
        step.WORKING,
        step.ALLOWED,
        step.ALLOWED,
    ]


def test_after_an_update_the_folders_and_scripts_are_to_be_asked_for_again(
    tmp_path: Path,
) -> None:
    """An update is another program to macOS while the app is not signed
    with an identity that stays. What macOS allowed the one before is not
    this one's, and a folder listed then would have macOS ask at once, at
    a start nobody is at. The app asks nothing by itself: the two rows are
    as never asked, until their buttons are pressed. The window comes
    back for what macOS says no to, and not for what it was not asked."""
    a = _A(tmp_path)
    _all_done(a)
    a.walk.pressed(step.DONE)
    assert a.kept()["asked"] == ["control", "folders", "scripts", "see"]
    # The update: another program, of which macOS knows nothing.
    a.macos.program = "the next build"
    a.macos.control = a.macos.see = False
    a.macos.folders = a.macos.scripts = None
    a.macos.events_run = False
    a.again()
    a.macos.looks.clear()

    for _look in range(5):
        a.tick()

    assert set(a.macos.looks) == {(macos_grants.GRANTS, ())}
    assert a.walk.up and a.walk.lost == frozenset({Need.CONTROL, Need.SEE})
    assert [row.button for row in a.step.rows] == [step.ASK_NOW] * 4
    assert (a.kept()["program"], a.kept()["asked"]) == ("the next build", [])
    assert (a.kept()["folders"], a.kept()["scripts"]) == (None, None)
    # Pressed, each row is asked for, by its own look, and no sooner.
    a.walk.pressed(Need.FOLDERS.value)
    a.walk.tick(connected())
    assert a.macos.looks.count((macos_grants.ASK_FOLDERS, ())) == 1
    assert a.rows()[Need.FOLDERS].done == step.ALLOWED


def test_an_update_macos_takes_for_the_same_app_reopens_nothing(tmp_path: Path) -> None:
    """Where macOS goes on allowing the newer app what it allowed the one
    before, nothing was taken back: no window, no mark. The folders and
    scripts are still not looked at unasked, so the menu keeps the way to
    the two rows until their buttons are pressed."""
    a = _A(tmp_path)
    _all_done(a)
    a.walk.pressed(step.DONE)
    a.macos.program = "the next build"
    a.macos.events_run = False
    a.again()
    a.macos.looks.clear()

    for _look in range(5):
        a.tick()

    assert a.window is None and a.walk.lost == frozenset()
    assert set(a.macos.looks) == {(macos_grants.GRANTS, ())}
    seen = a.walk.seen_in(connected())
    assert (seen.step_left, seen.step_lost) == (True, False)
    a.walk.want()
    a.tick()
    assert [row.button for row in a.step.rows] == ["", "", step.ASK_NOW, step.ASK_NOW]
    # Of scripts macOS answers with nobody asked, once System Events runs.
    a.macos.events_run = True
    a.tick()
    assert [row.button for row in a.step.rows] == ["", "", step.ASK_NOW, ""]
    assert all(what != macos_grants.ASK_SCRIPTS for what, _also in a.macos.looks)


@pytest.mark.parametrize(("need", "name"), [(Need.FOLDERS, "folders"), (Need.SCRIPTS, "scripts")])
def test_a_no_kept_from_an_earlier_run_is_asked_about_again_once_its_button_is_pressed(
    tmp_path: Path, need: Need, name: str
) -> None:
    """The app kept that macOS said no. In a later run the row shows its
    switch, and nothing looks at it. Open Settings opens the page and has
    macOS asked, which answers no again with no question; from then on
    the row is looked at, and changes by itself once its switch is on."""
    a = _A(tmp_path)
    a.macos.answers[name] = False
    a.tick()
    a.walk.pressed(need.value)
    a.walk.tick(connected())
    a.walk.pressed(model.NOT_NOW)
    a.macos.events_run = False
    a.again()
    a.macos.looks.clear()

    a.walk.want()
    for _look in range(3):
        a.tick()
    assert a.rows()[need].button == step.OPEN_SETTINGS
    assert set(a.macos.looks) == {(macos_grants.GRANTS, ())}
    # Switched on meanwhile, and nothing has looked: the row is as kept.
    setattr(a.macos, name, True)
    a.tick()
    assert a.rows()[need].button == step.OPEN_SETTINGS

    setattr(a.macos, name, False)
    a.walk.pressed(need.value)
    a.walk.pressed(need.value)
    a.walk.tick(connected())
    assert a.macos.opened == [name, name] and a.macos.made(f"ask-{name}") == 1
    a.walk.pressed(need.value)
    a.walk.tick(connected())
    assert a.macos.made(f"ask-{name}") == 1, "macOS has its answer in this run"

    setattr(a.macos, name, True)
    a.tick()
    assert a.rows()[need].done == step.ALLOWED


def test_macos_says_of_scripts_what_it_will_with_nobody_asked(tmp_path: Path) -> None:
    """Of scripts macOS answers without asking a person, while System
    Events runs. A switch turned off there shows in the row within a look,
    and so does macOS having to ask again, with no script run for either.
    While System Events does not run macOS says nothing, and the row stays
    as it was."""
    a = _A(tmp_path)
    a.tick()
    a.walk.pressed(Need.SCRIPTS.value)
    a.walk.tick(connected())
    assert a.rows()[Need.SCRIPTS].done == step.ALLOWED

    a.macos.scripts = False
    a.tick()
    assert a.rows()[Need.SCRIPTS].button == step.OPEN_SETTINGS
    assert Need.SCRIPTS in a.walk.lost and a.kept()["scripts"] is False

    a.macos.scripts = None
    a.tick()
    assert a.rows()[Need.SCRIPTS].button == step.ASK_NOW and a.kept()["scripts"] is None

    a.macos.events_run = False
    a.macos.scripts = True
    a.tick()
    assert a.rows()[Need.SCRIPTS].button == step.ASK_NOW
    assert a.macos.made(macos_grants.ASK_SCRIPTS) == 1
    assert all(also in ((), ("folders",)) for _what, also in a.macos.looks)


def test_an_answer_to_macos_question_is_someone_at_the_mac(tmp_path: Path) -> None:
    """A person can read macOS's question for a while. When they answer
    it they are at this Mac, whenever the button was pressed."""
    waiting: list[Callable[[], None]] = []
    a = _A(tmp_path)
    a.again(in_a_thread=waiting.append)
    a.walk.tick(connected())
    waiting.pop()()
    a.walk.tick(connected())
    a.walk.pressed(Need.FOLDERS.value)
    (ask,) = waiting
    a.now += walk.ATTENDED_SECONDS + 1
    assert not a.walk.attended()

    ask()
    a.walk.tick(connected())

    assert a.rows()[Need.FOLDERS].done == step.ALLOWED
    assert a.walk.attended() and a.walk._looks <= 1


def test_a_look_that_began_before_macos_answered_does_not_undo_the_answer(
    tmp_path: Path,
) -> None:
    """A look takes a moment, and a person can answer macOS's question in
    that moment. What the look saw of the row is older than the answer."""
    waiting: list[Callable[[], None]] = []
    a = _A(tmp_path)
    a.macos.events_run = True
    a.again(in_a_thread=waiting.append)
    a.walk.tick(connected())
    waiting.pop()()
    a.walk.tick(connected())
    assert a.rows()[Need.SCRIPTS].button == step.ASK_NOW

    a.now += walk.LOOK_SECONDS
    a.walk.tick(connected())
    a.now += 0.5
    a.walk.pressed(Need.SCRIPTS.value)
    look, ask = waiting
    # The look asked macOS before the person answered, and comes back after.
    ask()
    a.macos.scripts = None
    look()
    a.macos.scripts = True
    a.walk.tick(connected())

    assert a.rows()[Need.SCRIPTS].done == step.ALLOWED
    assert a.kept()["scripts"] is True


def test_a_look_that_was_not_told_to_look_at_the_folders_says_nothing_of_them(
    tmp_path: Path,
) -> None:
    """A row is done by what a person was asked and answered. An answer
    about the folders in a look that was not told to look at them changes
    nothing."""
    macos = _Macos()
    plain = macos.look

    def says_too_much(
        what: str, also: Sequence[str] = (), driver: str | None = None
    ) -> macos_grants.Looked | None:
        looked = plain(what, also, driver)
        if looked is None or what != macos_grants.GRANTS:
            return looked
        return replace(looked, folders=True)

    a = _A(tmp_path, macos)
    a.again(look=says_too_much)

    for _look in range(3):
        a.tick()

    assert [a.rows()[need].button for need in (Need.FOLDERS, Need.SCRIPTS)] == [step.ASK_NOW] * 2
    assert a.kept()["asked"] == [] and a.kept()["had"] == []


@pytest.mark.parametrize(("need", "name"), [(Need.FOLDERS, "folders"), (Need.SCRIPTS, "scripts")])
def test_a_no_to_macos_question_is_a_switch_the_row_opens(
    tmp_path: Path, need: Need, name: str
) -> None:
    """macOS does not ask twice. Answered No, the row names the switch
    and opens its page."""
    a = _A(tmp_path)
    a.macos.answers[name] = False
    a.tick()

    a.walk.pressed(need.value)
    a.walk.tick(connected())

    row = a.rows()[need]
    assert (row.button, row.standing) == (step.OPEN_SETTINGS, step.Standing.WAITING)
    assert "switch on" in row.line and "This row changes by itself when you have." in row.line
    a.walk.pressed(need.value)
    assert a.macos.opened == [name] and a.macos.made(f"ask-{name}") == 1

    # Switched on there: the row changes by itself.
    setattr(a.macos, name, True)
    a.tick()
    assert a.rows()[need].done == step.ALLOWED


def test_a_question_nobody_answered_is_asked_again(tmp_path: Path) -> None:
    """macOS's question for scripts goes away by itself after two minutes.
    The row is then as it was, and Ask now asks again."""
    a = _A(tmp_path)
    a.macos.answers["scripts"] = None
    a.tick()

    a.walk.pressed(Need.SCRIPTS.value)
    a.tick()

    assert a.rows()[Need.SCRIPTS].button == step.ASK_NOW and "asked" not in a.kept().get("x", "")
    assert a.kept()["asked"] == []
    a.macos.answers["scripts"] = True
    a.walk.pressed(Need.SCRIPTS.value)
    a.walk.tick(connected())
    assert a.rows()[Need.SCRIPTS].done == step.ALLOWED and a.macos.made("ask-scripts") == 2


def test_the_window_stands_aside_once_a_rows_button_was_pressed(tmp_path: Path) -> None:
    """System Settings, and macOS's own question, come up in the middle of
    the screen, where the window is, and the window stays in front of
    other apps' windows. From the first press of a row's button it stands
    at the screen's edge, until it is closed."""
    a = _A(tmp_path)
    a.tick()
    shown = a.window
    assert shown is not None and shown.aside is False

    a.walk.pressed(Need.CONTROL.value)
    a.walk.tick(connected())
    shown = a.window
    assert shown is not None and shown.aside is True
    a.tick()
    assert a.window is not None and a.window.aside is True

    # Closed and brought back, it is in the middle again.
    a.walk.pressed(model.NOT_NOW)
    a.walk.want()
    a.tick()
    shown = a.window
    assert shown is not None and shown.step is not None and shown.aside is False
    # A button under the rows moves nothing.
    a.walk.pressed(step.DONE)
    a.walk.tick(connected())
    assert a.window is not None and a.window.aside is False


def test_a_row_names_the_switch_as_this_macs_settings_do(tmp_path: Path) -> None:
    macos = _Macos()
    macos.version = (27, 1)
    a = _A(tmp_path, macos)
    a.tick()

    line = a.rows()[Need.CONTROL].line

    assert "under Device Control and Data Access." in line
    # macOS 27 has no question of its own for seeing the screen: the row
    # opens System Settings from the start.
    assert a.rows()[Need.SEE].button == step.OPEN_SETTINGS
    assert a.rows()[Need.CONTROL].button == step.ASK_NOW


def test_with_commands_off_the_step_has_three_rows(tmp_path: Path) -> None:
    a = _A(tmp_path)

    a.tick(connected(state=_state(commands=False)))

    assert [row.need for row in a.step.rows] == [Need.CONTROL, Need.SEE, Need.FOLDERS]
    assert "macOS has three things to ask you" in a.step.text


# ── The proof ────────────────────────────────────────────────────────────────


def _everything(macos: _Macos) -> None:
    macos.control = macos.see = True
    macos.folders = macos.scripts = True


def _all_done(a: _A) -> None:
    """Walk the four rows: each asked, and macOS says yes to each."""
    a.tick()
    for need in Need:
        a.walk.pressed(need.value)
    a.macos.control = a.macos.see = True
    a.tick()


def test_once_nothing_is_left_the_window_shows_what_autogpt_sees(tmp_path: Path) -> None:
    """Every row with its mark, Done alone, and the picture the driver
    took a moment ago: handed to the window as it came, and to nothing
    else."""
    a = _A(tmp_path)

    _all_done(a)

    shown = a.window
    assert shown is not None and shown.picture == PICTURE
    assert (a.step.heading, a.step.proof) == (step.DONE_HEADING, True)
    assert [row.done for row in a.step.rows] == [
        step.WORKING,
        step.WORKING,
        step.ALLOWED,
        step.ALLOWED,
    ]
    assert a.step.buttons == (step.DONE,) and a.step.done_enabled
    written = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert all(PICTURE not in path.read_bytes() for path in written), "the picture is not kept"
    assert a.walk.said()["picture_bytes"] == len(PICTURE)  # type: ignore[index]


def test_the_picture_is_held_only_while_macos_allows_it_and_shown_only_at_the_end(
    tmp_path: Path,
) -> None:
    a = _A(tmp_path)
    a.tick()
    a.macos.control = a.macos.see = True

    a.tick()

    shown = a.window
    assert shown is not None and shown.picture is None, "two rows are left: no picture yet"
    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.WORKING] * 2

    a.macos.see = False
    a.tick()
    assert a.walk._picture is None
    assert a.rows()[Need.SEE].done == ""

    # And with both taken back at once, when there is nothing to prove.
    a.macos.see = True
    a.tick()
    assert a.walk._picture == PICTURE
    a.macos.control = a.macos.see = False
    a.tick()
    assert a.walk._picture is None


def test_what_was_done_before_does_not_count_once_macos_took_it_back(tmp_path: Path) -> None:
    """A row was Working. macOS takes it back and gives it again, and this
    time the driver can't do it: the row says Allowed. Working is of what
    was done since macOS last said yes."""
    a = _A(tmp_path)
    a.tick()
    a.macos.control = a.macos.see = True
    a.tick()
    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.WORKING] * 2

    a.macos.control = a.macos.see = False
    a.tick()
    a.macos.driver_works = False
    a.macos.control = a.macos.see = True
    a.tick()

    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.ALLOWED] * 2


def test_a_proof_that_could_not_be_made_leaves_nothing_said_to_be_working(
    tmp_path: Path,
) -> None:
    """Both rows were Working. macOS takes both back and gives them again,
    and this time the look that proves does not come back at all. What
    was done before macOS took them back is not what works now: the rows
    say Allowed, with no picture. And a driver is not started every two
    seconds for a proof that could not be made."""
    a = _A(tmp_path)
    a.tick()
    a.macos.control = a.macos.see = True
    a.tick()
    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.WORKING] * 2

    a.macos.control = a.macos.see = False
    a.tick()
    a.macos.can_prove = False
    a.macos.control = a.macos.see = True
    for _look in range(4):
        a.tick()

    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.ALLOWED] * 2
    assert a.walk._picture is None
    assert a.macos.made(macos_grants.PROVE) == 2


def test_a_proof_that_says_a_picture_was_taken_and_holds_none_is_no_picture(
    tmp_path: Path,
) -> None:
    """The window says "This is what AutoGPT sees right now" over the
    picture. With none in hand, the row is not Working and the window
    shows no picture's lines."""
    macos = _Macos()
    plain = macos.look

    def no_picture(
        what: str, also: Sequence[str] = (), driver: str | None = None
    ) -> macos_grants.Looked | None:
        looked = plain(what, also, driver)
        return replace(looked, picture=None) if looked is not None else None

    a = _A(tmp_path, macos)
    a.again(look=no_picture)

    _all_done(a)

    assert a.rows()[Need.SEE].done == step.ALLOWED and a.rows()[Need.CONTROL].done == step.WORKING
    assert not a.step.proof and a.step.done_enabled


def test_each_change_in_what_macos_allows_is_proved_once(tmp_path: Path) -> None:
    """The proof starts a driver, so it is made when what macOS allows
    has changed, and not at every look. What macOS takes back and gives
    again is proved again: Working is said of what was done since."""
    a = _A(tmp_path)
    a.tick()
    a.macos.control = True
    for _look in range(4):
        a.tick()
    assert a.macos.made(macos_grants.PROVE) == 1

    a.macos.see = True
    for _look in range(4):
        a.tick()
    assert a.macos.made(macos_grants.PROVE) == 2
    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.WORKING] * 2

    # Both switched off, and on again.
    a.macos.control = a.macos.see = False
    for _look in range(3):
        a.tick()
    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == ["", ""]
    assert a.macos.made(macos_grants.PROVE) == 2
    a.macos.control = a.macos.see = True
    for _look in range(3):
        a.tick()
    assert a.macos.made(macos_grants.PROVE) == 3
    assert [a.rows()[need].done for need in (Need.CONTROL, Need.SEE)] == [step.WORKING] * 2


def test_what_macos_allows_and_the_driver_cant_do_is_allowed_and_not_working(
    tmp_path: Path,
) -> None:
    """The proof goes through the driver computer use goes through, so a
    row that says Working means that the real thing works. Where the
    driver could not do it, the row says only what is so: macOS allows it."""
    macos = _Macos()
    macos.driver_works = False
    a = _A(tmp_path, macos)

    _all_done(a)

    assert [row.done for row in a.step.rows] == [step.ALLOWED] * 4
    assert a.step.done_enabled and not a.step.proof
    shown = a.window
    assert shown is not None and shown.picture is None
    # And the driver is not started again every two seconds for it.
    for _look in range(5):
        a.tick()
    assert macos.made(macos_grants.PROVE) == 1


def test_the_proof_uses_the_driver_the_connection_uses(tmp_path: Path) -> None:
    a = _A(tmp_path)
    a.again(driver="/opt/their/cua-driver")
    a.macos.control = True

    a.tick()

    assert set(a.macos.drivers) == {"/opt/their/cua-driver"}


# ── The connection is told ───────────────────────────────────────────────────


def test_the_connection_is_asked_to_look_as_soon_as_macos_says_yes(tmp_path: Path) -> None:
    """The connection goes without computer use, for a permission that was
    missing when it looked. The window sees macOS say yes to both, and has
    the connection look now: a chat opened next is given computer use."""
    a = _A(tmp_path)
    going_without = connected(computer_use_problem="accessibility")
    a.tick(going_without)
    assert not (a.where / "look-again").exists()

    a.macos.control = True
    a.tick(going_without)
    assert not (a.where / "look-again").exists(), "one of the two is still missing"

    a.macos.see = True
    a.tick(going_without)

    assert local_state.look_again_asked(a.where) is True
    # And not at every look while the connection takes a moment to say so.
    a.tick(going_without)
    a.tick(going_without)
    assert local_state.look_again_asked(a.where) is False


def test_a_connection_that_has_computer_use_is_asked_nothing(tmp_path: Path) -> None:
    macos = _Macos()
    _everything(macos)
    a = _A(tmp_path, macos)

    a.tick()

    assert not (a.where / "look-again").exists()


# ── Not now, Done, and the starts after ──────────────────────────────────────


def test_done_can_be_pressed_once_every_row_is_done_and_ends_the_step(tmp_path: Path) -> None:
    a = _A(tmp_path)
    a.tick()

    a.walk.pressed(step.DONE)
    assert a.walk.up, "Done does nothing while something is left"

    _all_done(a)
    a.walk.pressed(step.DONE)

    assert a.window is None and not a.walk.up
    assert (a.kept()["answered"], a.kept()["up"]) == (step.DONE, False)
    assert a.kept()["had"] == ["control", "folders", "scripts", "see"]
    # And at the starts after: nothing is left, and nothing comes.
    a.again()
    for _look in range(3):
        a.tick()
    assert a.window is None
    assert a.walk.seen_in(connected()).step_left is False


@pytest.mark.parametrize("pressed", [model.NOT_NOW, ""])
def test_not_now_takes_the_window_away_and_it_does_not_come_back_by_itself(
    tmp_path: Path, pressed: str
) -> None:
    """Closed by the button in its corner, it was left as with Not now.
    The menu keeps the way back for as long as something is left."""
    a = _A(tmp_path)
    a.tick()

    a.walk.pressed(pressed)

    assert not a.walk.up
    # A window a person closed is not closed again from here.
    assert a.windows[-1] is (None if pressed else a.windows[-1])
    assert (a.window is None) == bool(pressed)
    assert (a.kept()["answered"], a.kept()["up"]) == (model.NOT_NOW, False)
    a.again()
    for _look in range(3):
        a.tick()
    assert a.window is None
    assert a.walk.seen_in(connected()).step_left is True

    a.walk.want()
    a.tick()
    assert a.walk.up and a.step.heading == step.HEADING


def test_the_window_comes_back_by_itself_after_macos_quits_and_reopens_the_app(
    tmp_path: Path,
) -> None:
    """Screen recording needs the app started again, and macOS offers Quit
    & Reopen as the switch is turned on. The app ends with the window up.
    Started again, it shows the rows that are left: the step, with no
    first window before it."""
    a = _A(tmp_path)
    a.tick()
    a.walk.pressed(Need.CONTROL.value)
    a.walk.pressed(Need.SEE.value)
    a.macos.control = True
    a.tick()
    # macOS quits the app as the second switch goes on.
    a.macos.see = True
    a.walk.end()
    assert a.kept()["up"] is True

    a.again()
    a.tick()

    shown = a.window
    assert shown is not None and shown.asked is None
    assert [row.done for row in a.step.rows] == [step.WORKING, step.WORKING, "", ""]
    assert a.step.left == (Need.FOLDERS, Need.SCRIPTS)
    assert [a.rows()[need].button for need in a.step.left] == [step.ASK_NOW] * 2


def test_nothing_changes_once_the_app_is_ending(tmp_path: Path) -> None:
    a = _A(tmp_path)
    a.tick()
    a.walk.end()
    shown = len(a.windows)

    a.walk.pressed(model.NOT_NOW)
    a.tick()

    assert len(a.windows) == shown and a.kept()["up"] is True


def test_a_permission_macos_took_back_reopens_the_window_on_that_row(tmp_path: Path) -> None:
    """The same check at every start, and after every update. What worked
    and no longer does shows in the menu bar icon, and the window opens on
    the row that was lost: its switch, and the button that opens it."""
    macos = _Macos()
    a = _A(tmp_path, macos)
    _all_done(a)
    a.walk.pressed(step.DONE)

    # In System Settings, since.
    macos.control = False
    a.again()
    a.tick()

    assert a.walk.lost == frozenset({Need.CONTROL})
    assert a.walk.seen_in(connected()).step_lost is True
    row = a.rows()[Need.CONTROL]
    assert (row.button, row.standing) == (step.OPEN_SETTINGS, step.Standing.WAITING)
    assert [each.done for each in a.step.rows][1:] == [step.WORKING, step.ALLOWED, step.ALLOWED]

    # Given back, the mark goes and the row is done again.
    macos.control = True
    a.tick()
    assert a.walk.lost == frozenset() and a.walk.seen_in(connected()).step_lost is False
    assert a.rows()[Need.CONTROL].done == step.WORKING


def test_what_was_taken_back_while_the_app_runs_is_found_when_the_connection_says_so(
    tmp_path: Path,
) -> None:
    macos = _Macos()
    a = _A(tmp_path, macos)
    _all_done(a)
    a.walk.pressed(step.DONE)
    a.again()
    a.tick()
    assert a.window is None

    macos.see = False
    # A chat's check found it gone, and the connection says so.
    a.tick(connected(computer_use_problem="screen_recording"))

    assert a.walk.up and a.walk.lost == frozenset({Need.SEE})
    assert a.rows()[Need.SEE].button == step.OPEN_SETTINGS


def test_not_now_for_what_was_taken_back_is_not_asked_again_at_every_start(
    tmp_path: Path,
) -> None:
    """A person who turned a switch off on purpose says Not now once."""
    macos = _Macos()
    a = _A(tmp_path, macos)
    _all_done(a)
    a.walk.pressed(step.DONE)
    macos.control = False
    a.again()
    a.tick()
    assert a.walk.up

    a.walk.pressed(model.NOT_NOW)

    assert a.walk.lost == frozenset() and a.walk.seen_in(connected()).step_lost is False
    a.again()
    for _look in range(3):
        a.tick()
    assert a.window is None and a.walk.lost == frozenset()
    # The menu still has the way back.
    assert a.walk.seen_in(connected()).step_left is True


def test_what_is_kept_that_is_no_such_file_is_a_step_never_answered(tmp_path: Path) -> None:
    a = _A(tmp_path)
    (a.own / walk.KEPT).write_bytes(b"{not json")

    a.again()
    a.tick()

    assert a.walk.up and a.walk.kept == step.Kept(up=True, program="this build")


# ── A person is at it ────────────────────────────────────────────────────────


def test_a_window_someone_is_at_holds_an_update_back_and_one_left_alone_does_not(
    tmp_path: Path,
) -> None:
    """No version is put in place unasked under a person's hands. A window
    nobody has touched for ten minutes holds nothing back: it comes back
    by itself after the app starts again."""
    a = _A(tmp_path)
    assert not a.walk.attended()
    a.tick()
    assert a.walk.attended()

    a.now += walk.ATTENDED_SECONDS + 1
    assert a.walk.up and not a.walk.attended()

    a.walk.pressed(Need.FOLDERS.value)
    assert a.walk.attended()
    # A switch turned on in System Settings is someone at this Mac, too.
    a.now += walk.ATTENDED_SECONDS + 1
    a.macos.control = True
    a.tick()
    assert a.walk.attended()
    assert walk.ATTENDED_SECONDS == 600.0


# ── The first window goes on ─────────────────────────────────────────────────


def _signed_out(**more: Any) -> Facts:
    state = _state(STOPPED, why="signed_out", signed_in=False)
    return connected(state=state, signed_in=False, keeping=False, **more)


def test_the_first_window_stays_while_the_mac_signs_in_and_goes_on_to_the_step(
    tmp_path: Path,
) -> None:
    """Sign in was pressed: the browser has the sign-in, and the window
    stays, saying so. Once the Mac is connected, the same window holds the
    step."""
    a = _A(tmp_path)

    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out())

    shown = a.window
    assert shown is not None and shown.step is None and shown.asked is not None
    assert shown.asked.window is not None and FIRST.window is not None
    assert shown.asked.window.lead == "Finish signing in in your browser."
    # The rest of the window is as it was, and Sign in is not offered twice.
    assert shown.asked.window.does == FIRST.window.does
    assert shown.asked.heading == FIRST.heading and shown.asked.buttons == (model.NOT_NOW,)

    a.walk.tick(_signed_out(doing=Doing.SIGNING_IN))
    assert a.window == shown and len(a.windows) == 1, "drawn once for as long as it says the same"

    # Signed in: the connection is being made.
    connecting = connected(state=_state(CONNECTING))
    a.walk.tick(connecting)
    waiting = a.window
    assert waiting is not None and waiting.asked is not None and waiting.asked.window is not None
    assert waiting.asked.window.lead == model.said(connecting)

    a.tick()
    assert a.step.heading == step.HEADING and a.kept()["up"] is True
    assert a.walk.said()["heading"] == step.HEADING  # type: ignore[index]


def test_a_sign_in_that_did_not_finish_leaves_the_first_window_to_try_again(
    tmp_path: Path,
) -> None:
    a = _A(tmp_path)
    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out(doing=Doing.SIGNING_IN))

    a.walk.tick(_signed_out())

    shown = a.window
    assert shown is not None and shown.asked is not None
    assert shown.asked.buttons == (model.SIGN_IN_NOW, model.NOT_NOW)
    assert shown.asked.window == FIRST.window
    assert shown.asked.goes_on == frozenset()

    a.walk.pressed(model.SIGN_IN_NOW)
    a.walk.tick(_signed_out())
    assert a.signed_in == 1
    again = a.window
    assert again is not None and again.asked is not None and again.asked.window is not None
    assert again.asked.window.lead == "Finish signing in in your browser."


def test_a_sign_in_that_was_made_is_not_offered_again_before_the_connection_says_so(
    tmp_path: Path,
) -> None:
    """The sign-in is made in the browser, and the connection is started.
    Its last word, for a moment yet, is that this Mac is not signed in:
    the window does not go back to Sign in for that moment."""
    a = _A(tmp_path)
    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out(doing=Doing.SIGNING_IN))

    a.walk.signed_in(True)
    a.walk.tick(_signed_out())

    shown = a.window
    assert shown is not None and shown.asked is not None and shown.asked.window is not None
    assert (shown.asked.window.lead, shown.asked.buttons) == ("Starting.", (model.NOT_NOW,))

    # A connection that never says it is signed in: Sign in again, in time.
    a.now += walk.SIGNED_IN_SAID_SECONDS + 1
    a.walk.tick(_signed_out())
    again = a.window
    assert again is not None and again.asked is not None
    assert again.asked.buttons == (model.SIGN_IN_NOW, model.NOT_NOW)


def test_a_sign_in_that_was_not_finished_is_offered_again_at_once(tmp_path: Path) -> None:
    a = _A(tmp_path)
    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out())

    a.walk.signed_in(False)
    a.walk.tick(_signed_out())

    shown = a.window
    assert shown is not None and shown.asked is not None
    assert shown.asked.buttons == (model.SIGN_IN_NOW, model.NOT_NOW)


def test_a_sign_in_that_never_began_does_not_leave_the_window_saying_it_is_under_way(
    tmp_path: Path,
) -> None:
    a = _A(tmp_path)
    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out())

    a.now += walk.SIGN_IN_BEGINS_SECONDS + 1
    a.walk.tick(_signed_out())

    shown = a.window
    assert shown is not None and shown.asked is not None
    assert shown.asked.buttons == (model.SIGN_IN_NOW, model.NOT_NOW)


def test_a_mac_that_is_signed_in_goes_on_from_ok(tmp_path: Path) -> None:
    signed_in = model.welcome(signed_in=True, starts_at_login=True, manner=Manner.MAC)
    a = _A(tmp_path)

    a.walk.take_over(signed_in, signing_in=False)
    a.tick()

    assert a.step.heading == step.HEADING


@pytest.mark.parametrize("pressed", [model.NOT_NOW, ""])
def test_not_now_while_signing_in_closes_the_window_and_the_step_comes_once_connected(
    tmp_path: Path, pressed: str
) -> None:
    a = _A(tmp_path)
    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out(doing=Doing.SIGNING_IN))

    a.walk.pressed(pressed)

    assert not a.walk.up and (a.window is None) == bool(pressed)
    assert not (a.own / walk.KEPT).exists(), "the step itself was not answered"
    a.windows.clear()
    a.tick()
    assert a.walk.up and a.step.heading == step.HEADING


@pytest.mark.parametrize(
    "facts",
    [
        _signed_out(computer_use=False),
        _signed_out(computer_use_fixed=False),
        # A connection from a terminal has this Mac.
        connected(keeping=False),
        connected(state=_state(computer_use=False)),
    ],
)
def test_the_first_window_goes_where_no_step_can_follow(tmp_path: Path, facts: Facts) -> None:
    a = _A(tmp_path)
    a.walk.take_over(FIRST, signing_in=False)
    a.walk.tick(_signed_out())
    assert a.window is not None

    a.walk.tick(facts)

    assert a.window is None and not a.walk.up


# ── What the menu, the icon and a check are told ─────────────────────────────


def test_the_menu_has_the_way_to_the_window_while_something_is_left() -> None:
    """In place of the connection's sentence for a permission that is
    missing, which names the switch as one version of macOS does and can
    be a moment old."""
    going_without = connected(computer_use_problem="accessibility")
    plain = [entry.label for entry in model.view(going_without, Manner.MAC).menu]
    assert local_state.NO_COMPUTER_USE["accessibility"] in plain
    assert model.MAC_STEP_ENTRY not in plain

    left = model.view(replace(going_without, step_left=True), Manner.MAC)
    labels = [entry.label for entry in left.menu]
    assert labels[1] == "Let Otto use this Mac's screen…" == step.MENU_ENTRY
    assert step.MENU_ENTRY == f"{step.HEADING}…"
    assert left.menu[1] == model.Entry(step.MENU_ENTRY, model.Action.STEP)
    assert local_state.NO_COMPUTER_USE["accessibility"] not in labels

    # The app's own look says macOS allows everything: the connection's
    # word is a moment old, and is not said.
    nothing_left = model.view(replace(going_without, step_left=False), Manner.MAC)
    assert [entry.label for entry in nothing_left.menu] == [
        label for label in plain if label != local_state.NO_COMPUTER_USE["accessibility"]
    ]


def test_another_reason_computer_use_cant_work_is_still_said() -> None:
    not_starting = connected(computer_use_problem="not_starting", step_left=True)

    labels = [entry.label for entry in model.view(not_starting, Manner.MAC).menu]

    assert labels[1:3] == [local_state.NO_COMPUTER_USE["not_starting"], step.MENU_ENTRY]
    # With nothing wrong, the entry alone.
    fine = [entry.label for entry in model.view(connected(step_left=True), Manner.MAC).menu]
    assert fine[1] == step.MENU_ENTRY and not fine[2]


def test_the_icon_says_what_its_mark_is_for() -> None:
    lost = model.view(connected(step_left=True, step_lost=True), Manner.MAC)
    fine = model.view(connected(step_left=True), Manner.MAC)

    assert lost.attention and not fine.attention
    assert lost.tooltip == f"{fine.tooltip}\nmacOS no longer allows something Otto needs."
    assert lost.icon is fine.icon


def test_what_the_window_holds_is_said_for_a_check_without_a_mouse(tmp_path: Path) -> None:
    a = _A(tmp_path)
    assert a.walk.said() is None

    a.walk.take_over(FIRST, signing_in=True)
    a.walk.tick(_signed_out())
    assert a.walk.said() == {
        "heading": FIRST.heading,
        "lead": "Finish signing in in your browser.",
        "buttons": [model.NOT_NOW],
    }

    a.tick()
    said = a.walk.said()
    assert said is not None
    assert said["heading"] == step.HEADING and said["buttons"] == [model.NOT_NOW, step.DONE]
    assert said["rows"][0] == {
        "need": "control",
        "name": step.CONTROL_ROW,
        "line": a.rows()[Need.CONTROL].line,
        "done": "",
        "button": step.ASK_NOW,
    }
    assert (said["done_enabled"], said["proof"], said["picture_bytes"]) == (False, False, 0)


# ── In the app ───────────────────────────────────────────────────────────────


class _MacShell(_Shell):
    """A Mac's tray that draws nothing: it remembers what the window for
    what macOS has to allow was told to hold."""

    manner = Manner.MAC

    def __init__(self) -> None:
        super().__init__()
        self.walked: list[Shown | None] = []
        self.press: Callable[[str], None] = lambda _name: None

    def walk(self, shown: Shown | None, pressed: Callable[[str], None]) -> None:
        self.walked.append(shown)
        self.press = pressed


def _a_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, macos: _Macos) -> _Desk:
    """A Mac's app with its stand-ins, and macOS as `macos` has it."""
    desk = _Desk(tmp_path)
    _the_stand_ins_run(desk, monkeypatch)
    desk.shell = _MacShell()
    desk.looks = {  # type: ignore[attr-defined]
        "look": macos.look,
        "open_settings": macos.open_settings,
        "version": lambda: macos.version,
        "program": lambda: macos.program,
        "in_a_thread": lambda work: work(),
    }
    desk.tray.end()
    desk.tray = desk.again(looks=desk.looks)  # type: ignore[attr-defined]
    return desk


def _said(desk: _Desk) -> dict[str, Any]:
    held = json.loads((desk.own / "status.json").read_bytes())
    assert isinstance(held, dict)
    return held


def test_on_a_mac_the_first_window_goes_on_to_what_macos_has_to_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole first run, from the first window: Sign in is pressed, the
    sign-in is made, the Mac connects, and the window that said the app is
    here holds the step, with nothing for a person to find."""
    macos = _Macos()
    desk = _a_mac(tmp_path, monkeypatch, macos)
    shell: Any = desk.shell
    try:
        shell.presses = model.SIGN_IN_NOW
        _first_start(desk, looks=desk.looks)  # type: ignore[attr-defined]
        (asked,) = shell.dialogs
        assert asked.goes_on == frozenset({"Sign in", "OK"})
        _until(lambda: desk.programs.ran("auth"), "the sign-in is started")
        _until(lambda: desk.tray._doing is None, "the sign-in is done")
        # Made, and the connection's last word is still that this Mac is
        # not signed in: the window waits, and does not offer it again.
        desk.tray.tick()
        assert shell.walked and shell.walked[-1].asked is not None
        assert shell.walked[-1].asked.buttons == (model.NOT_NOW,)
        assert shell.walked[-1].asked.window.lead == "Starting."
        _until(lambda: desk.programs.daemons, "the connection is started")
        _daemon_says(desk, CONNECTED)
        desk.tray.tick()
        desk.tray.tick()

        held = shell.walked[-1]
        assert held is not None and held.step is not None and held.asked is None
        assert held.step.heading == step.HEADING
        assert _said(desk)["step"]["heading"] == step.HEADING
        assert [row["button"] for row in _said(desk)["step"]["rows"]] == [step.ASK_NOW] * 4
        assert "dialog" not in _said(desk)

        # A row's button, from the window: macOS is asked at once.
        shell.press(Need.FOLDERS.value)
        assert macos.made(macos_grants.ASK_FOLDERS) == 1
        assert _rows_now(shell)[Need.FOLDERS].done == step.ALLOWED
        # And what the window holds by then is written down, though the
        # menu and the icon are as they were.
        shown = len(shell.shown)
        desk.tray.tick()
        assert len(shell.shown) == shown
        assert _said(desk)["step"]["rows"][2]["done"] == step.ALLOWED
    finally:
        desk.tray.end()


def _rows_now(shell: Any) -> dict[Need, step.Row]:
    held = shell.walked[-1]
    assert held is not None and held.step is not None
    return {row.need: row for row in held.step.rows}


def test_a_sign_in_that_did_not_finish_puts_sign_in_back_in_the_window_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app says that the sign-in didn't finish, and to choose Sign in
    to try again: the window, which is still up, has the button."""
    desk = _a_mac(tmp_path, monkeypatch, _Macos())
    shell: Any = desk.shell
    try:
        shell.presses = model.SIGN_IN_NOW
        # The sign-in ends at once, unfinished.
        desk.programs.status["auth"] = 1
        _first_start(desk, looks=desk.looks)  # type: ignore[attr-defined]
        _until(lambda: shell.told, "the app says that the sign-in didn't finish")
        desk.tray.tick()

        assert shell.told[-1][1] == app.SIGN_IN_FAILED
        assert shell.walked[-1].asked.buttons == (model.SIGN_IN_NOW, model.NOT_NOW)
        assert shell.walked[-1].asked.window == FIRST.window
    finally:
        shell.plain_held.set()
        desk.tray.end()


def test_with_computer_use_off_the_first_window_closes_as_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = _a_mac(tmp_path, monkeypatch, _Macos())
    shell: Any = desk.shell
    try:
        shell.presses = model.NOT_NOW
        _first_start(desk, computer_use_fixed=False, looks=desk.looks)  # type: ignore[attr-defined]
        (asked,) = shell.dialogs

        assert asked.goes_on == frozenset()
        desk.settled()
        desk.tray.tick()
        assert shell.walked == []
    finally:
        desk.tray.end()


def test_not_now_at_the_first_window_closes_it_and_takes_nothing_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = _a_mac(tmp_path, monkeypatch, _Macos())
    shell: Any = desk.shell
    try:
        shell.presses = model.NOT_NOW
        _first_start(desk, looks=desk.looks)  # type: ignore[attr-defined]
        desk.settled()
        desk.tray.tick()

        assert shell.walked == [] and desk.tray._walk is not None and not desk.tray._walk.up
    finally:
        desk.tray.end()


def test_the_menus_entry_opens_the_window_and_the_icon_carries_the_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later start on a Mac that had everything, and has since lost one:
    the icon is marked, the menu has the entry, the window is up on the
    row, and the status file says all three."""
    macos = _Macos()
    _everything(macos)
    desk = _a_mac(tmp_path, monkeypatch, macos)
    shell: Any = desk.shell
    held = step.Kept(
        answered=step.DONE,
        asked=frozenset(Need),
        had=frozenset(Need),
        program=macos.program,
        folders=True,
        scripts=True,
    )
    local_state.write_file(desk.own / walk.KEPT, step.written(held))
    desk.tray.end()
    desk.tray = desk.again(looks=desk.looks)  # type: ignore[attr-defined]
    try:
        desk.begin()
        _daemon_says(desk, CONNECTED)
        desk.tray.tick()
        desk.tray.tick()
        assert shell.walked == [] and "step" not in _said(desk)
        assert step.MENU_ENTRY not in [row["label"] for row in _said(desk)["menu"]]
        assert "attention" not in _said(desk)

        macos.control = False
        _daemon_says(desk, CONNECTED, computer_use_problem="accessibility")
        for _tick in range(3):
            desk.tray.tick()

        assert _rows_now(shell)[Need.CONTROL].button == step.OPEN_SETTINGS
        said = _said(desk)
        assert said["attention"] is True
        assert said["tooltip"].endswith("\nmacOS no longer allows something Otto needs.")
        assert [row["label"] for row in said["menu"]][1] == step.MENU_ENTRY
        assert shell.shown[-1].attention

        # Not now, then back by the menu's entry.
        shell.press(model.NOT_NOW)
        assert shell.walked[-1] is None and "attention" not in _said_after_a_tick(desk)
        desk.tray.choose(model.Action.STEP)
        for _tick in range(3):
            desk.tray.tick()
        assert shell.walked[-1] is not None and shell.walked[-1].step is not None
    finally:
        desk.tray.end()


def _said_after_a_tick(desk: _Desk) -> dict[str, Any]:
    desk.tray.tick()
    return _said(desk)


def test_a_person_at_the_window_holds_back_a_version_that_would_go_in_unasked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = _a_mac(tmp_path, monkeypatch, _Macos())
    try:
        desk.begin()
        _daemon_says(desk, CONNECTED)
        assert desk.tray.facts().dialog_up is False

        desk.tray.tick()
        desk.tray.tick()

        assert desk.tray._walk is not None and desk.tray._walk.up
        assert desk.tray.facts().dialog_up is True
        assert model.by_itself(desk.tray.facts()) is False
    finally:
        desk.tray.end()


def test_a_tray_with_no_such_window_has_no_step(tmp_path: Path, monkeypatch: Any) -> None:
    """Windows: the menu, the facts and the status file are as they were."""
    desk = _Desk(tmp_path)
    _the_stand_ins_run(desk, monkeypatch)
    try:
        desk.begin()
        _daemon_says(desk, CONNECTED, computer_use_problem="accessibility")
        desk.tray.tick()

        assert desk.tray._walk is None
        facts = desk.tray.facts()
        assert (facts.step_left, facts.step_lost) == (None, False)
        assert "step" not in _said(desk) and "attention" not in _said(desk)
        desk.tray.choose(model.Action.STEP)
    finally:
        desk.tray.end()


def test_a_mac_whose_tray_draws_no_such_window_has_no_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = _Desk(tmp_path)
    _the_stand_ins_run(desk, monkeypatch)
    monkeypatch.setattr(desk.shell, "manner", Manner.MAC)
    desk.tray.end()
    desk.tray = desk.again()
    try:
        assert desk.tray._walk is None
    finally:
        desk.tray.end()


def test_the_first_windows_question_keeps_its_window_only_on_a_mac() -> None:
    assert Asked("t", "h", "x", ("OK",)).goes_on == frozenset()
    assert model.welcome(signed_in=False, starts_at_login=True).goes_on == frozenset()
    assert FIRST.goes_on == frozenset(), "the app says which buttons go on, where a step can follow"
