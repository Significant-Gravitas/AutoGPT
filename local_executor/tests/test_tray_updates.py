"""The app that Setup installed keeps itself up to date (tray.updates):
when it looks, what it takes for newer, what it does with a version it
fetched, and that nothing that goes wrong reaches a person.

Velopack is stood in for: `Updates` is given a source that does what it is
told, and `Velopack` a package that writes down what it was asked. What
Velopack itself does is proven where it runs, on a Windows machine
(scripts/check_windows_setup.py).
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autogpt_local_executor import packaged
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.tray import updates
from autogpt_local_executor.tray.updates import (
    ASK_AGAIN_SECONDS,
    FIRST_LOOK_SECONDS,
    LOOK_JITTER_SECONDS,
    LOOK_SECONDS,
    TRY_AGAIN_SECONDS,
    Fetched,
    Updates,
    Velopack,
    newer,
)

ARGUMENTS = ["--platform-url", "https://autogpt.example.test"]


@pytest.fixture(autouse=True)
def _windows_feed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The packages in this file are named as Windows' packer names them,
    whatever OS the tests run on: the app reads the feed of the OS it runs
    on (`updates.CHANNELS`), and on a Mac that is another."""
    monkeypatch.setattr(updates, "CHANNEL", updates.CHANNELS["win32"])


class _Source:
    """An install that does as it is told."""

    def __init__(self, version: str = "0.12.1") -> None:
        self.installed = version
        # What was fetched and is not in place, and what a look would find.
        self.waiting: Fetched | None = None
        self.offers: Fetched | None = None
        self.fails: Exception | None = None
        self.refuses: Exception | None = None
        self.looked = 0
        self.handed_over: list[tuple[str, list[str]]] = []

    def version(self) -> str:
        return self.installed

    def fetched(self) -> Fetched | None:
        return self.waiting

    def look(self) -> Fetched | None:
        self.looked += 1
        if self.fails is not None:
            raise self.fails
        if self.offers is not None:
            self.waiting = self.offers
        return self.offers

    def put_in_place(self, fetched: Fetched, arguments: Sequence[str]) -> None:
        if self.refuses is not None:
            raise self.refuses
        self.handed_over.append((fetched.version, list(arguments)))

    def during_a_look(self, then: Callable[[], None]) -> None:
        """Have `then` run in the middle of each look: while the fetch is
        under way, with nothing found yet."""
        look = self.look

        def slow() -> Fetched | None:
            then()
            return look()

        self.look = slow  # type: ignore[method-assign]


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _updates(source: _Source, clock: _Clock | None = None, **more: Any) -> Updates:
    """With a look made on the spot, and each look exactly LOOK_SECONDS
    after the last."""
    options: dict[str, Any] = {
        "clock": clock or _Clock(),
        "jitter": lambda _low, _high: 0.0,
        "in_a_thread": lambda work: work(),
    }
    return Updates(source, **{**options, **more})


# ── Which version is newer ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("version", "than"),
    [
        ("0.12.2", "0.12.1"),
        ("0.13.0", "0.12.9"),
        ("1.0.0", "0.99.99"),
        ("0.12.10", "0.12.9"),
        # A release is newer than any build that is for none.
        ("0.0.1", "0.0.1-dev.99999"),
        ("0.12.1", "0.0.1-dev.3"),
        ("0.0.1-dev.4", "0.0.1-dev.3"),
        ("0.0.1-dev.10", "0.0.1-dev.9"),
        ("0.12.2", "0.12.2-rc.1"),
        ("0.12.2-rc.1", "0.12.1"),
        ("0.0.2-check.1", "0.0.1-dev.7"),
        ("0.0.2-check.2", "0.0.2-check.1"),
        ("1.0.0-alpha.beta", "1.0.0-alpha.1"),
        ("1.0.0-alpha.1", "1.0.0-alpha"),
    ],
)
def test_a_later_version_is_newer_and_an_earlier_one_is_not(version: str, than: str) -> None:
    assert newer(version, than)
    assert not newer(than, version)


@pytest.mark.parametrize(
    ("version", "than"),
    [
        ("0.12.1", "0.12.1"),
        ("0.12.1+build.5", "0.12.1"),
        ("0.0.1-dev.3", "0.0.1-dev.3"),
        ("newest", "0.12.1"),
        ("0.12", "0.12.1"),
        ("0.13", "0.12.1"),
        ("v0.13.0", "0.12.1"),
        ("0.13.0", ""),
        ("", ""),
        ("0.12.02", "0.12.1"),
    ],
)
def test_the_same_version_and_text_that_is_no_version_are_not_newer(
    version: str, than: str
) -> None:
    assert not newer(version, than)


# ── When it looks ────────────────────────────────────────────────────────────


def test_it_looks_when_it_starts_and_a_few_times_a_day_after() -> None:
    source, clock = _Source(), _Clock()
    looking = _updates(source, clock)

    looking.tick()
    assert source.looked == 0, "not in the moment the program starts"
    clock.now += FIRST_LOOK_SECONDS
    looking.tick()
    assert source.looked == 1
    for _second in range(3):
        clock.now += 1
        looking.tick()
    assert source.looked == 1, "once, not at every tick"
    clock.now += LOOK_SECONDS - 4
    looking.tick()
    assert source.looked == 1
    clock.now += 1
    looking.tick()
    assert source.looked == 2
    assert 4 * 60 * 60 <= LOOK_SECONDS <= 8 * 60 * 60, "a few times a day"


def test_each_look_is_a_little_early_or_late() -> None:
    """So that the computers of a release don't all ask at one minute."""
    source, clock = _Source(), _Clock()
    asked: list[tuple[float, float]] = []

    def late(low: float, high: float) -> float:
        asked.append((low, high))
        return high

    looking = _updates(source, clock, jitter=late)
    clock.now += FIRST_LOOK_SECONDS
    looking.tick()

    clock.now += LOOK_SECONDS + LOOK_JITTER_SECONDS - 1
    looking.tick()
    assert source.looked == 1
    clock.now += 1
    looking.tick()
    assert source.looked == 2
    assert asked[0] == (-LOOK_JITTER_SECONDS, LOOK_JITTER_SECONDS)
    assert 0 < LOOK_JITTER_SECONDS < LOOK_SECONDS / 2


def test_a_look_is_made_off_the_thread_that_draws() -> None:
    source, clock = _Source(), _Clock()
    handed: list[Callable[[], None]] = []
    looking = _updates(source, clock, in_a_thread=handed.append)
    clock.now += FIRST_LOOK_SECONDS

    looking.tick()

    assert source.looked == 0 and len(handed) == 1
    handed[0]()
    assert source.looked == 1


def test_one_look_at_a_time() -> None:
    """A fetch over a slow line can outlast the wait for the next look."""
    source = _Source()
    looking = _updates(source)
    during: list[int] = []

    def slow() -> Fetched | None:
        source.looked += 1
        looking.look()
        during.append(source.looked)
        return None

    source.look = slow  # type: ignore[method-assign]

    looking.look()

    assert during == [1]


def test_an_app_told_to_look_nowhere_never_looks() -> None:
    """A build that is for no release, with no place named to it."""
    source, clock = _Source(), _Clock()
    looking = _updates(source, clock, looks=False)

    clock.now += LOOK_SECONDS * 3
    looking.tick()

    assert source.looked == 0


# ── What it does with what it finds ──────────────────────────────────────────


def test_a_newer_version_is_fetched_and_waits(caplog: pytest.LogCaptureFixture) -> None:
    source = _Source("0.12.1")
    source.offers = Fetched("0.12.2")
    looking = _updates(source)
    caplog.set_level(logging.INFO)

    looking.look()

    assert looking.ready == Fetched("0.12.2")
    assert source.handed_over == [], "fetched is not put in place"
    assert "Version 0.12.2 is fetched" in caplog.text
    # A later look that finds the same version says nothing more.
    caplog.clear()
    looking.look()
    assert "is fetched" not in caplog.text


def test_nothing_newer_leaves_nothing_waiting() -> None:
    source = _Source()
    looking = _updates(source)

    looking.look()

    assert looking.ready is None and source.looked == 1


@pytest.mark.parametrize("offered", ["0.12.0", "0.12.1", "0.0.1-dev.9", "not-a-version", ""])
def test_it_is_never_a_downgrade(offered: str, caplog: pytest.LogCaptureFixture) -> None:
    """Whatever a source offers: an earlier version, the same one, a pull
    request's build to an app a release installed, or text that is no
    version at all."""
    source = _Source("0.12.1")
    source.offers = Fetched(offered)
    looking = _updates(source)

    looking.look()

    assert looking.ready is None
    assert "is not newer than 0.12.1" in caplog.text
    # Nor one that was left on the disk.
    source.waiting = Fetched(offered)
    assert _updates(source).begin(ARGUMENTS, restarted=False) is False
    assert source.handed_over == []


@pytest.mark.parametrize(
    "failure",
    [
        OSError("io: Connection refused"),
        RuntimeError("http status: 404"),
        RuntimeError("Checksum did not match for file (expected 3CC2, actual 99AB)"),
        OSError(28, "No space left on device"),
        RuntimeError("Unable to acquire lock: another update is under way"),
    ],
)
def test_a_look_that_fails_is_one_line_in_the_log_and_nothing_else(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    """No network, a release with no Windows files, a package that is not
    the one its feed describes, a full disk, Velopack refusing."""
    source, clock = _Source(), _Clock()
    source.fails = failure
    looking = _updates(source, clock)
    clock.now += FIRST_LOOK_SECONDS

    looking.tick()

    assert looking.ready is None
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert f"Could not look for an update: {failure}" in caplog.text
    # And the next look is made as if nothing had happened.
    source.fails, source.offers = None, Fetched("0.12.2")
    clock.now += LOOK_SECONDS
    looking.tick()
    assert looking.ready == Fetched("0.12.2")


def test_a_version_that_cant_be_read_keeps_everything_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _Source()
    source.version = lambda: (_ for _ in ()).throw(RuntimeError("no manifest"))  # type: ignore[method-assign]
    source.offers = Fetched("9.9.9")

    looking = _updates(source)
    looking.look()

    assert looking.version is None and looking.ready is None
    assert "Could not read which version is installed" in caplog.text


# ── When it goes in ──────────────────────────────────────────────────────────


def test_a_version_is_not_put_in_place_while_a_look_is_under_way(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A look has Velopack for as long as its fetch takes, which can be
    half an hour. A version put in place behind it would wait that long,
    with the daemon stopped for it. So it is not begun: asked without
    waiting, and put off as after a daemon's no."""
    source, clock = _Source("0.12.1"), _Clock()
    source.waiting = Fetched("0.12.2")
    looking = _updates(source, clock)
    looking.ready = Fetched("0.12.2")
    seen: list[Any] = []
    caplog.set_level(logging.INFO)

    def during() -> None:
        with looking.no_look_meanwhile() as free:
            seen.append(free)
        seen.append(looking.put_in_place(ARGUMENTS))
        seen.append(list(source.handed_over))
        seen.append(looking.due(True))

    source.during_a_look(during)
    looking.look()

    assert seen == [False, False, [], False], "asked, refused, nothing handed over, put off"
    assert "Version 0.12.2 waits: the app is looking for a newer one right now" in caplog.text
    assert "could not be put in place" not in caplog.text, "put off, and not a try that failed"
    # Tried again as after the daemon said the computer is in use, and not
    # six hours on.
    clock.now += ASK_AGAIN_SECONDS - 1
    assert not looking.due(True)
    clock.now += 1
    assert looking.due(True)
    assert ASK_AGAIN_SECONDS < TRY_AGAIN_SECONDS / 100
    # With the look over, it goes in.
    with looking.no_look_meanwhile() as free:
        assert free is True
    assert looking.put_in_place(ARGUMENTS) is True
    assert source.handed_over == [("0.12.2", ARGUMENTS)]


def test_no_look_starts_while_a_version_is_being_put_in_place() -> None:
    """From before the daemon is asked to stop until the version was
    handed over or was not. A look that came due meanwhile is made once
    that is over, and not six hours later."""
    source, clock = _Source("0.12.1"), _Clock()
    source.waiting = Fetched("0.12.2")
    looking = _updates(source, clock)
    looking.ready = Fetched("0.12.2")
    clock.now += FIRST_LOOK_SECONDS

    with looking.no_look_meanwhile() as free:
        assert free is True
        looking.tick()
        looking.look()
        assert source.looked == 0
        # Nor does the version wait for itself.
        assert looking.put_in_place(ARGUMENTS) is True
        looking.tick()
        assert source.looked == 0

    looking.tick()
    assert source.looked == 1


def test_a_look_that_lost_its_turn_to_a_version_going_in_is_made_once_that_is_over() -> None:
    """A look is a thread of its own, and the next one is put about six
    hours off when it is started. A version that began to be put in place
    before that thread ran (the same tick starts both, and so can the
    menu) had the lock first: the look returned, having looked at nothing,
    and where the daemon then said no, the next was six hours away."""
    source, clock = _Source("0.12.1"), _Clock()
    handed: list[Callable[[], None]] = []
    looking = _updates(source, clock, in_a_thread=handed.append)
    looking.ready = Fetched("0.12.2")
    clock.now += FIRST_LOOK_SECONDS

    looking.tick()
    assert len(handed) == 1
    with looking.no_look_meanwhile() as free:
        assert free is True
        handed[0]()
        assert source.looked == 0
        # None is started while the version is being put in place.
        looking.tick()
        assert len(handed) == 1

    # Nothing was handed over: the daemon said that this computer is in use.
    clock.now += 1
    looking.tick()
    assert len(handed) == 2
    handed[1]()
    assert source.looked == 1
    # And from that one on, a few times a day as before.
    clock.now += LOOK_SECONDS - 1
    looking.tick()
    assert len(handed) == 2
    clock.now += 1
    looking.tick()
    assert len(handed) == 3


def test_what_is_handed_over_is_what_is_fetched_at_that_moment(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Asked of Velopack after the wait for the app's other programs, and
    not taken from what the app knew before: a look that fetched a later
    version has taken the package of the one before it away, and that one
    can no longer go in."""
    source, clock = _Source("0.12.1"), _Clock()
    source.waiting = Fetched("0.12.2", "the package of 0.12.2")
    still = [["autogpt-shim.exe (process 4242)"], []]

    def others() -> list[str]:
        # While the daemon that was just stopped is waited for.
        source.waiting = Fetched("0.12.3", "the package of 0.12.3")
        return still.pop(0)

    handed: list[Any] = []
    source.put_in_place = lambda fetched, arguments: handed.append(fetched.package)  # type: ignore[method-assign]
    looking = _updates(source, clock, others=others, sleep=_slept(clock))
    looking.ready = Fetched("0.12.2", "the package of 0.12.2")
    caplog.set_level(logging.INFO)

    assert looking.put_in_place(ARGUMENTS) is True

    assert handed == ["the package of 0.12.3"] and still == []
    assert looking.ready == Fetched("0.12.3")
    assert "Version 0.12.3 was fetched since, and is put in place and not 0.12.2" in caplog.text


@pytest.mark.parametrize("fetched", [None, "0.12.1", "0.12.0", "not-a-version"])
def test_a_version_whose_package_is_no_longer_there_is_not_handed_over(
    fetched: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    """Nothing fetched any more, or nothing that is newer than what is
    installed: the menu stops offering it, and the next look fetches
    again."""
    source = _Source("0.12.1")
    source.waiting = Fetched(fetched) if fetched else None
    looking = _updates(source)
    looking.ready = Fetched("0.12.2")

    assert looking.put_in_place(ARGUMENTS) is False

    assert source.handed_over == [] and looking.ready is None
    assert (
        "Version 0.12.2 could not be put in place: its package is no longer among what was "
        "fetched"
    ) in caplog.text


def test_what_waits_goes_in_when_the_computer_is_free_and_not_before() -> None:
    source = _Source()
    source.offers = Fetched("0.12.2")
    looking = _updates(source)

    assert not looking.due(True), "nothing waits"
    looking.look()

    assert not looking.due(False)
    assert looking.due(True)
    assert looking.put_in_place(ARGUMENTS) is True
    assert source.handed_over == [("0.12.2", ARGUMENTS)]


def test_an_update_velopack_refuses_is_logged_and_not_tried_at_every_tick(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source, clock = _Source(), _Clock()
    source.offers = Fetched("0.12.2")
    source.refuses = RuntimeError("Package does not exist on disk")
    looking = _updates(source, clock)
    looking.look()

    assert looking.put_in_place(ARGUMENTS) is False

    assert "Version 0.12.2 could not be put in place: Package does not exist" in caplog.text
    # It still waits, for a person to choose and for a later try.
    assert looking.ready == Fetched("0.12.2")
    assert not looking.due(True)
    clock.now += TRY_AGAIN_SECONDS - 1
    assert not looking.due(True)
    clock.now += 1
    assert looking.due(True)


def test_with_nothing_waiting_nothing_is_handed_over() -> None:
    source = _Source()

    assert _updates(source).put_in_place(ARGUMENTS) is False
    assert source.handed_over == []


def _slept(clock: _Clock) -> Callable[[float], None]:
    def sleep(seconds: float) -> None:
        clock.now += seconds

    return sleep


def test_nothing_is_handed_over_while_another_program_of_the_app_runs_from_its_folder(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The updater ends every program it finds in the app's folder,
    whatever that program is in the middle of. They are waited for a
    while, and with one still there the version waits."""
    source, clock = _Source(), _Clock()
    source.offers = Fetched("0.12.2")
    looked: list[float] = []

    def others() -> list[str]:
        looked.append(clock.now)
        return ["autogpt-shim.exe (process 4242)", "cua-driver.exe (process 4250)"]

    looking = _updates(source, clock, others=others, sleep=_slept(clock))
    looking.look()
    began = clock.now

    assert looking.put_in_place(ARGUMENTS) is False

    assert source.handed_over == []
    assert (
        "Version 0.12.2 could not be put in place: still running from the app's folder: "
        "autogpt-shim.exe (process 4242), cua-driver.exe (process 4250)"
    ) in caplog.text
    # Looked at again and again for the whole wait, and no longer.
    assert len(looked) > 2 and looked[-1] - began == updates.ALONE_SECONDS
    assert 5 <= updates.ALONE_SECONDS <= 60
    # It still waits, for a person to choose and for a later try.
    assert looking.ready == Fetched("0.12.2") and not looking.due(True)
    clock.now += TRY_AGAIN_SECONDS
    assert looking.due(True)


def test_a_program_that_ends_while_it_is_waited_for_doesnt_hold_the_version() -> None:
    """A daemon that was just stopped, and what it had started."""
    source, clock = _Source(), _Clock()
    source.offers = Fetched("0.12.2")
    still = [["autogpt-shim.exe (process 4242)"], ["autogpt-shim.exe (process 4242)"], []]
    looking = _updates(source, clock, others=lambda: still.pop(0), sleep=_slept(clock))
    looking.look()

    assert looking.put_in_place(ARGUMENTS) is True

    assert source.handed_over == [("0.12.2", ARGUMENTS)] and still == []


def test_a_list_of_programs_that_cant_be_made_hands_nothing_over(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No list is not "none are running"."""
    source = _Source()
    source.offers = Fetched("0.12.2")

    def others() -> list[str]:
        raise OSError("the processes could not be listed")

    looking = _updates(source, others=others)
    looking.look()

    assert looking.put_in_place(ARGUMENTS) is False
    assert source.handed_over == []
    assert "could not be put in place: the processes could not be listed" in caplog.text


def test_the_programs_looked_for_are_those_in_the_folder_setup_installed_into(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`current` holds the build, and the folder above it the updater and
    the starter as well: the updater ends what runs from any of it. This
    program itself is left out."""
    program = tmp_path / "AutoGPTLocalPC" / "current" / "autogpt-tray.exe"
    program.parent.mkdir(parents=True)
    program.write_bytes(b"")
    package = _package()
    _as_installed(monkeypatch, package, "autogpt-platform-beta-v0.12.1")
    monkeypatch.setattr(sys, "executable", str(program))
    asked: list[tuple[str, int]] = []

    def running_from(folder: str, *, but: int) -> list[str]:
        asked.append((folder, but))
        return ["autogpt-shim.exe (process 4242)"]

    from autogpt_local_executor.tray import windows

    monkeypatch.setattr(windows, "programs_running_from", running_from)
    monkeypatch.setattr(updates, "ALONE_SECONDS", 0.0)
    looking = updates.installed()
    assert looking is not None
    looking.ready = Fetched("0.12.2")
    package.made[0].on_disk = SimpleNamespace(Version="0.12.2")

    assert packaged.installed_in() == str((tmp_path / "AutoGPTLocalPC").resolve())
    assert looking.put_in_place(ARGUMENTS) is False
    assert asked == [(packaged.installed_in(), os.getpid())]
    assert not [call for call in package.made[0].calls if call[0] == "apply"]


# ── At the app's start ───────────────────────────────────────────────────────


def test_a_version_fetched_before_the_app_ended_goes_in_at_the_next_start(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _Source("0.12.1")
    source.waiting = Fetched("0.12.2")
    caplog.set_level(logging.INFO)

    assert _updates(source).begin(ARGUMENTS, restarted=False) is True

    assert source.handed_over == [("0.12.2", ARGUMENTS)]
    assert "Putting version 0.12.2 in place, which was fetched earlier" in caplog.text


def test_a_start_with_nothing_fetched_goes_on_as_any_start() -> None:
    source = _Source()

    assert _updates(source).begin(ARGUMENTS, restarted=False) is False
    assert source.handed_over == []


def test_a_version_fetched_earlier_waits_at_the_start_while_a_daemon_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One that something else started, since the app has started none
    yet: a chat may be using the computer through it."""
    source = _Source("0.12.1")
    source.waiting = Fetched("0.12.2")
    looking = _updates(source)
    caplog.set_level(logging.INFO)

    assert looking.begin(ARGUMENTS, restarted=False, daemon_runs=True) is False

    assert source.handed_over == []
    assert looking.ready == Fetched("0.12.2"), "the menu offers it"
    assert "Version 0.12.2 is fetched" in caplog.text
    assert "is running, so it is not put in place now" in caplog.text


def test_an_update_that_didnt_go_in_is_not_handed_over_again_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The updater starts the app again whether or not the new version went
    in. Where it didn't, the package still waits, and an app that handed it
    over again at this start would start and end without end."""
    source, clock = _Source("0.12.1"), _Clock()
    source.waiting = Fetched("0.12.2")
    looking = _updates(source, clock)

    assert looking.begin(ARGUMENTS, restarted=True) is False

    assert source.handed_over == []
    assert "Version 0.12.2 is fetched and could not be put in place" in caplog.text
    assert looking.ready == Fetched("0.12.2"), "the menu still offers it"
    assert not looking.due(True)
    clock.now += TRY_AGAIN_SECONDS
    assert looking.due(True)


def test_after_an_update_the_log_says_which_version_this_is(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    assert _updates(_Source("0.12.2")).begin(ARGUMENTS, restarted=True) is False

    assert "Updated: this is version 0.12.2" in caplog.text


def test_a_start_where_velopack_cant_say_what_was_fetched_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _Source()
    source.fetched = lambda: (_ for _ in ()).throw(OSError("packages: access denied"))  # type: ignore[method-assign]

    assert _updates(source).begin(ARGUMENTS, restarted=False) is False
    assert "Could not look at what was fetched: packages: access denied" in caplog.text


def test_a_start_after_the_updater_where_what_was_fetched_cant_be_read_doesnt_say_updated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The updater starts the app again whether or not the version went
    in. Where Velopack can't say what still waits, which of the two it was
    is not known: the log, which is where a person looks for why an update
    failed, said "Updated" with the version that was there before."""
    caplog.set_level(logging.INFO)
    source = _Source("0.12.1")
    source.fetched = lambda: (_ for _ in ()).throw(OSError("packages: access denied"))  # type: ignore[method-assign]

    assert _updates(source).begin(ARGUMENTS, restarted=True) is False

    assert "Could not look at what was fetched: packages: access denied" in caplog.text
    assert "Updated" not in caplog.text


# ── Velopack's package, as it is called ──────────────────────────────────────


class _Manager:
    """Velopack's UpdateManager, writing down what it is asked."""

    def __init__(self, source: Any = None, options: Any = None) -> None:
        self.source, self.options = source, options
        self.calls: list[tuple[Any, ...]] = []
        self.offers: Any = None
        self.on_disk: Any = None
        self.portable = False

    def get_current_version(self) -> str:
        return "0.12.1"

    def get_is_portable(self) -> bool:
        return self.portable

    def get_update_pending_restart(self) -> Any:
        return self.on_disk

    def check_for_updates(self) -> Any:
        self.calls.append(("check",))
        return self.offers

    def download_updates(self, info: Any) -> None:
        self.calls.append(("download", info))
        self.on_disk = info.TargetFullRelease

    def wait_exit_then_apply_updates(self, *given: Any) -> None:
        self.calls.append(("apply", *given))


def _entry(version: str, **changed: Any) -> Any:
    """A feed's entry for the whole package of `version`, as the packer
    makes one."""
    entry: dict[str, Any] = {
        "PackageId": "AutoGPTLocalPC",
        "Version": version,
        "Type": "Full",
        "FileName": f"AutoGPTLocalPC-{version}-win-x64-full.nupkg",
        "SHA1": "ab" * 20,
        "SHA256": "3cc2" * 16,
        "Size": 51_000_000,
    }
    return SimpleNamespace(**{**entry, **changed})


def _package(manager: _Manager | None = None, **more: Any) -> Any:
    made: list[_Manager] = []

    def update_manager(source: Any = None, options: Any = None) -> _Manager:
        new = manager or _Manager()
        new.source, new.options = source, options
        made.append(new)
        return new

    class App:
        ran: list[bool] = []

        def set_auto_apply_on_startup(self, apply: bool) -> App:
            self.apply = apply
            return self

        def run(self) -> None:
            App.ran.append(self.apply)

    package = SimpleNamespace(
        UpdateManager=update_manager,
        UpdateInfo=lambda target, deltas, downgrade, base: SimpleNamespace(
            TargetFullRelease=target, DeltasToTarget=deltas, IsDowngrade=downgrade, BaseRelease=base
        ),
        UpdateOptions=lambda downgrade, deltas, channel: SimpleNamespace(
            AllowVersionDowngrade=downgrade, MaximumDeltasBeforeFallback=deltas, channel=channel
        ),
        HttpSource=lambda url, options: SimpleNamespace(url=url, options=options),
        HttpOptions=lambda headers, timeout: SimpleNamespace(headers=headers, timeout=timeout),
        App=App,
        made=made,
    )
    for name, value in more.items():
        setattr(package, name, value)
    return package


def test_only_the_whole_package_is_fetched_whatever_the_feed_lists() -> None:
    """A part-package is made against the release before it. Laid over the
    package of a computer two releases behind, Velopack would put the two
    together without a check that they fit, and the result is not checked
    against the feed either. The whole package is."""
    manager = _Manager()
    whole = _entry("0.12.3")
    part = SimpleNamespace(Version="0.12.3", FileName="AutoGPTLocalPC-0.12.3-win-x64-delta.nupkg")
    manager.offers = SimpleNamespace(
        TargetFullRelease=whole,
        DeltasToTarget=[part],
        BaseRelease=SimpleNamespace(Version="0.12.1"),
        IsDowngrade=False,
    )

    found = Velopack(_package(), manager).look()

    assert found == Fetched("0.12.3")
    assert found is not None and found.package is whole
    (asked,) = (call[1] for call in manager.calls if call[0] == "download")
    assert asked.TargetFullRelease is whole
    assert asked.DeltasToTarget == [] and asked.BaseRelease is None
    assert asked.IsDowngrade is False


def test_a_look_that_finds_nothing_fetches_nothing() -> None:
    manager = _Manager()

    assert Velopack(_package(), manager).look() is None
    assert manager.calls == [("check",)]


_NAME = "AutoGPTLocalPC-0.12.3-win-x64-full.nupkg"


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        # Velopack joins the name to the address the feed came from, and to
        # the app's folder of packages: each of these would take the fetch,
        # or the file, somewhere else.
        ({"FileName": f"https://elsewhere.example.test/{_NAME}"}, "its file is named"),
        ({"FileName": f"//elsewhere.example.test/{_NAME}"}, "its file is named"),
        ({"FileName": f"../{_NAME}"}, "its file is named"),
        ({"FileName": f"..\\..\\Start Menu\\{_NAME}"}, "its file is named"),
        ({"FileName": f"C:\\Users\\Public\\{_NAME}"}, "its file is named"),
        ({"FileName": f"/{_NAME}"}, "its file is named"),
        ({"FileName": f"packages/{_NAME}"}, "its file is named"),
        # Not this app's package of that version.
        ({"FileName": "AutoGPTLocalPC-0.12.4-win-x64-full.nupkg"}, "its file is named"),
        ({"FileName": "AutoGPTLocalPC-0.12.3-win-x64-delta.nupkg"}, "its file is named"),
        ({"FileName": "AutoGPTLocalPC-0.12.3-win-arm64-full.nupkg"}, "its file is named"),
        ({"FileName": "AnotherApp-0.12.3-win-x64-full.nupkg"}, "its file is named"),
        ({"FileName": _NAME.upper()}, "its file is named"),
        ({"FileName": _NAME + " "}, "its file is named"),
        ({"FileName": ""}, "its file is named"),
        ({"FileName": None}, "its file is named"),
        ({"Version": "newest"}, "its version is 'newest'"),
        ({"Version": "0.12.3/../../x", "FileName": "x"}, "its version is"),
        ({"Version": None}, "its version is None"),
        # With no SHA-256, Velopack holds the file to the feed's SHA-1 alone.
        ({"SHA256": ""}, "its SHA-256 is ''"),
        ({"SHA256": "3cc2" * 10}, "not 64 hex digits"),
        ({"SHA256": "3cc2" * 15 + "3cc"}, "not 64 hex digits"),
        ({"SHA256": "3cc2" * 16 + "0"}, "not 64 hex digits"),
        ({"SHA256": "zzzz" * 16}, "not 64 hex digits"),
        ({"SHA256": None}, "its SHA-256 is None"),
        ({"Size": 0}, "its size is 0"),
        ({"Size": -5}, "its size is -5"),
        ({"Size": None}, "its size is None"),
        ({"Size": True}, "its size is True"),
        ({"Size": "51000000"}, "its size is '51000000'"),
    ],
)
def test_a_feeds_entry_that_is_not_as_the_packer_makes_them_is_not_fetched(
    changed: dict[str, Any], why: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Checked before anything is asked for: one line in the log, and the
    next look tries again."""
    manager = _Manager()
    entry = _entry("0.12.3", **changed)
    manager.offers = SimpleNamespace(
        TargetFullRelease=entry, DeltasToTarget=[], BaseRelease=None, IsDowngrade=False
    )
    looking = Updates(Velopack(_package(), manager), looks=False)

    looking.look()

    assert updates.unlike_ours(entry) is not None and why in str(updates.unlike_ours(entry))
    assert manager.calls == [("check",)], "nothing was fetched"
    assert looking.ready is None
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "Could not look for an update: the feed's entry is not one this app's" in caplog.text
    assert why in caplog.text and "so nothing was fetched" in caplog.text
    assert len(caplog.text.splitlines()) == 1


@pytest.mark.parametrize("version", ["0.12.3", "1.0.0", "0.0.2-check.4", "0.0.1-dev.7"])
def test_an_entry_as_the_packer_makes_them_is_fetched(version: str) -> None:
    manager = _Manager()
    entry = _entry(version)
    manager.offers = SimpleNamespace(
        TargetFullRelease=entry, DeltasToTarget=[], BaseRelease=None, IsDowngrade=False
    )

    assert updates.unlike_ours(entry) is None
    assert updates.unlike_ours(_entry(version, SHA256="AB" * 32)) is None
    assert Velopack(_package(), manager).look() == Fetched(version)
    assert [call[0] for call in manager.calls] == ["check", "download"]


def test_what_a_feed_gave_is_logged_on_one_line_and_not_at_length() -> None:
    said = updates.unlike_ours(_entry("0.12.3", FileName="a\n" + "b" * 5000))

    assert said is not None and "\n" not in said and len(said) < 250


def test_the_updater_is_handed_the_package_with_no_window_and_the_apps_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As Windows' updater is: a Mac's is handed one word more (below).
    monkeypatch.setattr(sys, "platform", "win32")
    manager = _Manager()
    manager.on_disk = SimpleNamespace(Version="0.12.2")
    velopack = Velopack(_package(), manager)

    waiting = velopack.fetched()
    assert waiting == Fetched("0.12.2")
    velopack.put_in_place(waiting, ARGUMENTS)  # type: ignore[arg-type]

    # Silent, and starts the app again, with the options it was started with.
    assert manager.calls == [("apply", manager.on_disk, True, True, ARGUMENTS)]
    assert velopack.version() == "0.12.1"


def test_the_updater_is_never_made_to_wait_for_a_look() -> None:
    """A look has Velopack's turn for the whole of its fetch. A version
    handed over meanwhile is refused at once, and not held until the
    fetch is over: by then the look has replaced it."""
    manager = _Manager()
    manager.on_disk = SimpleNamespace(Version="0.12.2")
    velopack = Velopack(_package(), manager)
    waiting = velopack.fetched()
    assert waiting is not None
    came_to: list[Any] = []

    def hand_over() -> None:
        try:
            velopack.put_in_place(waiting, ARGUMENTS)
        except Exception as exc:
            came_to.append(exc)
        else:
            came_to.append("handed over")

    def fetching() -> None:
        handing = threading.Thread(target=hand_over, daemon=True)
        handing.start()
        handing.join(10)
        came_to.append("still waiting" if handing.is_alive() else "answered at once")

    manager.check_for_updates = fetching  # type: ignore[method-assign]

    assert velopack.look() is None

    refused, when = came_to
    assert when == "answered at once"
    assert isinstance(refused, RuntimeError)
    assert str(refused) == "a look for a newer version is under way"
    assert not [call for call in manager.calls if call[0] == "apply"]
    # With no look under way it is handed over, and the turn is let go of.
    velopack.put_in_place(waiting, ARGUMENTS)
    velopack.put_in_place(waiting, ARGUMENTS)
    assert [call[0] for call in manager.calls] == ["apply", "apply"]


def test_velopacks_calls_are_made_one_at_a_time() -> None:
    """Its package refuses a second call while a fetch is under way."""
    manager = _Manager()
    velopack = Velopack(_package(), manager)
    seen: list[bool] = []
    manager.check_for_updates = lambda: seen.append(velopack._one_at_a_time.locked())  # type: ignore[method-assign]
    manager.get_update_pending_restart = lambda: seen.append(velopack._one_at_a_time.locked())  # type: ignore[method-assign]

    velopack.look()
    velopack.fetched()

    assert seen == [True, True]


# ── Where Setup installed it, and nowhere else ───────────────────────────────


def _as_installed(monkeypatch: pytest.MonkeyPatch, package: Any, release: str | None) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(packaged, "is_packaged", lambda: True)
    monkeypatch.setattr(packaged, "release", lambda: release)
    monkeypatch.setattr(updates.importlib, "import_module", lambda name: package)


def test_a_run_from_source_is_not_kept_up_to_date(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    asked: list[str] = []
    monkeypatch.setattr(updates.importlib, "import_module", asked.append)

    assert not packaged.is_packaged()
    assert updates.installed() is None
    assert asked == [], "Velopack's package is not even looked for"


@pytest.mark.skipif(sys.platform == "win32", reason="the other OSes")
def test_no_os_but_windows_has_any_of_this(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packaged, "is_packaged", lambda: True)
    asked: list[str] = []
    monkeypatch.setattr(updates.importlib, "import_module", asked.append)

    assert updates.installed("https://updates.example.test/") is None
    assert asked == []


def test_a_build_without_velopacks_package_is_not_kept_up_to_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_package(name: str) -> Any:
        raise ImportError(name)

    _as_installed(monkeypatch, None, "autogpt-platform-beta-v0.12.1")
    monkeypatch.setattr(updates.importlib, "import_module", no_package)

    assert updates.installed() is None


def test_the_download_unpacked_by_hand_is_not_kept_up_to_date(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Velopack finds no install around the program, and says so. No look
    is made, and Velopack's own start, which would say the same as an
    error in the log at every start, is not run."""

    def not_installed(source: Any = None, options: Any = None) -> Any:
        raise RuntimeError("This application is not properly installed: Could not auto-locate")

    package = _package(UpdateManager=not_installed)
    _as_installed(monkeypatch, package, "autogpt-platform-beta-v0.12.1")
    caplog.set_level(logging.INFO)

    assert updates.installed() is None
    assert package.App.ran == []
    assert "Not installed by Setup, so not kept up to date" in caplog.text
    assert [record.levelname for record in caplog.records] == ["INFO"]


def test_an_install_of_setups_that_velopack_cant_be_set_up_for_is_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """Every failure to set Velopack up read as "the download unpacked by
    hand", at the level of a note. A call of ours that its package doesn't
    take would then have switched updates off in every installed app with
    nothing to show for it. Where Setup's updater is beside the app, it is
    a warning that says the app is not kept up to date, and why."""

    def a_call_it_doesnt_take(source: Any = None, options: Any = None) -> Any:
        raise TypeError("UpdateManager() takes 1 positional argument but 2 were given")

    package = _package(UpdateManager=a_call_it_doesnt_take)
    _as_installed(monkeypatch, package, "autogpt-platform-beta-v0.12.1")
    (tmp_path / "Update.exe").write_bytes(b"")
    monkeypatch.setattr(packaged, "installed_in", lambda: str(tmp_path))
    caplog.set_level(logging.INFO)

    assert updates.installed() is None
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "not kept up to date" in caplog.text and "TypeError" in caplog.text
    assert "Not installed by Setup" not in caplog.text


def test_a_copy_that_runs_without_being_installed_is_not_kept_up_to_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _Manager()
    manager.portable = True
    _as_installed(monkeypatch, _package(manager), "autogpt-platform-beta-v0.12.1")

    assert updates.installed() is None


def test_an_app_a_release_installed_looks_at_the_newest_platform_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the address the install scripts take their downloads from, as
    plain files: GitHub's own list of releases is not asked, which answers
    a computer only so many times an hour."""
    package = _package()
    _as_installed(monkeypatch, package, "autogpt-platform-beta-v0.12.1")

    looking = updates.installed()

    assert looking is not None and looking._looks and looking.version == "0.12.1"
    (manager,) = package.made
    assert manager.source.url == (
        "https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/"
    )
    assert manager.source.url == updates.RELEASES
    # A connection that stalls is given up, not waited on for good.
    assert 0 < manager.source.options.timeout <= 60 * 60 * 1000
    assert manager.options.AllowVersionDowngrade is False
    # Velopack's own start is run, and puts nothing in place by itself.
    assert package.App.ran == [False]


def test_a_build_for_no_release_looks_nowhere_unless_told_where(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pull request's build that looked at the newest release would be
    replaced by it, unasked, under whoever is trying the build."""
    package = _package()
    _as_installed(monkeypatch, package, None)

    looking = updates.installed()

    assert looking is not None and not looking._looks
    assert updates.source_of(None) is None
    assert updates.source_of("") is None

    told = updates.installed(r"C:\feed\release-2")
    assert told is not None and told._looks
    assert package.made[-1].source == r"C:\feed\release-2"


def test_the_setting_names_another_place_to_look(monkeypatch: pytest.MonkeyPatch) -> None:
    package = _package()
    _as_installed(monkeypatch, package, "autogpt-platform-beta-v0.12.1")

    updates.installed("https://updates.example.test/next/")
    updates.installed(r"D:\a\feed")

    assert package.made[0].source.url == "https://updates.example.test/next/"
    # A folder is handed on as it is, for Velopack to read files from.
    assert package.made[1].source == r"D:\a\feed"


# What is not an https address is handed to Velopack as it is, and Velopack
# reads an address wherever it can: with one slash after the scheme or with
# none, with backslashes for slashes, and with a tab or a line break
# anywhere in it.
_AN_ADDRESS_TO_VELOPACK = [
    "http://updates.example.test/",
    "HTTP://127.0.0.1:8000/",
    "http:/updates.example.test/feed/",
    "http:updates.example.test/feed/",
    "HTTP:updates.example.test",
    "Http:/updates.example.test",
    "http:\\\\updates.example.test\\feed",
    # https, and still not an address the app would fetch from as one: it
    # would go to Velopack as a folder, with none of the app's limits.
    "https:/updates.example.test/feed/",
    "https:updates.example.test/feed/",
    "HTTPS:\\\\updates.example.test\\feed",
]
_NOT_HTTPS = [
    *_AN_ADDRESS_TO_VELOPACK,
    "https:",
    "ftp://updates.example.test/",
    "ftp:updates.example.test",
    "file:///C:/feed",
    "file:C:/feed",
    "ws://updates.example.test/",
    "h2-x.y+z:feed",
]
_WITH_A_CONTROL_CHARACTER = [
    "ht\ttp://updates.example.test/",
    "h\nttp://updates.example.test/feed/",
    "http\r://updates.example.test/",
    "\x00http://updates.example.test/",
    "\x1bhttp://updates.example.test/",
    "https://updates.example.test/\tfeed/",
    "C:\\feed\x7f",
]
_FOLDERS = [
    r"C:\Users\me\feed",
    r"C:\Users\A Name\try an update",
    "c:/feed",
    "C:feed",
    "D:",
    r"\\server\share\feed",
    r"\\?\C:\feed",
    "feed",
    "./feed/a:b",
    "../http:/x",
    "/srv/feed",
    "/srv/http://x",
    "1http://x",
    "~/feed",
]


def _an_address_to_velopack(value: str) -> bool:
    """Whether Velopack 1.2.161 could fetch from `value` over http or https
    where it is handed it as it is (AutoSource.is_http_url, which asks the
    `url` library): spaces and control characters at its ends are dropped,
    then every tab and line break, and what begins with a scheme and a
    colon has that scheme. (Of what begins so, the library refuses a few,
    one with no host among them: this says yes to those as well.)"""
    read = re.sub(r"[\t\n\r]", "", value.strip("".join(map(chr, range(33)))))
    scheme = re.match(r"([A-Za-z][A-Za-z0-9+.-]*):", read)
    return scheme is not None and scheme[1].lower() in ("http", "https")


@pytest.mark.parametrize("value", _NOT_HTTPS)
def test_an_address_that_does_not_start_with_https_is_refused_as_a_setting(value: str) -> None:
    """A package fetched over plain http would be checked against a feed
    that came the same way. With the two slashes or without: Velopack
    reads `http:/host/feed/` and `http:host/feed/` as http addresses."""
    with pytest.raises(ValueError, match="must start with https://"):
        ShimConfig(update_source=value)
    with pytest.raises(ValueError, match="must start with https://"):
        ShimConfig(update_source=f"  {value}  ")


@pytest.mark.parametrize("value", _WITH_A_CONTROL_CHARACTER)
def test_a_setting_with_a_control_character_in_it_is_refused(value: str) -> None:
    """Velopack drops a tab or a line break wherever it stands in an
    address, so one in the scheme would hide an address from the app."""
    with pytest.raises(ValueError, match="no control character"):
        ShimConfig(update_source=value)


@pytest.mark.parametrize("value", _FOLDERS)
def test_a_drive_letter_and_any_other_path_is_a_folder(value: str) -> None:
    assert ShimConfig(update_source=value).update_source == value
    assert not _an_address_to_velopack(value), "and Velopack reads it as a folder too"


def test_nothing_the_setting_takes_for_a_folder_is_an_address_to_velopack() -> None:
    """Whatever is not an https:// address goes to Velopack as it is, to
    read files from. Nothing of that may be something Velopack would fetch
    from over http instead."""
    assert all(_an_address_to_velopack(value) for value in _AN_ADDRESS_TO_VELOPACK)
    scheme_and_rest = [
        f"{scheme}{colon}{rest}"
        for scheme in ("http", "https", "HTTP", "hTtPs", "h\tttp", " http", "\x0bhttps", "c", "ab")
        for colon in (":", "\t:", ":\n", "")
        for rest in ("//host/feed/", "/host/feed/", "host/feed/", "\\\\host\\feed", "")
    ]
    taken_for_a_folder = []
    for value in [*scheme_and_rest, *_NOT_HTTPS, *_WITH_A_CONTROL_CHARACTER, *_FOLDERS]:
        try:
            kept = ShimConfig(update_source=value).update_source
        except ValueError:
            continue
        if kept is not None and not kept.lower().startswith("https://"):
            taken_for_a_folder.append(kept)

    assert len(taken_for_a_folder) > len(_FOLDERS)
    assert [value for value in taken_for_a_folder if _an_address_to_velopack(value)] == []


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("https://updates.example.test/next/", "https://updates.example.test/next/"),
        ("  HTTPS://updates.example.test/  ", "HTTPS://updates.example.test/"),
        (r"C:\Users\me\feed", r"C:\Users\me\feed"),
        ("  C:\\feed\n", "C:\\feed"),
        ("/srv/feed", "/srv/feed"),
        ("", None),
        ("   ", None),
        (None, None),
    ],
)
def test_the_setting_takes_a_folder_or_an_https_address(
    value: str | None, kept: str | None
) -> None:
    assert ShimConfig(update_source=value).update_source == kept


def test_the_setting_is_read_as_the_others_are(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOGPT_SHIM_UPDATE_SOURCE", "https://updates.example.test/")

    assert ShimConfig().update_source == "https://updates.example.test/"
    assert ShimConfig.model_fields["update_source"].default is None


# ── On a Mac ─────────────────────────────────────────────────────────────────


def _as_a_macs_app(
    monkeypatch: pytest.MonkeyPatch, package: Any, tmp_path: Path, *, updater: bool = True
) -> Path:
    """This process as the menu bar's program of an app the installer put
    in the account's Applications folder: the app."""
    app = tmp_path / "Applications" / "AutoGPT.app"
    program = app / "Contents" / "MacOS" / "AutoGPT"
    program.parent.mkdir(parents=True)
    program.write_bytes(b"")
    if updater:
        (program.parent / updates.MAC_UPDATER).write_bytes(b"")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "executable", str(program))
    monkeypatch.setattr(packaged, "is_packaged", lambda: True)
    monkeypatch.setattr(packaged, "release", lambda: "autogpt-platform-beta-v0.12.1")
    monkeypatch.setattr(updates.importlib, "import_module", lambda name: package)
    return app


def test_a_macs_app_with_the_updater_inside_keeps_itself_up_to_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Velopack calls every Mac's app a download that is not installed
    (`get_is_portable`), also one its own packer made: on a Mac that is no
    sign of anything. The sign is that Velopack could be set up at all,
    which takes its updater and its note of the version inside the app."""
    manager = _Manager()
    manager.portable = True
    package = _package(manager)
    app = _as_a_macs_app(monkeypatch, package, tmp_path)

    looking = updates.installed()

    assert looking is not None and looking._looks and looking.version == "0.12.1"
    assert package.App.ran == [False], "and Velopack's own start put nothing in place"
    # The app is what the updater replaces, wherever it is.
    assert packaged.installed_in() == str(app.resolve())


def test_on_windows_a_download_that_is_not_installed_is_still_told_by_velopack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _Manager()
    manager.portable = True
    _as_installed(monkeypatch, _package(manager), "autogpt-platform-beta-v0.12.1")

    assert updates.installed() is None


def test_a_macs_command_line_folder_is_not_kept_up_to_date(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The download the terminal's install takes holds no app and nothing
    of Velopack's: its package is not even looked for."""
    program = tmp_path / "autogpt-shim-macos-arm64" / "autogpt-tray"
    program.parent.mkdir()
    program.write_bytes(b"")
    asked: list[str] = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "executable", str(program))
    monkeypatch.setattr(packaged, "is_packaged", lambda: True)
    monkeypatch.setattr(updates.importlib, "import_module", asked.append)

    assert updates.installed() is None
    assert asked == []


def test_the_app_on_linux_is_not_kept_up_to_date(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(packaged, "is_packaged", lambda: True)
    monkeypatch.setattr(updates.importlib, "import_module", asked.append)

    assert updates.installed() is None
    assert asked == []


def _cant_be_set_up(source: Any = None, options: Any = None) -> Any:
    raise RuntimeError("This application is not properly installed: Could not auto-locate")


def test_a_macs_app_as_the_build_alone_makes_it_is_not_kept_up_to_date(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """The app out of the build's own zip, unpacked by hand: no updater
    inside, and Velopack says so. A note, and no look."""
    package = _package(UpdateManager=_cant_be_set_up)
    _as_a_macs_app(monkeypatch, package, tmp_path, updater=False)
    caplog.set_level(logging.INFO)

    assert updates.installed() is None
    assert package.App.ran == []
    assert [record.levelname for record in caplog.records] == ["INFO"]


def test_a_macs_app_with_the_updater_inside_that_velopack_cant_be_set_up_for_is_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """The updater is among the app's own programs on a Mac, where the
    packer put it: an app that holds it and still is not kept up to date
    is said as that, and not as a download unpacked by hand."""
    package = _package(UpdateManager=_cant_be_set_up)
    _as_a_macs_app(monkeypatch, package, tmp_path)
    caplog.set_level(logging.INFO)

    assert updates.installed() is None
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "not kept up to date" in caplog.text


def test_the_programs_looked_for_on_a_mac_are_those_that_run_from_the_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The updater puts another app where this one is. The connection's
    program runs from inside it, and would run on from files that are
    gone. This program itself is left out."""
    package = _package()
    app = _as_a_macs_app(monkeypatch, package, tmp_path)
    asked: list[tuple[str, int]] = []

    def running_from(folder: str, *, but: int) -> list[str]:
        asked.append((folder, but))
        return [f"{folder}/Contents/MacOS/autogpt-shim (process 4242)"]

    from autogpt_local_executor.tray import macos

    monkeypatch.setattr(macos, "programs_running_from", running_from)
    monkeypatch.setattr(updates, "ALONE_SECONDS", 0.0)
    looking = updates.installed()
    assert looking is not None
    looking.ready = Fetched("0.12.2")
    package.made[0].on_disk = SimpleNamespace(Version="0.12.2")

    assert looking.put_in_place(ARGUMENTS) is False
    assert asked == [(str(app.resolve()), os.getpid())]
    assert not [call for call in package.made[0].calls if call[0] == "apply"]


def test_a_macs_updater_is_told_to_say_that_it_started_the_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Mac's updater starts the app through `open`, and macOS gives an
    app that is opened none of what the opener had: the variable Windows'
    updater sets never reaches the app. So the updater is handed one word
    more to start the app with, after the app's own options."""
    monkeypatch.setattr(sys, "platform", "darwin")
    manager = _Manager()
    manager.on_disk = SimpleNamespace(Version="0.12.2")
    velopack = Velopack(_package(), manager)

    waiting = velopack.fetched()
    assert waiting is not None
    velopack.put_in_place(waiting, ARGUMENTS)

    assert manager.calls == [
        ("apply", manager.on_disk, True, True, [*ARGUMENTS, updates.RESTARTED_OPTION])
    ]


def test_the_word_for_a_start_by_the_updater_is_given_once_and_on_a_mac_alone() -> None:
    word = updates.RESTARTED_OPTION

    assert word == "--after-update"
    assert updates.started_again_with(ARGUMENTS, "darwin") == [*ARGUMENTS, word]
    assert updates.started_again_with([word, *ARGUMENTS, word], "darwin") == [*ARGUMENTS, word]
    assert updates.started_again_with([], "darwin") == [word]
    # Windows' updater says it in the app's environment.
    assert updates.started_again_with(ARGUMENTS, "win32") == ARGUMENTS
    assert updates.started_again_with(ARGUMENTS, "linux") == ARGUMENTS
