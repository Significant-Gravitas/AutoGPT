"""A Mac's step for what macOS has to allow: when its window is up, what
it holds, and what its buttons do.

step.py has the words and the rows, macos_grants.py finds out what macOS
allows, and tray/macos.py draws what this says to show (`Shown`). Nothing
here calls into AppKit, so all of it runs, and is tested, on any OS.

The window comes by itself:

- at the first start, in the first window's own place: once Sign in was
  pressed (or OK, on a Mac that is signed in), that window stays, says
  where the sign-in stands, and goes on to the step when the Mac is
  connected (`take_over`);
- when the Mac connects and the step was never answered (a sign-in made
  from the menu, computer use turned on later);
- when the app starts and the step was up as it last ended: macOS quits
  and reopens an app whose screen recording was switched on;
- when something that worked is found taken back, at a start or later.

It goes when a person presses Not now or Done, or closes it. It is never
up with computer use turned off, and never for a connection the app did
not start (one from a terminal): what macOS allows that one is another
program's to ask for.

Each look at what macOS allows is a process of its own, made in a thread
here. While the window is up and something is left: every LOOK_SECONDS
for a while after a person did something at it, then less and less often
(`Walk._wait`). Otherwise once after the Mac connects and whenever the
connection says something new about computer use. What a look found is
taken up at the next tick, on the thread that draws.

No look made here by itself can have macOS put a question up: the
questions come from a row's button, in this run of the app. macOS has no
way to say what it allows of the folders without asking a person, so
between two starts the app goes by what macOS last answered, for the same
program, and after an update those rows are to be asked for again.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .. import local_state, macos_grants, packaged
from . import model, step
from .model import NOT_NOW, SIGN_IN_NOW, Asked, Doing, Facts
from .step import Found, Need

logger = logging.getLogger(__name__)

# How often macOS is asked while the window is up and something is left.
# Every LOOK_SECONDS for QUICK_LOOKS looks after a person last did
# something at it (a button, a switch turned on): a row changes by itself
# within two seconds of its switch. Then, as the connection's own look
# does, every SLOWER_SECONDS for SLOWER_LOOKS looks, and every
# SLOWEST_SECONDS from then on. Each look is a process started for it,
# and a window nobody is at is not worth one every two seconds. With
# every row done nothing is looked for. A look that could not be made is
# tried again after twice as long each time, up to LOOK_AGAIN_SECONDS.
LOOK_SECONDS = 2.0
QUICK_LOOKS = 60
SLOWER_SECONDS = 10.0
SLOWER_LOOKS = 60
SLOWEST_SECONDS = 60.0
LOOK_AGAIN_SECONDS = 60.0
# How long a sign-in that was chosen in the window may take to begin,
# before the window stops saying that it is under way. And how long the
# connection may take to say that it is signed in, after a sign-in that
# was made: its last word until then is that it is not.
SIGN_IN_BEGINS_SECONDS = 15.0
SIGNED_IN_SAID_SECONDS = 30.0
# How long after a person last did something at the window (pressed a
# button, switched something on) the app still takes one to be at it, and
# puts no version in place unasked. A window nobody is at holds nothing
# back: it comes back by itself after the app starts again.
ATTENDED_SECONDS = 10 * 60.0
# The file the app keeps what it remembers of the step in (step.Kept).
KEPT = "step.json"
# The connection's words for a permission of macOS's that is missing.
NOT_ALLOWED = model.MACOS_HAS_NOT_ALLOWED

_ASKS = {
    Need.CONTROL: macos_grants.ASK_CONTROL,
    Need.SEE: macos_grants.ASK_SEE,
    Need.FOLDERS: macos_grants.ASK_FOLDERS,
    Need.SCRIPTS: macos_grants.ASK_SCRIPTS,
}


@dataclass(frozen=True)
class Shown:
    """What the window holds: the step, with the picture where it has its
    proof, or the first start's window while the Mac signs in and
    connects (`asked`, with the sentence and the buttons for that
    moment)."""

    step: step.Step | None = None
    picture: bytes | None = None
    asked: Asked | None = None
    # Whether the window stands aside, at the screen's edge: once a row's
    # button was pressed, since System Settings and macOS's own question
    # come up in the middle of the screen, where the window was.
    aside: bool = False


class Walk:
    """`tick`, `pressed`, `want` and `take_over` are called on the thread
    that draws. Looks run in threads of their own."""

    def __init__(
        self,
        show: Callable[[Shown | None], None],
        *,
        own: Path,
        where: Path,
        sign_in: Callable[[], None] = lambda: None,
        driver: str | None = None,
        look: Callable[..., macos_grants.Looked | None] = macos_grants.look,
        open_settings: Callable[[str], bool] = macos_grants.open_settings,
        version: Callable[[], tuple[int, int]] = macos_grants.macos_version,
        program: Callable[[], str] = packaged.sealed_program,
        monotonic: Callable[[], float] = time.monotonic,
        in_a_thread: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self._show = show
        self._own, self._where = own, where
        self._sign_in = sign_in
        self._driver = driver
        self._look, self._open_settings, self._version_of = look, open_settings, version
        self._program_of = program
        # This program, as macOS tells programs apart, once the first look
        # has worked it out: what is kept is for one program.
        self._program: str | None = None
        self._monotonic = monotonic
        self._in_a_thread = in_a_thread or _in_a_thread
        self.kept = step.read(own / KEPT)
        # What the last look found, and what it could not tell is as the
        # look before had it. None until a look has come back.
        self.found: Found | None = None
        self._picture: bytes | None = None
        # Which of control and see the last proof was made for, and
        # whether one was asked for so that the window can come up.
        self._proved: tuple[bool, bool] | None = None
        self._proved_to_open = False
        self._version: tuple[int, int] | None = None
        self.up = False
        # The first start's window, while the walk holds it.
        self._first: Asked | None = None
        # A sign-in chosen in the window: when it was chosen, until it is
        # seen under way, and then whether it is.
        self._sign_in_chosen: float | None = None
        self._sign_in_under_way = False
        # When a sign-in was made that the connection has not said yet.
        self._sign_in_made: float | None = None
        self._wanted = False
        # What worked before and was found taken back.
        self.lost: frozenset[Need] = frozenset()
        self._looking = False
        # When the last look began.
        self._look_began: float | None = None
        # How long to wait after a look that could not be made.
        self._pace = LOOK_SECONDS
        # How many looks were made since a person last did something at
        # the window: what the pace goes by (_wait).
        self._looks = 0
        # The rows for the folders and for scripts that macOS has answered
        # for in this run, by a look their own button set off, and when:
        # until then no look goes near a folder or runs a script.
        self._answered: dict[Need, float] = {}
        # The connection's word about computer use at the last look.
        self._said_at_look: object = self
        self._asking: set[Need] = set()
        # What looks and asks found, for the next tick to take up.
        self._came = threading.Lock()
        self._results: list[Callable[[], None]] = []
        self._drawn: Shown | None = None
        self._commands = True
        self._ended = False
        # When a person last did something at the window.
        self._touched: float | None = None
        # Whether a row's button was pressed since the window came up.
        self._aside = False

    # ── What the tray asks ───────────────────────────────────────────────

    def take_over(self, asked: Asked, *, signing_in: bool) -> None:
        """The first start's window was answered with a button that goes
        on (Sign in, OK), and is still up: from here it is the walk's."""
        self._first, self.up = asked, True
        self._touch()
        if signing_in:
            self._sign_in_chosen = self._touched

    def signed_in(self, made: bool) -> None:
        """A sign-in ended, from any thread: `made`, or not finished. One
        that was made is not offered again while the connection is still
        to say so, and one that was not is offered again at once."""
        self._sign_in_chosen = None
        self._sign_in_made = self._monotonic() if made else None

    def want(self) -> None:
        """The menu's entry was chosen."""
        self._wanted = True
        self._touch()

    def _touch(self) -> None:
        """A person did something at the window, or it came up in front
        of them: they are taken to be at it, and macOS is asked at the
        quick pace again."""
        self._touched = self._monotonic()
        self._looks = 0

    def attended(self) -> bool:
        """Whether a person is at the window, as far as can be told: it is
        up, and something was done at it within ATTENDED_SECONDS."""
        touched = self._touched
        return self.up and touched is not None and self._monotonic() - touched < ATTENDED_SECONDS

    def left(self) -> tuple[Need, ...] | None:
        """The rows that are not done, or None while no look has said."""
        if self.found is None:
            return None
        return self._step().left

    def seen_in(self, facts: Facts) -> Facts:
        """`facts` with what the menu and the icon say of the step."""
        if not _on(facts):
            return facts
        left = self.left()
        return replace(
            facts,
            step_left=None if left is None else bool(left),
            step_lost=bool(self.lost),
        )

    def said(self) -> dict[str, Any] | None:
        """What the window holds, for a check without a mouse."""
        shown = self._drawn
        if shown is None:
            return None
        if shown.step is None:
            asked = shown.asked
            assert asked is not None
            lead = asked.window.lead if asked.window is not None else ""
            return {"heading": asked.heading, "lead": lead, "buttons": list(asked.buttons)}
        held = shown.step
        return {
            "heading": held.heading,
            "text": held.text,
            "rows": [
                {
                    "need": row.need.value,
                    "name": row.name,
                    "line": row.line,
                    "done": row.done,
                    "button": row.button,
                }
                for row in held.rows
            ],
            "buttons": list(held.buttons),
            "done_enabled": held.done_enabled,
            "proof": held.proof,
            "picture_bytes": len(shown.picture or b""),
        }

    def end(self) -> None:
        """The app is ending. What is kept stays as it is: a window that
        was up comes back at the next start."""
        self._ended = True

    def tick(self, facts: Facts) -> None:
        if self._ended:
            return
        self._take_what_came()
        state = facts.state
        on = _on(facts)
        connected = on and state is not None and state.connected
        self._commands = state.commands if state is not None and on else self._commands
        now = self._monotonic()
        if facts.doing is Doing.SIGNING_IN:
            self._sign_in_chosen, self._sign_in_under_way = None, True
        else:
            self._sign_in_under_way = False
            chosen = self._sign_in_chosen
            if chosen is not None and now - chosen >= SIGN_IN_BEGINS_SECONDS:
                self._sign_in_chosen = None

        if self._first is not None and not connected:
            if _wont_follow(facts):
                # Computer use is off by now, or a connection the app did
                # not start has this Mac: no step follows.
                self._first = None
                self._close()
                return
            self._draw(Shown(asked=self._waiting(self._first, facts)))
            return
        if self.up and not on:
            # Turned off while the window was up: nothing to allow.
            self._first = None
            self._close(up=False)
            return

        said = state.computer_use_problem if state is not None else None
        if connected and not self._looking:
            began = self._look_began
            due = began is None or said != self._said_at_look
            if began is not None and self._keeps_looking():
                due = due or now - began >= self._wait()
            if due:
                # With the proof where the window is up, or will be: a row
                # says Working for what was done.
                coming = self.kept.up or self.kept.answered is None
                self._start_a_look(said, prove=self.up or self._wanted or coming)
        if self.found is None:
            if self._first is not None:
                # Connected, and the first look is on its way.
                self._draw(Shown(asked=self._waiting(self._first, facts)))
            return
        if not self.up:
            if not step.due(
                self.kept,
                self.found,
                computer_use=on,
                connected=connected,
                wanted=self._wanted,
            ):
                return
            if self._unproved():
                # What macOS allows is checked by doing it before the
                # window comes: its rows say Working, or they don't.
                if self._looking:
                    return
                if not self._proved_to_open:
                    self._proved_to_open = True
                    self._start_a_look(said, prove=True)
                    return
            self.up = True
            if self._touched is None or self.lost or self.kept.up:
                # It came by itself: a person may be at this Mac.
                self._touch()
        self._wanted = False
        if self._first is not None or not self.kept.up:
            self._first = None
            self._keep(replace(self.kept, up=True))
        held = self._step()
        picture = self._picture if held.proof else None
        self._draw(Shown(step=held, picture=picture, aside=self._aside))

    def pressed(self, name: str) -> None:
        """A button of the window was pressed: a row's, by the row's need,
        or one under the rows, by its title. "" for a window that was
        closed by the button in its corner."""
        if self._ended:
            return
        self._touch()
        if self._first is not None and self._drawn is not None and self._drawn.step is None:
            if name == SIGN_IN_NOW:
                self._sign_in_chosen = self._monotonic()
                self._sign_in()
                return
            # Not now, or closed: the step comes when the Mac connects, as
            # it does after a sign-in from the menu.
            self._first = None
            self._close(drawn=name != "")
            return
        held = self._drawn.step if self._drawn is not None else None
        if held is None:
            return
        if name in (NOT_NOW, ""):
            self._answer(NOT_NOW, drawn=name != "")
        elif name == step.DONE:
            if held.done_enabled:
                self._answer(step.DONE)
        else:
            for row in held.rows:
                if row.need.value == name:
                    self._row(row)

    # ── What the window holds ────────────────────────────────────────────

    def _step(self) -> step.Step:
        assert self.found is not None
        return step.step(
            self.found,
            asked=self.kept.asked,
            version=self._version or step.BUILT_FOR,
            commands=self._commands,
        )

    def _waiting(self, first: Asked, facts: Facts) -> Asked:
        """The first start's window while this Mac signs in and connects:
        as it was, with where things stand in place of its first sentence.
        Signed out with nothing under way (a sign-in that did not finish),
        it is the first window again, and Sign in starts another."""
        signing_in = self._sign_in_under_way or self._sign_in_chosen is not None
        made = self._sign_in_made
        if facts.signed_in or (
            made is not None and self._monotonic() - made >= SIGNED_IN_SAID_SECONDS
        ):
            made = self._sign_in_made = None
        if not signing_in and made is None and facts.signed_in is False and facts.doing is None:
            return replace(first, buttons=(SIGN_IN_NOW, NOT_NOW), goes_on=frozenset())
        if signing_in:
            lead = Doing.SIGNING_IN.value
        elif made is not None:
            # Signed in, and the connection is being started.
            lead = Doing.STARTING.value
        else:
            lead = model.said(facts)
        window = first.window
        if window is not None:
            window = replace(window, lead=lead)
        return replace(first, window=window, buttons=(NOT_NOW,), goes_on=frozenset())

    def _keeps_looking(self) -> bool:
        """Whether macOS is asked again and again: until a first look has
        come back, since the step can't come before, while the window is
        waited for, and while it is up with something left. With every
        row done there is nothing to look for."""
        if self.found is None or self._wanted:
            return True
        return self.up and bool(self._step().left)

    def _wait(self) -> float:
        """How long after one look began the next is made, by how many
        were made since a person last did something at the window, and
        longer after one that could not be made."""
        if self._looks < QUICK_LOOKS:
            pace = LOOK_SECONDS
        elif self._looks < QUICK_LOOKS + SLOWER_LOOKS:
            pace = SLOWER_SECONDS
        else:
            pace = SLOWEST_SECONDS
        return max(pace, self._pace)

    def _draw(self, shown: Shown) -> None:
        if shown != self._drawn:
            self._drawn = shown
            self._show(shown)

    def _unproved(self) -> bool:
        """Whether macOS allows something that was not checked by doing it
        since it was allowed."""
        found = self.found
        if found is None:
            return False
        allowed = (found.control, found.see)
        return any(allowed) and self._proved != allowed

    def _close(self, *, up: bool | None = None, drawn: bool = True) -> None:
        """Take the window away (`drawn`: unless a person closed it), and
        where `up` says so, keep whether it comes back by itself."""
        self.up = False
        self._proved_to_open = False
        self._aside = False
        if self._drawn is not None:
            self._drawn = None
            if drawn:
                self._show(None)
        if up is not None and self.kept.up != up:
            self._keep(replace(self.kept, up=up))

    def _answer(self, answered: str, *, drawn: bool = True) -> None:
        """A person closed the step: it does not come back by itself for
        what was left, nor for what was found taken back, which they have
        now seen."""
        had = frozenset(need for need in Need if self.found is not None and self.found.has(need))
        self.lost = frozenset()
        self._keep(replace(self.kept, answered=answered, up=False, had=had))
        self._close(drawn=drawn)

    def _keep(self, kept: step.Kept) -> None:
        self.kept = kept
        try:
            local_state.write_file(self._own / KEPT, step.written(kept))
        except OSError as exc:
            logger.warning("What the step was left at could not be kept: %s", exc)

    # ── A row's button ───────────────────────────────────────────────────

    def _row(self, row: step.Row) -> None:
        need = row.need
        if row.button:
            self._aside = True
        if row.button == step.OPEN_SETTINGS:
            self._in_a_thread(lambda: self._open(need))
            remembered = need in (Need.FOLDERS, Need.SCRIPTS) and need not in self._answered
            if remembered and need not in self._asking:
                # That macOS said no for this row is what the app kept
                # from an earlier run. Now that its button was pressed,
                # macOS is asked, which no look nobody pressed for does:
                # it answers no again, and from then on the row is looked
                # at, and changes by itself once its switch is on.
                self._asking.add(need)
                self._in_a_thread(lambda: self._ask(need))
        elif row.button == step.ASK_NOW and need not in self._asking:
            self._asking.add(need)
            self._in_a_thread(lambda: self._ask(need))

    def _open(self, need: Need) -> None:
        if not self._open_settings(need.value):
            logger.warning("System Settings did not open for %s", need.value)

    def _ask(self, need: Need) -> None:
        looked = self._look(_ASKS[need], (), self._driver)

        def came() -> None:
            self._asking.discard(need)
            if looked is None:
                # macOS was not asked: the row offers it again. Its switch
                # is in System Settings only once macOS was asked.
                return
            if need in (Need.CONTROL, Need.SEE):
                # macOS shows its question for these once, and the switch
                # is in System Settings from then on: asked is asked,
                # whatever the answer.
                self._keep(replace(self.kept, asked=self.kept.asked | {need}))
                return
            answer = looked.folders if need is Need.FOLDERS else looked.scripts
            if answer is None:
                # Nobody answered macOS's question: it is asked again.
                return
            self._answered[need] = self._monotonic()
            found = self.found or Found()
            self.found = (
                replace(found, folders=answer)
                if need is Need.FOLDERS
                else replace(found, scripts=answer)
            )
            if self.found != found:
                # They have just answered macOS: someone is at this Mac.
                self._touch()
            self._keep(replace(self.kept, asked=self.kept.asked | {need}))
            self._had()

        self._hand_in(came)

    # ── Looks ────────────────────────────────────────────────────────────

    def _start_a_look(self, said: object, *, prove: bool) -> None:
        self._looking = True
        began = self._look_began = self._monotonic()
        self._looks += 1
        self._said_at_look = said
        # The folders are listed only once macOS has answered for them in
        # this run: until it has, listing one is what has macOS ask, and
        # a look nobody pressed for must never do that. What the app kept
        # from an earlier run is no such answer (macOS may have forgotten
        # it since: an update is another program). Never a script.
        also = [macos_grants.FOLDERS] if Need.FOLDERS in self._answered else []
        proved = self._proved
        self._in_a_thread(lambda: self._make_a_look(also, prove, proved, began))

    def _make_a_look(
        self, also: list[str], prove: bool, proved: tuple[bool, bool] | None, began: float
    ) -> None:
        version: tuple[int, int] | None = None
        program: str | None = None
        looked: macos_grants.Looked | None = None
        proof: macos_grants.Looked | None = None
        try:
            if self._version is None:
                version = self._version_of()
            if self._program is None:
                program = self._program_of()
            looked = self._look(macos_grants.GRANTS, also, self._driver)
            if looked is not None and prove:
                allowed = (looked.accessibility is True, looked.screen_recording is True)
                if any(allowed) and allowed != proved:
                    proof = self._look(macos_grants.PROVE, (), self._driver)
                    proved = allowed
        finally:
            self._hand_in(
                lambda: self._looked(version, program, looked, proof, proved, also, began)
            )

    def _hand_in(self, came: Callable[[], None]) -> None:
        with self._came:
            self._results.append(came)

    def _take_what_came(self) -> None:
        with self._came:
            came, self._results = self._results, []
        for result in came:
            result()

    def _looked(
        self,
        version: tuple[int, int] | None,
        program: str | None,
        looked: macos_grants.Looked | None,
        proof: macos_grants.Looked | None,
        proved: tuple[bool, bool] | None,
        also: list[str],
        began: float,
    ) -> None:
        self._looking = False
        if version is not None:
            self._version = version
        if program is not None and self._program is None:
            self._program = program
            if self.kept.program != program:
                # Another program to macOS than the one this was kept for:
                # an update, while the app is not signed with an identity
                # that stays. What macOS was asked, and what it answered
                # for the folders and for scripts, was that program's.
                self._keep(
                    replace(
                        self.kept, program=program, asked=frozenset(), folders=None, scripts=None
                    )
                )
        if looked is None:
            self._pace = min(self._pace * 2, LOOK_AGAIN_SECONDS)
            return
        self._pace = LOOK_SECONDS
        # Before the first look of a run: what macOS last answered for
        # the folders and for scripts, for this program.
        was = self.found or Found(folders=self.kept.folders, scripts=self.kept.scripts)

        def now(told: bool | None, before: bool | None) -> bool | None:
            return before if told is None else told

        def since(need: Need) -> bool:
            """Whether macOS answered a row's own question after this look
            began: what the look says of that row is then the older."""
            return self._answered.get(need, began - 1) >= began

        folders, scripts = was.folders, was.scripts
        if macos_grants.FOLDERS in also:
            # Only where the look was told to look at them, which is
            # after macOS answered for them.
            folders = now(looked.folders, folders)
        if not since(Need.SCRIPTS):
            # What macOS says of scripts with nobody asked: an answer, or
            # that it would have to ask, or nothing.
            scripts = None if looked.scripts_unasked else now(looked.scripts, scripts)
        control = bool(now(looked.accessibility, was.control))
        see = bool(now(looked.screen_recording, was.see))
        found = Found(
            control=control,
            see=see,
            folders=folders,
            scripts=scripts,
            # What was done to check stands for as long as macOS allows it.
            read_a_window=was.read_a_window and control,
            took_a_picture=was.took_a_picture and see,
        )
        if not see:
            self._picture = None
        if proved != self._proved:
            self._proved = proved
            if proof is not None:
                read = proof.read_a_window is True and control
                took = proof.took_a_picture is True and see and proof.picture is not None
                found = replace(found, read_a_window=read, took_a_picture=took)
                self._picture = proof.picture if took else None
        if (control, see) != (was.control, was.see) or self.found is None:
            self._nudge(control and see)
        if self.up and self.found is not None and found != self.found:
            # A switch was turned: someone is at this Mac.
            self._touch()
        if not (control or see):
            # Nothing to prove, and nothing proved: what macOS allows
            # again later is checked again by doing it.
            self._proved = None
        self.found = found
        self._had()

    def _had(self) -> None:
        """Keep what works now, and find what worked and no longer does."""
        found = self.found
        if found is None:
            return
        self.lost = self.kept.lost(found) | frozenset(
            need for need in self.lost if not found.has(need)
        )
        has = frozenset(need for need in Need if found.has(need))
        kept = replace(
            self.kept, had=self.kept.had | has, folders=found.folders, scripts=found.scripts
        )
        if kept != self.kept:
            self._keep(kept)

    def _nudge(self, allowed: bool) -> None:
        """Have the connection look now, where macOS allows what it may be
        going without: the chat a person opens next is then given it."""
        if not allowed or self._said_at_look not in NOT_ALLOWED:
            return
        try:
            local_state.ask_to_look_again(self._where)
        except OSError as exc:
            logger.warning("The connection could not be asked to look again: %s", exc)


def _on(facts: Facts) -> bool:
    """Whether the connection is the app's own and has computer use: the
    one what macOS allows the app is for."""
    state = facts.state
    return bool(facts.keeping and state is not None and state.live and state.computer_use)


def _wont_follow(facts: Facts) -> bool:
    """Whether no step can follow the first start's window: computer use
    is off, or a connection the app did not start has this Mac."""
    state = facts.state
    if not facts.computer_use or facts.computer_use_fixed is False:
        return True
    if model.other_connection(facts):
        return True
    return bool(facts.keeping and state is not None and state.live and not state.computer_use)


def _in_a_thread(work: Callable[[], None]) -> None:
    def run() -> None:
        try:
            work()
        except Exception:
            logger.exception("A look at what macOS allows could not be made")

    threading.Thread(target=run, name="macos-look", daemon=True).start()


__all__ = [
    "ATTENDED_SECONDS",
    "KEPT",
    "LOOK_SECONDS",
    "NOT_ALLOWED",
    "QUICK_LOOKS",
    "SLOWER_LOOKS",
    "SLOWER_SECONDS",
    "SLOWEST_SECONDS",
    "Shown",
    "Walk",
]
