"""The tray program's icon, tooltip and menu for every state (tray.model):
which entries there are, which are ticked or greyed, and what each does."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import local_state, what_is_on
from autogpt_local_executor.local_state import (
    CONNECTED,
    CONNECTING,
    PAUSED,
    STARTING,
    STOPPED,
    State,
)
from autogpt_local_executor.tray import model
from autogpt_local_executor.tray.model import (
    HELD_SECONDS,
    Action,
    Allowed,
    Doing,
    Entry,
    Facts,
    Icon,
    by_itself,
    idle,
    other_connection,
    view,
    welcome,
)

NOW = 1_700_000_000.0
# The menu's two switches, with the fact each goes by: the program's own
# setting, what the computer's settings fix, and what a daemon says.
SWITCHES = [
    (Action.COMPUTER_USE, "computer_use", "computer_use_fixed"),
    (Action.COMMANDS, "commands", "commands_fixed"),
]
# Each thing the first start's dialog can have to say of the two.
EVERY_ALLOWED = [
    Allowed(computer_use=computer_use, commands=commands, **in_menu)
    for computer_use in (True, False)
    for commands in (True, False)
    for in_menu in (
        {},
        {"computer_use_in_menu": False},
        {"commands_in_menu": False},
        {"computer_use_in_menu": False, "commands_in_menu": False},
    )
]
SINCE = time.strftime("%H:%M", time.localtime(NOW - 600))
# Words for the program's parts, which no person is shown.
PARTS = ("shim", "daemon", "executor", "cua-driver", "websocket", "token", "velopack", "setup")


def _state(phase: str, **more: Any) -> State:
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


def _facts(state: State | None = None, **more: Any) -> Facts:
    facts: dict[str, Any] = {
        "state": state,
        "now": NOW,
        "keeping": True,
        "paused": False,
        "signed_in": True,
        "computer_use": True,
        "start_at_login": False,
        "doing": None,
    }
    return Facts(**{**facts, **more})


def _entry(facts: Facts, action: Action) -> Entry:
    [entry] = [entry for entry in view(facts).menu if entry.action is action]
    return entry


def _offered(facts: Facts) -> dict[str, bool]:
    """The entries a person can choose from, and whether each is enabled."""
    return {entry.label: entry.enabled for entry in view(facts).menu if entry.action is not None}


# Each state: the facts, the icon, the menu's first line, and its entries
# in order with whether each can be chosen.
STATES: dict[str, tuple[Facts, Icon, str, dict[str, bool]]] = {
    "starting": (
        _facts(None, signed_in=None, keeping=False, doing=Doing.STARTING),
        Icon.DISCONNECTED,
        "Starting.",
        {
            "Sign in…": False,
            "Connect": False,
            "Computer use": False,
            "Commands": False,
            "Open logs": True,
            "Start at login": False,
            "Quit": True,
        },
    ),
    "not signed in": (
        _facts(_state(STOPPED, why="signed_out", signed_in=False), signed_in=False, keeping=False),
        Icon.DISCONNECTED,
        "Not signed in.",
        {
            "Sign in…": True,
            "Pause": False,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "a sign-in that was not accepted": (
        _facts(_state(STOPPED, why="refused", signed_in=False), signed_in=False, keeping=False),
        Icon.DISCONNECTED,
        "AutoGPT didn't accept this computer's sign-in. Sign in again; the logs say why.",
        {
            "Sign in…": True,
            "Pause": False,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "a sign-in that AutoGPT took away": (
        _facts(_state(STOPPED, why="revoked", signed_in=False), signed_in=False, keeping=False),
        Icon.DISCONNECTED,
        "AutoGPT ended this computer's connection. Sign in again to reconnect.",
        {
            # What its words say to do is what the menu offers.
            "Sign in…": True,
            "Pause": False,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "signing in": (
        _facts(
            _state(STOPPED, why="signed_out", signed_in=False),
            signed_in=False,
            keeping=False,
            doing=Doing.SIGNING_IN,
        ),
        Icon.DISCONNECTED,
        "Finish signing in in your browser.",
        {
            "Sign in…": False,
            "Pause": False,
            "Computer use": False,
            "Commands": False,
            "Open logs": True,
            "Start at login": False,
            "Quit": True,
        },
    ),
    "connecting": (
        _facts(_state(CONNECTING)),
        Icon.DISCONNECTED,
        "Connecting.",
        {
            "Sign out": True,
            "Pause": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "not connected, and why": (
        _facts(_state(CONNECTING, why="retrying")),
        Icon.DISCONNECTED,
        "Can't reach AutoGPT right now. Trying again.",
        {
            "Sign out": True,
            "Pause": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "connected": (
        _facts(_state(CONNECTED)),
        Icon.CONNECTED,
        f"Connected since {SINCE}.",
        {
            "Sign out": True,
            "Pause": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "a chat is using the computer": (
        _facts(_state(CONNECTED, busy=True)),
        Icon.IN_USE,
        "A chat is using this computer.",
        {
            "Sign out": True,
            "Pause": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "paused": (
        _facts(_state(PAUSED), paused=True),
        Icon.PAUSED,
        "Paused.",
        {
            "Sign out": True,
            "Resume": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "connected by a daemon something else started": (
        _facts(_state(CONNECTED), keeping=False),
        Icon.CONNECTED,
        f"Connected since {SINCE}.",
        {
            "Sign out": True,
            # Its pause is the tray's to set as well; there is nothing to connect.
            "Pause": True,
            # What it runs with is its own: the menu can't change it.
            "Computer use": False,
            "Commands": False,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "stopped, another copy has the connection": (
        _facts(_state(STOPPED, why="replaced"), keeping=False),
        Icon.DISCONNECTED,
        "Another copy of AutoGPT connected as this computer.",
        {
            "Sign out": True,
            "Connect": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "connected, with an update that waits": (
        _facts(_state(CONNECTED), update="0.12.2"),
        Icon.CONNECTED,
        f"Connected since {SINCE}.",
        {
            "An update is ready: install now": True,
            "Sign out": True,
            "Pause": True,
            "Computer use": True,
            "Commands": True,
            "Open logs": True,
            "Start at login": True,
            "Quit": True,
        },
    ),
    "installing an update": (
        _facts(_state(STOPPED, why="stopped"), update="0.12.2", doing=Doing.UPDATING),
        Icon.DISCONNECTED,
        "Installing an update. AutoGPT starts again in a moment.",
        {
            "An update is ready: install now": False,
            "Sign out": False,
            "Pause": False,
            "Computer use": False,
            "Commands": False,
            "Open logs": True,
            "Start at login": False,
            "Quit": True,
        },
    ),
}


@pytest.mark.parametrize("name", STATES)
def test_each_state_has_its_icon_its_words_and_its_entries(name: str) -> None:
    facts, icon, said, offered = STATES[name]
    shown = view(facts)

    assert shown.icon is icon
    assert shown.menu[0] == Entry(said, enabled=False)
    assert shown.tooltip == f"AutoGPT\n{said}"
    assert _offered(facts) == offered
    assert list(_offered(facts)) == list(offered), "the entries keep their order"


def test_every_action_is_offered_in_some_state_and_once_in_a_menu() -> None:
    reachable = set()
    for facts, _icon, _said, _offered_there in STATES.values():
        actions = [entry.action for entry in view(facts).menu if entry.action is not None]
        assert len(actions) == len(set(actions))
        reachable.update(actions)

    assert reachable == set(Action)


def test_each_entry_does_what_it_says() -> None:
    does = {
        entry.label: entry.action
        for facts, _icon, _said, _offered_there in STATES.values()
        for entry in view(facts).menu
        if entry.action is not None
    }

    assert does == {
        "Sign in…": Action.SIGN_IN,
        "Sign out": Action.SIGN_OUT,
        "Pause": Action.PAUSE,
        "Resume": Action.RESUME,
        "Connect": Action.CONNECT,
        "Computer use": Action.COMPUTER_USE,
        "Commands": Action.COMMANDS,
        "Open logs": Action.OPEN_LOGS,
        "Start at login": Action.START_AT_LOGIN,
        "An update is ready: install now": Action.UPDATE,
        "Quit": Action.QUIT,
    }


def test_no_word_a_person_reads_names_a_part_of_the_program() -> None:
    words = [
        text
        for facts, _icon, _said, _offered_there in STATES.values()
        for text in (view(facts).tooltip, *(entry.label for entry in view(facts).menu))
    ]
    words += [doing.value for doing in Doing]
    for said in (welcome(signed_in=signed_in, starts_at_login=True) for signed_in in (True, False)):
        words += [said.heading, *said.text.split("\n\n"), *said.buttons]
    for allowed in EVERY_ALLOWED:
        words += welcome(signed_in=True, starts_at_login=False, allowed=allowed).text.split("\n\n")
        words += [said for said in [model.settings_not_read(allowed)] if said]
    words += local_state.NO_COMPUTER_USE.values()
    words += [model.UPDATE_TITLE, *model.UPDATE_TEXT.split("\n\n")]
    words += model.UPDATE_UNSURE_TEXT.split("\n\n")
    words += model.UPDATE_OTHER_TEXT.split("\n\n")

    assert not [text for text in words for part in PARTS if part in text.lower()]
    # Sentence case: each sentence starts with a capital and has no other,
    # but for a name: AutoGPT's own and the one Windows lists the app by,
    # Otto's, Windows' and its Start menu's, macOS's and what it calls its
    # settings and the two things it allows, and the menu entry a sentence
    # tells a person to choose.
    for text in words:
        for sentence in text.replace("\n", ". ").split(". "):
            rest = sentence
            names = (
                "AutoGPT Local PC",
                "AutoGPT",
                "Otto",
                "Windows",
                "Start menu",
                "Start at login",
                "Computer use",
                "Commands",
                "OK",
                "macOS",
                "System Settings",
                "Privacy & Security",
                "Accessibility",
                "Screen Recording",
            )
            for name in names:
                rest = rest.replace(name, "")
            rest = rest[1:] if rest[:1] == sentence[:1] else rest
            assert not sentence or (sentence[0].isupper() and rest == rest.lower()), text


@pytest.mark.parametrize(
    ("state", "keeping", "icon", "said"),
    [
        # Its daemon died, or hangs: whatever the file says, not connected.
        (_state(CONNECTED, live=False), True, Icon.DISCONNECTED, "Starting."),
        (_state(CONNECTED, live=False), False, Icon.DISCONNECTED, "Not connected."),
        (_state(CONNECTED, busy=True, live=False), False, Icon.DISCONNECTED, "Not connected."),
        # Between two runs of a daemon that is started again, why the last ended.
        (_state(STOPPED, why="waiting"), True, Icon.DISCONNECTED, None),
        (_state(STOPPED, why="crashed"), False, Icon.DISCONNECTED, None),
        # Stopped because it was asked to, which needs no reason given: at
        # once, or if nothing was using this computer.
        (_state(STOPPED, why="stopped"), False, Icon.DISCONNECTED, "Not connected."),
        (_state(STOPPED, why="idle"), False, Icon.DISCONNECTED, "Not connected."),
        (_state(STOPPED, why="idle"), True, Icon.DISCONNECTED, None),
        (_state(STARTING), True, Icon.DISCONNECTED, "Starting."),
        (None, False, Icon.DISCONNECTED, "Not connected."),
    ],
)
def test_the_icon_is_never_connected_for_a_daemon_that_isnt(
    state: State | None, keeping: bool, icon: Icon, said: str | None
) -> None:
    from autogpt_local_executor import local_state

    shown = view(_facts(state, keeping=keeping))

    assert shown.icon is icon
    assert shown.menu[0].label == (said or local_state.describe(state, NOW))
    assert "Connected" not in shown.tooltip and "using" not in shown.tooltip


@pytest.mark.parametrize(
    ("facts", "icon"),
    [
        (_facts(_state(CONNECTED)), Icon.CONNECTED),
        (_facts(_state(CONNECTED), paused=True), Icon.PAUSED),
        (_facts(_state(STOPPED, why="stopped"), keeping=False), Icon.DISCONNECTED),
    ],
    ids=["connected", "paused", "stopped"],
)
def test_a_moments_work_leaves_the_icon_what_the_connection_makes_it(
    facts: Facts, icon: Icon
) -> None:
    """While a setting is being changed the menu says "One moment.". The
    icon went to the one for no connection meanwhile, on a computer that
    was connected."""
    from dataclasses import replace

    shown = view(replace(facts, doing=Doing.WORKING))

    assert shown.icon is icon
    assert shown.tooltip.endswith("One moment.")
    assert view(facts).icon is icon


def test_in_use_ends_a_while_after_the_chats_last_request() -> None:
    worked = _state(CONNECTED, last_work_at=NOW - 3)

    assert view(_facts(worked)).icon is Icon.IN_USE
    assert view(_facts(worked, now=NOW + 60)).icon is Icon.CONNECTED


def test_a_pause_shows_before_the_daemon_has_seen_it() -> None:
    shown = view(_facts(_state(CONNECTED), paused=True))

    assert shown.icon is Icon.PAUSED and shown.menu[0].label == "Paused."
    assert _entry(_facts(_state(CONNECTED), paused=True), Action.RESUME).enabled


@pytest.mark.parametrize(("action", "own", "_fixed"), SWITCHES)
@pytest.mark.parametrize(
    ("setting", "daemon_has_it", "checked", "enabled"),
    [
        # On, as a connected computer has it from the start.
        (True, True, True, True),
        # Turned off in the menu, and the daemon started again without it.
        (False, False, False, True),
        # What runs is what shows, and is not chosen, while the two differ:
        # for the moment it takes to start the daemon again after a choice,
        # and for good where the computer's own settings, which the daemon
        # reads for itself, came to say otherwise since the program read
        # them. Off in them,
        (True, False, False, False),
        # or on.
        (False, True, True, False),
    ],
)
def test_a_switch_is_ticked_when_what_it_switches_is_on(
    action: Action,
    own: str,
    _fixed: str,
    setting: bool,
    daemon_has_it: bool,
    checked: bool,
    enabled: bool,
) -> None:
    facts = _facts(_state(CONNECTED, **{own: daemon_has_it}), **{own: setting})
    entry = _entry(facts, action)

    assert (entry.checked, entry.enabled) == (checked, enabled)


@pytest.mark.parametrize(("action", "own", "_fixed"), SWITCHES)
@pytest.mark.parametrize("setting", [True, False])
def test_a_switch_is_the_programs_own_setting_while_no_daemon_runs(
    action: Action, own: str, _fixed: str, setting: bool
) -> None:
    """Signed out, or stopped: a daemon's last word says what it ran with,
    and the program's setting is what the next one is started with."""
    for state in (None, _state(STOPPED, why="stopped", **{own: not setting})):
        entry = _entry(_facts(state, keeping=False, **{own: setting}), action)

        assert (entry.checked, entry.enabled) == (setting, True)


@pytest.mark.parametrize(("action", "own", "_fixed"), SWITCHES)
@pytest.mark.parametrize("daemon_has_it", [True, False])
@pytest.mark.parametrize("setting", [True, False])
def test_a_switch_shows_what_a_daemon_something_else_started_runs_with(
    action: Action, own: str, _fixed: str, setting: bool, daemon_has_it: bool
) -> None:
    """A daemon started at a terminal has the connection. The program's own
    setting starts no daemon then, so choosing the entry would tick it and
    change nothing: it shows that daemon's, and can't be chosen."""
    facts = _facts(_state(CONNECTED, **{own: daemon_has_it}), keeping=False, **{own: setting})
    entry = _entry(facts, action)

    assert (entry.checked, entry.enabled) == (daemon_has_it, False)


@pytest.mark.parametrize(("action", "own", "fixed"), SWITCHES)
@pytest.mark.parametrize(
    ("fixed_to", "setting"),
    [(False, True), (False, False), (True, True)],
    ids=["fixed off", "fixed off, and held off", "fixed on"],
)
@pytest.mark.parametrize(
    "state",
    [None, _state(CONNECTED), _state(STOPPED, why="stopped")],
    ids=["no daemon yet", "connected", "stopped"],
)
def test_a_switch_that_something_fixes_cant_be_chosen(
    action: Action, own: str, fixed: str, fixed_to: bool, setting: bool, state: State | None
) -> None:
    """Off in the config file or the environment (or in a service that is
    still there) is off, whatever the program's own setting. On there, and
    on, is what the settings ask for. The entry shows it, ticked or not,
    and is changed where it was set."""
    if state is not None:
        state = replace(state, **{own: fixed_to})
    entry = _entry(_facts(state, **{own: setting, fixed: fixed_to}), action)

    assert (entry.checked, entry.enabled) == (fixed_to, False)


@pytest.mark.parametrize(("action", "own", "fixed"), SWITCHES)
@pytest.mark.parametrize(
    "state",
    [None, _state(CONNECTED), _state(STOPPED, why="stopped")],
    ids=["no daemon yet", "connected", "stopped"],
)
def test_a_switch_held_off_can_be_chosen_where_the_settings_turn_it_on(
    action: Action, own: str, fixed: str, state: State | None
) -> None:
    """The settings say on, and the program holds it off: what a person
    turned off in the menu before the settings said so, or what a service
    the program took the place of ran without. Off is what the daemon is
    started with, and the entry is what turns it on. Ticked and greyed, as
    for any switch the settings turn on, it showed an off that ran as on,
    or held one that nothing here could undo."""
    if state is not None:
        # The daemon was started without it, and says so.
        state = replace(state, **{own: False})
    entry = _entry(_facts(state, **{own: False, fixed: True}), action)

    assert (entry.checked, entry.enabled) == (False, True)


def test_a_switch_held_off_shows_what_runs_until_the_daemon_is_started_without_it() -> None:
    """Held off, with a daemon that still runs with it (for the moment it
    takes to start it again): what runs is what shows, and is not chosen."""
    for action, own, fixed in SWITCHES:
        live = _facts(_state(CONNECTED, **{own: True}), **{own: False, fixed: True})

        entry = _entry(live, action)

        assert (entry.checked, entry.enabled) == (True, False)


@pytest.mark.parametrize(("action", "own", "fixed"), SWITCHES)
@pytest.mark.parametrize("fixed_to", [True, False], ids=["read as on", "read as off"])
def test_a_fixed_switch_shows_what_the_daemon_that_runs_has(
    action: Action, own: str, fixed: str, fixed_to: bool
) -> None:
    """What the settings fix is what the program read when it started. A
    config file changed since is read by the daemon that is started next
    (a choice of the other switch starts one), and the entry went on
    showing what the program had read: commands that ran, unticked. While
    a daemon runs, the tick is what it runs with; the entry stays greyed."""
    runs_with = not fixed_to
    live = _facts(_state(CONNECTED, **{own: runs_with}), **{own: True, fixed: fixed_to})

    entry = _entry(live, action)

    assert (entry.checked, entry.enabled) == (runs_with, False)
    # With none running, a daemon's last word is of a run that is over.
    for state in (None, _state(STOPPED, why="stopped", **{own: runs_with})):
        stopped = _entry(_facts(state, keeping=False, **{own: True, fixed: fixed_to}), action)
        assert (stopped.checked, stopped.enabled) == (fixed_to, False)


def test_commands_show_as_on_for_a_connection_whose_state_doesnt_say() -> None:
    """A connection that an earlier version's program started, at a
    terminal say: its state has nothing of commands, which it may run.
    The entry is greyed, as for any connection the app didn't start, and
    ticked."""
    fields = {
        "phase": CONNECTED,
        "since": NOW - 600,
        "why": None,
        "signed_in": True,
        "computer_use": False,
        "busy": False,
        "last_work_at": None,
        "pid": 1,
        "written_at": NOW,
        "live": True,
    }
    earlier = State(**fields)

    entry = _entry(_facts(earlier, keeping=False, commands=False), Action.COMMANDS)

    assert (entry.checked, entry.enabled) == (True, False)


def test_one_switch_says_nothing_of_the_other() -> None:
    """Each goes by its own setting: computer use turned off leaves
    commands ticked and to be chosen, and the other way about."""
    for action, own, _fixed in SWITCHES:
        facts = _facts(_state(CONNECTED, **{own: False}), **{own: False})
        ticked = {entry.action: entry.checked for entry in view(facts).menu if entry.checked}
        other = next(other for other, _own, _ in SWITCHES if other is not action)

        assert action not in ticked and ticked[other] is True
        assert _entry(facts, other).enabled and _entry(facts, action).enabled


@pytest.mark.parametrize(
    ("setting", "checked", "enabled"),
    [(True, True, True), (False, False, True), (None, False, False)],
    ids=["on", "off", "an OS that can't set it"],
)
def test_start_at_login_is_ticked_when_it_is_on(
    setting: bool | None, checked: bool, enabled: bool
) -> None:
    entry = _entry(_facts(_state(CONNECTED), start_at_login=setting), Action.START_AT_LOGIN)

    assert (entry.checked, entry.enabled) == (checked, enabled)


def test_only_the_switches_take_a_tick() -> None:
    for facts, _icon, _said, _offered_there in STATES.values():
        ticked = {entry.action for entry in view(facts).menu if entry.checked is not None}
        assert ticked == {Action.COMPUTER_USE, Action.COMMANDS, Action.START_AT_LOGIN}


def test_a_connected_computer_has_both_switches_ticked_from_the_start() -> None:
    """Nothing chosen, nothing set: computer use and commands are on."""
    shown = view(_facts(_state(CONNECTED)))
    labels = [entry.label for entry in shown.menu]

    assert [
        (e.label, e.checked, e.enabled)
        for e in shown.menu
        if e.action in dict.fromkeys((Action.COMPUTER_USE, Action.COMMANDS))
    ] == [("Computer use", True, True), ("Commands", True, True)]
    # Beside each other, computer use first.
    assert labels.index("Commands") == labels.index("Computer use") + 1


# ── Computer use that is on and can't work ───────────────────────────────────


@pytest.mark.parametrize("problem", sorted(local_state.NO_COMPUTER_USE))
def test_computer_use_that_cant_work_is_said_under_the_state(problem: str) -> None:
    """The computer is connected all the same, and the switch stays
    ticked: it is on, and not working. The line says why, and what to do."""
    facts = _facts(_state(CONNECTED, computer_use_problem=problem))
    shown = view(facts)

    assert shown.icon is Icon.CONNECTED
    assert shown.menu[0] == Entry(f"Connected since {SINCE}.", enabled=False)
    assert shown.menu[1] == Entry(local_state.NO_COMPUTER_USE[problem], enabled=False)
    assert shown.menu[1].label.startswith("Computer use is not working: ")
    assert _entry(facts, Action.COMPUTER_USE).checked is True
    # And the rest of the menu is as it is without.
    assert shown.menu[2:] == view(_facts(_state(CONNECTED))).menu[1:]


def test_a_reason_the_program_has_no_words_for_is_still_said() -> None:
    """A daemon newer than the program, with a reason of its own."""
    shown = view(_facts(_state(CONNECTED, computer_use_problem="something-new")))

    assert shown.menu[1].label == local_state.NO_COMPUTER_USE["not_starting"]


@pytest.mark.parametrize(
    "facts",
    [
        _facts(_state(CONNECTED)),
        # Turned off: nothing is not working.
        _facts(
            _state(CONNECTED, computer_use=False, computer_use_problem="missing"),
            computer_use=False,
        ),
        # A daemon's last word, of a run that is over.
        _facts(_state(STOPPED, why="stopped", computer_use_problem="missing"), keeping=False),
        _facts(None, keeping=False),
    ],
    ids=["working", "turned off", "stopped", "no daemon"],
)
def test_nothing_is_said_of_computer_use_that_works_or_is_off(facts: Facts) -> None:
    assert not [e for e in view(facts).menu if e.label.startswith("Computer use is not")]


# ── An update that waits ─────────────────────────────────────────────────────


def test_the_update_has_its_entry_only_while_one_waits() -> None:
    """Between the state in words and the rest of the menu, where a person
    sees it first. With no update fetched, and where the program doesn't
    keep itself up to date at all, the menu is as it always was."""
    without = view(_facts(_state(CONNECTED)))
    waiting = view(_facts(_state(CONNECTED), update="0.12.2"))

    assert Action.UPDATE not in [entry.action for entry in without.menu]
    assert waiting.menu[1] == Entry("An update is ready: install now", Action.UPDATE)
    assert waiting.menu[:1] + waiting.menu[2:] == without.menu
    assert (waiting.icon, waiting.tooltip) == (without.icon, without.tooltip)


@pytest.mark.parametrize(
    ("facts", "free", "why"),
    [
        (_facts(None, keeping=False), True, "no daemon has said anything"),
        (
            _facts(_state(STOPPED, why="signed_out", signed_in=False), signed_in=False),
            True,
            "signed out",
        ),
        (_facts(_state(STOPPED, why="stopped"), keeping=False), True, "stopped"),
        (_facts(_state(CONNECTED, live=False)), True, "a daemon that died"),
        (
            _facts(_state(CONNECTED, busy=True, live=False)),
            True,
            "a daemon that died in the middle of a request: its last word is not the state",
        ),
        (_facts(_state(CONNECTED)), True, "connected, and no chat has used it"),
        (_facts(_state(CONNECTING, why="retrying")), True, "not connected yet"),
        (_facts(_state(PAUSED), paused=True), True, "paused"),
        (
            _facts(_state(PAUSED, last_work_at=NOW - 1), paused=True),
            True,
            "paused a moment after a chat's request: it gets no more",
        ),
        (
            _facts(_state(CONNECTED, last_work_at=NOW - HELD_SECONDS)),
            True,
            "the chat's last request is long enough ago",
        ),
        (_facts(_state(CONNECTED, busy=True)), False, "a request is under way"),
        (
            _facts(_state(CONNECTED, busy=True), paused=True),
            False,
            "a pause the daemon hasn't taken yet, with a request under way",
        ),
        (_facts(_state(CONNECTED, last_work_at=NOW - 1)), False, "a chat was here a second ago"),
        (
            _facts(_state(CONNECTED, last_work_at=NOW - HELD_SECONDS + 1)),
            False,
            "a chat that is thinking between two requests still holds it",
        ),
        (
            _facts(_state(CONNECTED, busy=True), keeping=False),
            False,
            "a daemon something else started, with a request under way",
        ),
        (
            _facts(_state(CONNECTED), keeping=False),
            True,
            "a daemon something else started, with nothing to do",
        ),
        (_facts(_state(CONNECTED), doing=Doing.SIGNING_OUT), False, "a sign-out is under way"),
        (_facts(None, doing=Doing.STARTING), False, "the program is still starting"),
        (_facts(_state(CONNECTED), doing=Doing.UPDATING), False, "an update is going in"),
    ],
)
def test_an_update_goes_in_only_while_nothing_uses_the_computer(
    facts: Facts, free: bool, why: str
) -> None:
    assert idle(facts) is free, why


def test_a_chat_holds_the_computer_for_longer_than_the_icon_shows_it() -> None:
    """The icon says a chat is using the computer for ten seconds after its
    last request. An update that went in on the eleventh would take the
    computer away while the chat's model was still thinking."""
    facts = _facts(_state(CONNECTED, last_work_at=NOW - 60))

    assert view(facts).icon is Icon.CONNECTED
    assert not idle(facts)
    assert HELD_SECONDS >= 60


def test_a_clock_set_back_doesnt_hold_an_update_for_good() -> None:
    assert idle(_facts(_state(CONNECTED, last_work_at=NOW + 3600)))


@pytest.mark.parametrize(
    ("facts", "other", "unasked", "why"),
    [
        (_facts(_state(CONNECTED)), False, True, "the program's own daemon, with nothing to do"),
        (_facts(_state(CONNECTED, busy=True)), False, False, "its own, with a request under way"),
        (
            _facts(_state(CONNECTED), keeping=False),
            True,
            False,
            "a daemon something else started, with nothing to do",
        ),
        (
            _facts(_state(CONNECTED, busy=True), keeping=False),
            True,
            False,
            "a daemon something else started, with a request under way",
        ),
        (
            _facts(_state(PAUSED), keeping=False, paused=True),
            True,
            False,
            "a daemon something else started, paused",
        ),
        (
            _facts(_state(CONNECTING, why="retrying"), keeping=False),
            True,
            False,
            "a daemon something else started, not connected yet",
        ),
        (
            _facts(_state(STOPPED, why="stopped"), keeping=False),
            False,
            True,
            "one that something else started, and that has stopped",
        ),
        (_facts(_state(CONNECTED, live=False), keeping=False), False, True, "one that died"),
        (_facts(None, keeping=False), False, True, "no daemon has said anything"),
        (_facts(None), False, False, "its own daemon is starting, and has said nothing yet"),
        (
            _facts(_state(STOPPED, why="waiting")),
            False,
            False,
            "its own daemon is between two runs",
        ),
        (_facts(_state(PAUSED), paused=True), False, True, "its own daemon, paused"),
        (
            _facts(_state(STOPPED, why="signed_out"), keeping=False, signed_in=False),
            False,
            True,
            "its own daemon ended for want of a sign-in",
        ),
        (
            _facts(_state(CONNECTED), doing=Doing.SIGNING_OUT),
            False,
            False,
            "a sign-out is under way",
        ),
    ],
)
def test_an_update_is_never_the_apps_own_to_start_while_a_daemon_it_didnt_start_runs(
    facts: Facts, other: bool, unasked: bool, why: str
) -> None:
    """The updater ends every program that runs from the app's folder,
    which that daemon may be."""
    assert other_connection(facts) is other, why
    assert by_itself(facts) is unasked, why


@pytest.mark.parametrize(
    ("facts", "why"),
    [
        (
            _facts(_state(STOPPED, why="signed_out"), keeping=False, signed_in=False),
            "not signed in yet: no daemon runs, and nothing else would hold it",
        ),
        (_facts(None, keeping=False), "no daemon has said anything"),
        (_facts(_state(PAUSED), paused=True), "its own daemon, paused"),
        (_facts(_state(CONNECTED)), "its own daemon, connected, with nothing using it"),
    ],
)
def test_nothing_goes_in_by_itself_while_a_dialog_of_the_programs_is_up(
    facts: Facts, why: str
) -> None:
    """A person is at it. The program would end under their hands, and the
    first start's dialog, with its Sign in, would not come again."""
    assert by_itself(facts) is True, why

    with_a_dialog = Facts(**{**facts.__dict__, "dialog_up": True})

    assert by_itself(with_a_dialog) is False, why
    # What a person chooses in the menu is not asked about for it: nothing
    # is using the computer, and the question's words say that a chat is.
    assert idle(with_a_dialog) is idle(facts) is True
    assert view(with_a_dialog) == view(facts)


# ── The first start after Setup ──────────────────────────────────────────────


ICON = (
    "Its icon is in the notification area, by the clock. Windows may keep a new icon out of "
    "sight: choose the arrow there to see it. In the Start menu it is AutoGPT Local PC."
)
AT_LOGIN = (
    "AutoGPT now starts when you sign in to Windows. To turn that off, choose its icon, then "
    "Start at login."
)


def test_the_first_starts_window_is_the_one_that_was_chosen() -> None:
    """Word for word what the product owner chose (take B2 of the mocks):
    the heading, the sign-in, the page's own list, and where the two
    switches are. Under them, what the app said at its first start before
    and still has to: where the icon is, and that it starts at login."""
    said = welcome(signed_in=False, starts_at_login=True)

    assert said.title == "AutoGPT"
    assert said.heading == "AutoGPT is on this computer"
    assert said.window == model.Window(
        lead="Sign in to connect it to your AutoGPT account.",
        intro="While Otto is working for you, AutoGPT can:",
        does=(
            "See your screen and control the mouse and keyboard",
            "Read and change files in the folders you choose",
            "Run commands",
        ),
        notes=(
            "To turn Computer use or Commands off, choose AutoGPT's icon by the clock.",
            ICON,
            AT_LOGIN,
        ),
    )
    # The first is the one Enter presses.
    assert said.buttons == ("Sign in", "Not now")


def test_what_is_read_without_the_window_is_the_windows_own_text() -> None:
    """A dialog of Windows' own, where the window can't be made, and a
    check that reads what is asked: the same parts, a paragraph each, and
    the list as lines of one."""
    for signed_in in (True, False):
        for allowed in EVERY_ALLOWED:
            said = welcome(signed_in=signed_in, starts_at_login=True, allowed=allowed)
            window = said.window

            assert window is not None
            assert said.text.split("\n\n") == [
                window.lead,
                "\n".join([window.intro, *window.does]),
                *window.notes,
            ]


def test_the_list_is_the_one_the_page_that_approves_the_sign_in_has() -> None:
    """Sign in opens that page next: a person reads the same lines twice,
    and a line that differed would read as a second thing. Held to the
    page itself where this checkout has the platform's frontend."""
    said = welcome(signed_in=False, starts_at_login=False).window
    assert said is not None
    page = (
        Path(__file__).resolve().parents[2]
        / "autogpt_platform/frontend/src/app/(platform)/auth/authorize/components"
        / "ConnectThisComputer.tsx"
    )
    if not page.is_file():
        pytest.skip("the platform's frontend is not in this checkout")
    source = " ".join(page.read_text(encoding="utf-8").split())

    assert said.intro in source
    for line in said.does:
        assert f'"{line}"' in source, line


def test_the_window_says_start_at_login_is_on_only_when_it_is() -> None:
    said = welcome(signed_in=False, starts_at_login=False)

    assert "starts when you sign in" not in said.text
    assert "Start at login" not in said.text
    assert said.window is not None and len(said.window.notes) == 2


def test_the_window_says_that_the_app_could_not_be_set_to_start_at_login() -> None:
    """The first start turns it on. Where that failed, the dialog said
    nothing of starting at login at all, and what it came to was dropped."""
    said = welcome(signed_in=False, starts_at_login=False, could_not=True)

    assert said.window is not None
    assert said.window.notes[-1] == (
        "AutoGPT could not be set to start when you sign in to Windows. To try again, "
        "choose its icon, then Start at login."
    )
    # And where it is on, there is nothing to explain.
    on = welcome(signed_in=False, starts_at_login=True, could_not=True)
    assert on == welcome(signed_in=False, starts_at_login=True)


def test_a_computer_that_is_signed_in_already_is_not_asked_to_sign_in() -> None:
    """One that was connected from a terminal before Setup was opened."""
    said = welcome(signed_in=True, starts_at_login=True)

    assert said.window is not None
    assert said.window.lead == "This computer is signed in to AutoGPT."
    assert "Sign in to connect" not in said.text
    assert said.buttons == ("OK",)
    # Everything else is as it is for a computer that is not.
    asked = welcome(signed_in=False, starts_at_login=True).window
    assert asked is not None
    assert (said.window.intro, said.window.does, said.window.notes) == (
        asked.intro,
        asked.does,
        asked.notes,
    )


def test_the_menu_entry_the_window_names_is_the_menus_own() -> None:
    labels = [entry.label for entry in view(_facts(_state(CONNECTED))).menu]

    assert "Start at login" in labels
    assert "then Start at login." in model.WELCOME_AT_LOGIN
    assert "Computer use" in labels and "Commands" in labels
    assert (
        "To turn Computer use or Commands off" in welcome(signed_in=True, starts_at_login=True).text
    )


# What the window says of the two switches for each thing it can have to
# say: the lines of its list, and the first note under it.
WHAT_IT_CAN_DO = [
    (
        Allowed(),
        ("See your screen", "Read and change files", "Run commands"),
        "To turn Computer use or Commands off, choose AutoGPT's icon by the clock.",
    ),
    (
        Allowed(commands=False),
        ("See your screen", "Read and change files"),
        "Commands are off. To turn Computer use or Commands on or off, choose AutoGPT's icon "
        "by the clock.",
    ),
    (
        Allowed(computer_use=False),
        ("Read and change files", "Run commands"),
        "Computer use is off. To turn Computer use or Commands on or off, choose AutoGPT's "
        "icon by the clock.",
    ),
    (
        Allowed(computer_use=False, commands=False),
        ("Read and change files",),
        "Computer use and commands are off. To turn Computer use or Commands on, choose "
        "AutoGPT's icon by the clock.",
    ),
    # What the computer's own settings fix is not the menu's to change, and
    # the window sends nobody to an entry that is greyed.
    (
        Allowed(computer_use=False, computer_use_in_menu=False),
        ("Read and change files", "Run commands"),
        "Computer use is off. To turn Commands off, choose AutoGPT's icon by the clock.",
    ),
    (
        Allowed(commands=False, commands_in_menu=False),
        ("See your screen", "Read and change files"),
        "Commands are off. To turn Computer use off, choose AutoGPT's icon by the clock.",
    ),
    (
        Allowed(commands_in_menu=False),
        ("See your screen", "Read and change files", "Run commands"),
        "To turn Computer use off, choose AutoGPT's icon by the clock.",
    ),
    (
        Allowed(
            computer_use=False, commands=False, computer_use_in_menu=False, commands_in_menu=False
        ),
        ("Read and change files",),
        "Computer use and commands are off.",
    ),
    # Both on, and neither the menu's to change: nothing to say of them.
    (
        Allowed(computer_use_in_menu=False, commands_in_menu=False),
        ("See your screen", "Read and change files", "Run commands"),
        None,
    ),
]


@pytest.mark.parametrize(("allowed", "lines", "note"), WHAT_IT_CAN_DO)
def test_the_window_lists_what_autogpt_can_do_here_and_says_where_to_turn_it_off(
    allowed: Allowed, lines: tuple[str, ...], note: str | None
) -> None:
    """Computer use and commands are on from the start, so a person is
    told at the start, and told where each is turned off. A line for what
    is off is not shown: what is off is said under the list."""
    said = welcome(signed_in=False, starts_at_login=False, allowed=allowed).window

    assert said is not None
    assert [line.startswith(start) for line, start in zip(said.does, lines, strict=True)] == [
        True
    ] * len(lines)
    assert list(said.notes) == [*([note] if note else []), ICON]


@pytest.mark.parametrize(
    ("allowed", "says"),
    [
        (
            Allowed(computer_use=False, commands=False),
            "AutoGPT couldn't read its saved settings, so computer use and commands are off. "
            "To turn computer use or commands on, choose its icon, then Computer use or "
            "Commands.",
        ),
        (
            Allowed(computer_use=False, commands_in_menu=False),
            "AutoGPT couldn't read its saved settings, so computer use is off. To turn "
            "computer use on, choose its icon, then Computer use.",
        ),
        (
            Allowed(commands=False, computer_use_in_menu=False),
            "AutoGPT couldn't read its saved settings, so commands are off. To turn commands "
            "on, choose its icon, then Commands.",
        ),
        (Allowed(computer_use_in_menu=False, commands_in_menu=False), None),
    ],
)
def test_what_is_said_of_saved_settings_that_cant_be_read(
    allowed: Allowed, says: str | None
) -> None:
    """Of the switches the menu can change, which are off for want of what
    was kept; nothing of one the computer's own settings fix."""
    assert model.settings_not_read(allowed) == says


def test_the_window_lists_only_what_is_on() -> None:
    for allowed in EVERY_ALLOWED:
        said = welcome(signed_in=True, starts_at_login=False, allowed=allowed)
        window, text = said.window, said.text

        assert window is not None
        assert (what_is_on.SEES_AND_CONTROLS_LINE in window.does) is allowed.computer_use
        assert (what_is_on.RUNS_COMMANDS_LINE in window.does) is allowed.commands
        assert what_is_on.WORKS_WITH_FILES_LINE in window.does
        # What is off is said, by the one name each has.
        assert ("Computer use is off" in text or "Computer use and commands are off" in text) is (
            not allowed.computer_use
        )
        assert ("ommands are off" in text) is (not allowed.commands)
        # An entry is named only where choosing it changes something.
        turn = next((note for note in window.notes if "To turn " in note), "")
        named = turn[turn.find("To turn ") :]
        assert ("Computer use" in named) is allowed.computer_use_in_menu
        assert ("Commands" in named) is allowed.commands_in_menu


# ── Run as an administrator ──────────────────────────────────────────────────

WARNING = (
    "Warning: you are running this as an administrator, so AutoGPT will run as an "
    "administrator on this computer, and so will anything a chat does on it."
)
AS_YOURSELF = (
    "To run it as yourself instead, choose AutoGPT's icon by the clock, then Quit, and open "
    "AutoGPT Local PC from the Start menu."
)


def test_what_is_said_of_running_as_an_administrator() -> None:
    """The sentence the command for a Mac or a Linux computer has for
    root, in Windows' word for it. How to run it as oneself instead is
    said only where that is a matter of how the person's own account
    started the app: of an account whose every program runs as an
    administrator it would not be true, nor of another account's, whose
    Start menu is not the person's."""
    assert model.as_administrator(None) is None
    assert model.as_administrator(model.Administrator.ALWAYS) == WARNING
    assert model.as_administrator(model.Administrator.AS_ANOTHER_ACCOUNT) == WARNING
    assert model.as_administrator(model.Administrator.THIS_START) == f"{WARNING} {AS_YOURSELF}"
    assert len(model.Administrator) == 3
    # What it sends a person to is there: the menu's own entry, and the
    # name the Start menu has for the app.
    assert "Quit" in [entry.label for entry in view(_facts(_state(CONNECTED))).menu]
    assert model.LISTED_AS in AS_YOURSELF


@pytest.mark.parametrize("how", list(model.Administrator))
def test_the_first_window_warns_where_the_app_runs_as_an_administrator(
    how: model.Administrator,
) -> None:
    """Under the sign-in and before the list of what AutoGPT can then do.
    Nothing else of the window changes: nothing is refused."""
    plain = welcome(signed_in=False, starts_at_login=True)
    said = welcome(signed_in=False, starts_at_login=True, administrator=how)

    assert plain.window is not None and plain.window.warning is None
    assert "administrator" not in plain.text
    assert said.window == replace(plain.window, warning=model.as_administrator(how))
    assert (said.title, said.heading, said.buttons) == (plain.title, plain.heading, plain.buttons)
    paragraphs = said.text.split("\n\n")
    assert paragraphs[:2] == [plain.window.lead, model.as_administrator(how)]
    assert paragraphs[2:] == plain.text.split("\n\n")[1:]
