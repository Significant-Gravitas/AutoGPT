"""The tray program's icon, tooltip and menu for every state (tray.model):
which entries there are, which are ticked or greyed, and what each does."""

from __future__ import annotations

import time
from typing import Any

import pytest

from autogpt_local_executor.local_state import (
    CONNECTED,
    CONNECTING,
    PAUSED,
    STARTING,
    STOPPED,
    State,
)
from autogpt_local_executor.tray.model import Action, Doing, Entry, Facts, Icon, view

NOW = 1_700_000_000.0
SINCE = time.strftime("%H:%M", time.localtime(NOW - 600))
# Words for the program's parts, which no person is shown.
PARTS = ("shim", "daemon", "executor", "cua-driver", "websocket", "token")


def _state(phase: str, **more: Any) -> State:
    fields: dict[str, Any] = {
        "phase": phase,
        "since": NOW - 600,
        "why": None,
        "signed_in": True,
        "computer_use": False,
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
        "computer_use": False,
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
            "Open logs": True,
            "Start at login": True,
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
        "Open logs": Action.OPEN_LOGS,
        "Start at login": Action.START_AT_LOGIN,
        "Quit": Action.QUIT,
    }


def test_no_word_a_person_reads_names_a_part_of_the_program() -> None:
    words = [
        text
        for facts, _icon, _said, _offered_there in STATES.values()
        for text in (view(facts).tooltip, *(entry.label for entry in view(facts).menu))
    ]
    words += [doing.value for doing in Doing]

    assert not [text for text in words for part in PARTS if part in text.lower()]
    # Sentence case: each sentence starts with a capital and has no other,
    # but for AutoGPT's own name.
    for text in words:
        for sentence in text.replace("\n", ". ").split(". "):
            rest = sentence.replace("AutoGPT", "")[1:]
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
        # Stopped because it was asked to, which needs no reason given.
        (_state(STOPPED, why="stopped"), False, Icon.DISCONNECTED, "Not connected."),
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


@pytest.mark.parametrize(
    ("setting", "daemon_has_it", "checked", "enabled"),
    [
        (False, False, False, True),
        (True, True, True, True),
        # Turned on, and the daemon not started again with it yet.
        (True, False, True, True),
        # On in the daemon's own settings, which the menu can't turn off.
        (False, True, True, False),
    ],
)
def test_computer_use_is_ticked_when_it_is_on(
    setting: bool, daemon_has_it: bool, checked: bool, enabled: bool
) -> None:
    facts = _facts(_state(CONNECTED, computer_use=daemon_has_it), computer_use=setting)
    entry = _entry(facts, Action.COMPUTER_USE)

    assert (entry.checked, entry.enabled) == (checked, enabled)


@pytest.mark.parametrize("daemon_has_it", [True, False])
@pytest.mark.parametrize("setting", [True, False])
def test_computer_use_shows_what_a_daemon_something_else_started_runs_with(
    setting: bool, daemon_has_it: bool
) -> None:
    """A daemon started at a terminal has the connection. The program's own
    setting starts no daemon then, so choosing the entry would tick it and
    change nothing: it shows that daemon's, and can't be chosen."""
    facts = _facts(
        _state(CONNECTED, computer_use=daemon_has_it), computer_use=setting, keeping=False
    )
    entry = _entry(facts, Action.COMPUTER_USE)

    assert (entry.checked, entry.enabled) == (daemon_has_it, False)


@pytest.mark.parametrize("setting", [True, False])
@pytest.mark.parametrize(
    "state",
    [None, _state(CONNECTED, computer_use=True), _state(STOPPED, why="stopped")],
    ids=["no daemon yet", "connected", "stopped"],
)
def test_computer_use_that_the_computers_settings_turn_on_cant_be_turned_off(
    setting: bool, state: State | None
) -> None:
    """On in the config file as well as in the program's own setting, the
    entry could be chosen, and the daemon started again without the option
    ran with computer use all the same."""
    entry = _entry(
        _facts(state, computer_use=setting, computer_use_required=True), Action.COMPUTER_USE
    )

    assert (entry.checked, entry.enabled) == (True, False)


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


def test_only_the_two_switches_take_a_tick() -> None:
    for facts, _icon, _said, _offered_there in STATES.values():
        ticked = {entry.action for entry in view(facts).menu if entry.checked is not None}
        assert ticked == {Action.COMPUTER_USE, Action.START_AT_LOGIN}
