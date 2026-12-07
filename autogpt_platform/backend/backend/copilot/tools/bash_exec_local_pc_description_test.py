"""What the command tool says of itself in a chat on the user's own computer
(SECRT-4001).

The product owner's Mac: asked what was on the screen, the model ran
`screencapture` as a command, macOS asked for Screen Recording, and the model
told him to allow it "for the app that runs me (Terminal or similar)". The
app in his list was AutoGPT, and nothing the model read said so. After he
allowed it and the chat had computer use, the model still used
`screencapture`: nothing it read at the tool it reached for said the screen
had a tool of its own. Both are said here, in the tool's description, and
nowhere in the model's instructions.
"""

from unittest.mock import patch

import pytest

from backend.copilot.local_pc_access import LocalPCAccess, OffReason
from backend.copilot.tools.bash_exec import BashExecTool
from backend.copilot.tools.local_pc_shim import LocalPCShim

_NAMED = (
    "Commands run as AutoGPT on that computer: what macOS asks the user to "
    "allow for a command, and what its Privacy & Security lists show, is named "
    '"AutoGPT"; where AutoGPT was installed from a command line instead, the '
    "name is `autogpt-shim` or the terminal's. "
)
_ALSO = (
    "To see the screen or work in an app's window, this chat also has "
    "`local_pc_computer`. "
)
_BEFORE = "a call then says so, and how they are turned on. "
_AFTER = "Killed after `timeout` seconds, at most "


def _computer(platform: str) -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.display_name = "Nicks-MacBook-Pro"
    shim.platform = platform
    return shim


def _described(
    platform: str,
    *,
    screen_off: OffReason | None = None,
    hidden: frozenset[str] = frozenset(),
    turn_knows_its_computer: bool = True,
) -> str:
    """The tool's description in a turn on a computer of *platform*."""
    access = (
        LocalPCAccess(
            name="Nicks-MacBook-Pro", platform=platform, screen_off=screen_off
        )
        if turn_knows_its_computer
        else None
    )
    module = "backend.copilot.tools.bash_exec"
    with (
        patch(f"{module}.get_current_sandbox", return_value=_computer(platform)),
        patch(f"{module}.get_current_local_pc_access", return_value=access),
        patch(f"{module}.get_current_hidden_tools", return_value=hidden),
    ):
        return BashExecTool().description


class TestWhoseNameACommandRunsUnder:
    def test_on_a_mac_the_description_names_autogpt(self):
        assert _NAMED in _described("darwin")

    @pytest.mark.parametrize("platform", ["windows", "linux", "wsl2"])
    def test_off_a_mac_it_says_nothing_of_it(self, platform: str):
        description = _described(platform)

        assert "macOS" not in description
        assert "Commands run as" not in description

    def test_it_is_one_sentence_between_the_ones_that_were_there(self):
        description = _described("darwin", screen_off="not_rolled_out")

        before, named, after = description.partition(_NAMED)
        assert before.endswith(_BEFORE)
        assert named == _NAMED
        assert after.startswith(_AFTER)


class TestTheScreenHasAToolOfItsOwn:
    @pytest.mark.parametrize("platform", ["darwin", "windows", "linux"])
    @pytest.mark.parametrize(
        "screen_off", [None, "not_offered", "not_approved", "declined"]
    )
    def test_a_turn_that_has_the_tool_is_told_of_it_whatever_is_off(
        self, platform: str, screen_off: OffReason | None
    ):
        """On or off: a call to it is how the model learns it is off, and
        what the user does."""
        assert _ALSO in _described(platform, screen_off=screen_off)

    def test_it_follows_the_sentence_about_whose_name_on_a_mac(self):
        assert f"{_NAMED}{_ALSO}{_AFTER}" in _described("darwin")

    def test_outside_the_rollout_there_is_no_such_tool_to_name(self):
        assert "local_pc_computer" not in _described(
            "darwin", screen_off="not_rolled_out"
        )

    def test_a_turn_whose_permissions_took_the_tool_is_not_sent_to_it(self):
        assert "local_pc_computer" not in _described(
            "darwin", hidden=frozenset({"local_pc_computer"})
        )

    def test_one_that_lost_only_the_catalog_tool_still_has_the_one_that_acts(self):
        assert _ALSO in _described(
            "darwin", hidden=frozenset({"local_pc_computer_tools"})
        )

    def test_with_no_turn_to_ask_it_names_nothing(self):
        """The search index describes the tool with no chat in context."""
        description = _described("darwin", turn_knows_its_computer=False)

        assert "local_pc_computer" not in description
        assert _NAMED in description


def test_a_cloud_chat_is_told_neither():
    with patch(
        "backend.copilot.tools.bash_exec.get_current_sandbox", return_value=None
    ):
        description = BashExecTool().description

    assert "AutoGPT" not in description
    assert "local_pc_computer" not in description
