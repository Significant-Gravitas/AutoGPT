"""What a tool says where computer use is turned on on a computer and is
not working there (SECRT-4001).

The product owner's Mac had not yet been allowed Accessibility or Screen
Recording. Asked what was on the screen, the model ran `screencapture`, and
told him to turn Screen Recording on "for the app that runs me (Terminal or
similar)". The app in his list was AutoGPT.
"""

import pytest

from backend.copilot.local_pc_access import (
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
    SCREEN_TOOLS,
)
from backend.copilot.local_pc_problems import (
    commands_run_as,
    not_working_refusal,
    not_working_sentence,
    not_working_tell,
    screen_also,
)

_MAC = '"Nicks-MacBook-Pro"'
_MACOS_WORDS = ("accessibility", "screen_recording", "accessibility+screen_recording")
_OTHER_WORDS = ("missing", "not_starting", "no_desktop")


class TestWhatMacOSHasNotAllowed:
    def test_both_switches_are_named_with_where_they_are_and_what_comes_after(self):
        assert not_working_sentence("accessibility+screen_recording", _MAC) == (
            'Computer use is not working on "Nicks-MacBook-Pro": macOS has not '
            "allowed it yet. The user allows it on that computer in System "
            "Settings, under Privacy & Security: they turn AutoGPT on under "
            "Accessibility and under Screen Recording, then start AutoGPT again. "
            'It is in those lists as "AutoGPT"; where AutoGPT was installed from '
            "a command line instead, it is there as `autogpt-shim` or as the "
            "terminal that started it. After that the user is asked to "
            "approve computer use on that computer where they have not "
            "already, and then it works."
        )

    @pytest.mark.parametrize(
        ("word", "names", "leaves_out"),
        [
            (
                "accessibility",
                "AutoGPT on under Accessibility, then",
                "Screen Recording",
            ),
            ("screen_recording", "AutoGPT on under Screen Recording, then", "Accessib"),
        ],
    )
    def test_one_switch_is_named_alone(self, word: str, names: str, leaves_out: str):
        """Sent to a switch that is already on, a person turns nothing on."""
        sentence = not_working_sentence(word, _MAC)

        assert names in sentence
        assert leaves_out not in sentence

    @pytest.mark.parametrize("word", _MACOS_WORDS)
    def test_the_app_is_named_as_macos_lists_it(self, word: str):
        sentence = not_working_sentence(word, _MAC)

        assert 'It is in those lists as "AutoGPT"' in sentence
        # The model's own guess, for a person whose list had AutoGPT in it.
        assert "Terminal" not in sentence
        assert "the app that runs" not in sentence

    @pytest.mark.parametrize("word", _MACOS_WORDS)
    def test_an_install_from_a_command_line_is_sent_to_what_its_list_shows(
        self, word: str
    ):
        """The platform cannot tell the app from an install made from a
        command line, where macOS lists the program or the terminal."""
        assert (
            "where AutoGPT was installed from a command line instead, it is "
            "there as `autogpt-shim` or as the terminal that started it."
            in not_working_sentence(word, _MAC)
        )

    @pytest.mark.parametrize("word", _MACOS_WORDS)
    def test_it_is_not_called_a_switch_of_autogpts_that_is_off(self, word: str):
        """Told to turn computer use on, a person finds it on."""
        sentence = not_working_sentence(word, _MAC)

        assert "Computer use is off" not in sentence
        assert "--disable-computer-use" not in sentence
        assert "icon by the clock" not in sentence


class TestWhatElseKeepsItFromWorking:
    @pytest.mark.parametrize(
        ("word", "says"),
        [
            (
                "missing",
                'Computer use is not working on "Nicks-MacBook-Pro": a part it '
                "needs is missing from that computer. AutoGPT's logs on that "
                "computer say how to add it.",
            ),
            (
                "not_starting",
                'Computer use is not working on "Nicks-MacBook-Pro": a part it '
                "needs did not start. AutoGPT's logs on that computer say why.",
            ),
            (
                "no_desktop",
                'Computer use is not working on "Nicks-MacBook-Pro": AutoGPT '
                "found no desktop to control on that computer.",
            ),
        ],
    )
    def test_each_word_of_the_computers_has_its_sentence(self, word: str, says: str):
        assert not_working_sentence(word, _MAC) == says

    def test_a_word_from_a_newer_app_says_only_what_is_known(self):
        sentence = not_working_sentence("a_word_of_next_year", _MAC)

        assert sentence == (
            'Computer use is turned on on "Nicks-MacBook-Pro" and is not '
            "working there. AutoGPT on that computer says why."
        )
        assert "a_word_of_next_year" not in sentence

    @pytest.mark.parametrize("word", [*_OTHER_WORDS, "a_word_of_next_year"])
    def test_none_of_them_sends_the_user_to_macos(self, word: str):
        assert "macOS" not in not_working_sentence(word, _MAC)
        assert "System Settings" not in not_working_sentence(word, _MAC)


class TestWhatTheModelDoesWithIt:
    @pytest.mark.parametrize("name", sorted(SCREEN_TOOLS))
    @pytest.mark.parametrize("word", [*_MACOS_WORDS, *_OTHER_WORDS, "newer"])
    def test_a_refusal_leads_with_the_tool_that_did_not_run(self, name: str, word: str):
        refusal = not_working_refusal(name, word, _MAC)

        assert refusal.startswith(f"`{name}` did not run. Computer use is ")
        assert not_working_sentence(word, _MAC) in refusal
        assert refusal.endswith(not_working_tell(word))

    @pytest.mark.parametrize("word", _MACOS_WORDS)
    def test_for_macos_it_tells_the_user_what_to_allow_and_where(self, word: str):
        assert not_working_tell(word) == (
            "Tell the user what macOS has not allowed and where they allow it, "
            "as said here."
        )

    @pytest.mark.parametrize("word", [*_OTHER_WORDS, "newer"])
    def test_otherwise_it_tells_the_user_what_is_not_working(self, word: str):
        assert not_working_tell(word) == (
            "Tell the user what is not working, as said here."
        )

    @pytest.mark.parametrize("word", [*_MACOS_WORDS, *_OTHER_WORDS, "newer"])
    def test_it_is_never_told_to_offer_no_other_way(self, word: str):
        """The owner, of the model seeing his screen with a command and
        AppleScript while computer use was not allowed: "i think we should
        also allow the apple script thing probably. that makes sense."""
        refusal = not_working_refusal(LOCAL_PC_COMPUTER_TOOL, word, _MAC)

        assert "no other way" not in refusal
        assert "Don't" not in refusal


class TestWhoseNameACommandRunsUnder:
    def test_on_a_mac_it_is_autogpt_or_what_a_command_line_install_shows(self):
        assert commands_run_as("darwin") == (
            "Commands run as AutoGPT on that computer: what macOS asks the user "
            "to allow for a command, and what its Privacy & Security lists show, "
            'is named "AutoGPT"; where AutoGPT was installed from a command line '
            "instead, the name is `autogpt-shim` or the terminal's."
        )

    def test_the_computers_own_spelling_of_its_system_is_taken(self):
        assert commands_run_as("Darwin") == commands_run_as("darwin")

    @pytest.mark.parametrize("platform", ["windows", "linux", "wsl2", ""])
    def test_off_a_mac_nothing_is_said(self, platform: str):
        """Windows asks a person nothing of this kind, and nothing on Linux
        names a program for it."""
        assert commands_run_as(platform) == ""


class TestTheScreenHasAToolOfItsOwn:
    @pytest.mark.parametrize(
        "tools", [SCREEN_TOOLS, frozenset({LOCAL_PC_COMPUTER_TOOL})]
    )
    def test_a_turn_that_has_the_tool_that_acts_is_told_of_it(
        self, tools: frozenset[str]
    ):
        assert screen_also(tools) == (
            "To see the screen or work in an app's window, this chat also has "
            "`local_pc_computer`."
        )

    @pytest.mark.parametrize(
        "tools", [frozenset(), frozenset({LOCAL_PC_COMPUTER_TOOLS_TOOL})]
    )
    def test_a_turn_without_it_is_sent_nowhere(self, tools: frozenset[str]):
        assert screen_also(tools) == ""

    def test_a_command_is_not_ruled_out(self):
        sentence = screen_also(SCREEN_TOOLS)

        assert " also has " in sentence
        assert "instead" not in sentence
        assert "not" not in sentence.split()
