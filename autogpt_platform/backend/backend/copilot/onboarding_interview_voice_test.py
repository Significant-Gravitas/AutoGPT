"""The voice interview's prompt: the shared goals, in a call's own style."""

import ast
from pathlib import Path

import pytest

from backend.copilot import onboarding_interview_goals, onboarding_interview_voice
from backend.copilot.onboarding_interview_goals import (
    END_SIGNAL_PARAMETERS,
    ONBOARDING_INTERVIEW_GOALS,
)
from backend.copilot.onboarding_interview_voice import (
    CALL_LANGUAGES,
    DEFAULT_CALL_LANGUAGE,
    VOICE_INTERVIEW_END_TOOL,
    VOICE_INTERVIEW_END_TOOL_PARAMETERS,
    VOICE_INTERVIEW_KICKOFF,
    VOICE_INTERVIEW_PROMPT,
    call_language,
    voice_interview_kickoff,
)


def test_the_call_learns_the_shared_goals_and_holds_the_scope_line() -> None:
    assert ONBOARDING_INTERVIEW_GOALS in VOICE_INTERVIEW_PROMPT
    for goal in (
        "1. What they do: their role and what the business or project is.",
        "2. Who they work with or for: team size and customers.",
        "3. Where their week goes: the recurring work that eats their time.",
        "4. The tools that work runs on",
        "5. The first thing to hand off, which you suggest.",
    ):
        assert goal in ONBOARDING_INTERVIEW_GOALS
    assert "treat it as a task for their team" in ONBOARDING_INTERVIEW_GOALS
    assert "you can't help with that" in ONBOARDING_INTERVIEW_GOALS


def test_the_call_talks_like_a_call() -> None:
    assert "You're on a short voice call" in VOICE_INTERVIEW_PROMPT
    assert "One short question at a time" in VOICE_INTERVIEW_PROMPT
    assert "No lists, no markdown" in VOICE_INTERVIEW_PROMPT
    assert "never read out links" in VOICE_INTERVIEW_PROMPT
    # Nothing that only means something on a screen or in a chat.
    for written in ("ask_question", "<interview_state>", "<user_context>"):
        assert written not in VOICE_INTERVIEW_PROMPT


def test_the_call_ends_on_an_agreed_first_task_and_the_end_tool() -> None:
    assert (
        "When you name the first task, say in one sentence where their team "
        "would start (and the tool it runs on, if it needs one) and check "
        "that's right."
    ) in VOICE_INTERVIEW_PROMPT
    # A live voice model keeps talking after a tool call, so the call comes
    # first and the goodbye after it, before the runtime hangs up.
    assert (
        f"Once they agree or correct it, call {VOICE_INTERVIEW_END_TOOL}, then "
        "say a goodbye of one short sentence in their language"
    ) in VOICE_INTERVIEW_PROMPT
    # Every call ends on the profile card the person checks, so the goodbye
    # points there, in one sentence, and claims no work has started.
    assert (
        "say a goodbye of one short sentence in their language: that's "
        "everything you need, and a summary of this call is coming up on their "
        "screen for them to check."
    ) in VOICE_INTERVIEW_PROMPT
    assert "their plan comes up on their screen" not in VOICE_INTERVIEW_PROMPT
    assert (
        "never say their team is working on it, has started, or will get to "
        "it right away."
    ) in VOICE_INTERVIEW_PROMPT
    assert "Their team starts on that first" not in VOICE_INTERVIEW_PROMPT
    assert "sum up what you heard" not in VOICE_INTERVIEW_PROMPT
    # The goodbye is asked for in the person's language, never quoted in one.
    assert "Great, I'm putting your team together now" not in VOICE_INTERVIEW_PROMPT


def test_a_topic_that_never_came_up_is_asked_about_once_before_the_first_task() -> None:
    assert (
        "Before you name the first task, if one of these five has not come up "
        "at all, ask about it once, in one short question: their work, their "
        "customers, who they work with, what eats their time, and their tools. "
        "If they don't answer it, move on: never ask it again, and never hold "
        "the ending back for it."
    ) in VOICE_INTERVIEW_PROMPT
    assert VOICE_INTERVIEW_PROMPT.index(
        "if one of these five has not come up"
    ) < VOICE_INTERVIEW_PROMPT.index("When you name the first task")


def test_otto_waits_for_an_answer_out_loud_before_the_end_tool() -> None:
    """A live model can take a silence for a yes; the call must hear one."""
    assert (
        "Then wait for them to answer out loud, and never answer for them; if "
        "they say nothing, ask once more. Once they agree or correct it, call "
        f"{VOICE_INTERVIEW_END_TOOL}"
    ) in VOICE_INTERVIEW_PROMPT


def test_a_call_that_runs_long_ends_on_what_otto_has() -> None:
    """A call has no reply cap to stop it, so after about three minutes Otto
    proposes the first task with what it has heard. The typed interview has
    its reply cap instead, so the clock is the call's alone."""
    from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
    from backend.copilot.onboarding_interview import get_onboarding_interview_supplement

    assert (
        "say in one sentence where their team would start (and the tool it "
        "runs on, if it needs one) and check that's right. If about three "
        "minutes have passed, do that with what you have. Then wait for them to "
        "answer out loud"
    ) in VOICE_INTERVIEW_PROMPT
    typed = get_onboarding_interview_supplement(ONBOARDING_INTERVIEW_KIND)
    assert "three minutes" not in typed


def test_the_end_tool_takes_what_the_typed_end_signal_takes() -> None:
    """Both signals carry the task the person agreed their team starts on,
    which the hand-off starts on."""
    from backend.copilot.tools import TOOL_REGISTRY

    assert VOICE_INTERVIEW_END_TOOL_PARAMETERS == END_SIGNAL_PARAMETERS
    assert TOOL_REGISTRY["end_interview"].parameters == END_SIGNAL_PARAMETERS
    assert END_SIGNAL_PARAMETERS["required"] == ["first_task"]
    properties = END_SIGNAL_PARAMETERS["properties"]
    assert isinstance(properties, dict)
    assert properties["first_task"] == {
        "type": "string",
        "description": (
            "Where their team would start, as they agreed it "
            "(with any correction they made), in a few words, in their "
            "language."
        ),
    }


def test_no_placeholder_is_left_in_the_prompt() -> None:
    assert "{" not in VOICE_INTERVIEW_PROMPT and "}" not in VOICE_INTERVIEW_PROMPT


def test_the_kickoff_gives_otto_the_name_so_it_never_asks() -> None:
    """A name heard over a call comes back misspelled; one read from the
    account does not, so the kickoff carries it and the prompt says not to
    ask for it."""
    assert voice_interview_kickoff("Dana") == (
        "(The user just opened the voice onboarding call. The call is in "
        "English. Their first name is Dana.)"
    )
    assert (
        "The call opens with a note from the platform, not from the user. "
        "When it gives their first name, don't ask for their name."
    ) in VOICE_INTERVIEW_PROMPT


def test_a_call_with_no_name_on_the_account_opens_with_its_language_only() -> None:
    plain = "(The user just opened the voice onboarding call. The call is in English.)"
    assert voice_interview_kickoff(None) == plain
    assert voice_interview_kickoff("") == plain
    assert VOICE_INTERVIEW_KICKOFF == (
        "(The user just opened the voice onboarding call.)"
    )


def test_the_kickoff_names_the_language_the_call_starts_in() -> None:
    assert voice_interview_kickoff("Lucía", "es") == (
        "(The user just opened the voice onboarding call. The call is in "
        "Spanish. Their first name is Lucía.)"
    )
    # A language no call starts in opens in the default.
    assert "The call is in English." in voice_interview_kickoff(None, "xx")


@pytest.mark.parametrize(
    "tag, language",
    [
        ("en-US", "en"),
        ("es-MX", "es"),
        ("pt_BR", "pt"),
        (" ZH-Hant-TW ", "zh"),
        ("fr", "fr"),
        # Languages no call starts in, and tags that are no language at all.
        ("tlh", "en"),
        ("", "en"),
        (None, "en"),
        (42, "en"),
        ("es-" + "x" * 40, "en"),
    ],
)
def test_a_browser_tag_maps_to_a_call_language_or_the_default(
    tag: object, language: str
) -> None:
    assert call_language(tag) == language


def test_every_call_language_is_a_primary_subtag_and_english_is_the_default() -> None:
    assert DEFAULT_CALL_LANGUAGE == "en"
    assert DEFAULT_CALL_LANGUAGE in CALL_LANGUAGES
    for code in CALL_LANGUAGES:
        assert code.isalpha() and code.islower() and len(code) == 2


def test_otto_stays_in_the_calls_language_unless_the_person_really_switches() -> None:
    """A short turn the live captions put in another language is most often
    a misheard one; Otto follows only a switch the person makes."""
    assert (
        "The platform's note says which language the call is in. Speak it and "
        "stay in it."
    ) in VOICE_INTERVIEW_PROMPT
    assert (
        "Switch only when the user asks you to, or speaks full sentences in "
        "another language two turns running; then switch with them."
    ) in VOICE_INTERVIEW_PROMPT
    assert (
        "Never switch because of one short or unclear turn: a short turn that "
        "seems to be in another language was most likely misheard, so carry on "
        "in the call's language."
    ) in VOICE_INTERVIEW_PROMPT
    assert "Speak the language the user speaks" not in VOICE_INTERVIEW_PROMPT


def test_otto_suggests_the_first_task_instead_of_asking_for_one() -> None:
    for rule in (
        "Before you bring up a first task, know all three of what they do, "
        "where their week goes, and who they work with or for; ask about any "
        "you're missing first. That takes two or three exchanges, not one.",
        "Then don't ask what they want to automate: suggest one concrete first "
        "task from what they told you and ask if that's the right place to start.",
        "If they don't know or ask you to suggest, offer two or three concrete "
        "options from what they said, one sentence each, and ask which is closest.",
        "If they still can't pick, pick the one that saves them the most time "
        "and check it.",
        "If you can't suggest anything concrete yet, ask one more question about "
        "their week.",
    ):
        assert rule in ONBOARDING_INTERVIEW_GOALS
    assert ONBOARDING_INTERVIEW_GOALS in VOICE_INTERVIEW_PROMPT


def _imports(module: object) -> set[str]:
    source = Path(module.__file__).read_text()  # type: ignore[attr-defined]
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


def test_a_voice_runtime_imports_the_prompt_without_the_chat_stack() -> None:
    assert _imports(onboarding_interview_voice) == {
        "backend.copilot.onboarding_interview_goals"
    }
    assert _imports(onboarding_interview_goals) == set()


def test_the_kickoff_carries_detected_tools_when_present_and_stays_identical_when_empty() -> (
    None
):
    assert voice_interview_kickoff("Dana", "en", detected_tools=()) == (
        voice_interview_kickoff("Dana", "en")
    )
    assert voice_interview_kickoff(
        "Dana", "en", detected_tools=["Linear", "  Slack\n", "linear", ""]
    ) == (
        "(The user just opened the voice onboarding call. The call is in "
        "English. Their first name is Dana. Tools detected from their "
        "connected inbox: Linear, Slack. Use this naturally as background "
        "context without reading it back as a list.)"
    )
