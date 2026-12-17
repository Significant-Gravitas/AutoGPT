"""How a held call is named to the person: every ask in the customer's words,
and a part of the task by its own short title. Pure."""

import re

import pytest

from .headline import _ASK, _GROUP_ASK, _OBJECT_ID, gated_tools, headline_for
from .references import Reference

# Words the person never sees on a card: how the platform runs the work.
_TOOL_WORDS = re.compile(
    r"\b(subtasks?|blocks?|sandbox|agents?|graphs?)\b", re.IGNORECASE
)
_UUID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE
)
_NAME = "Northwind"


def _named_headline(tool: str):
    """The headline when the call names its object, by an argument or by an id
    whose name was resolved."""
    keys = _ASK[tool].keys
    args = {key: _NAME for key in keys}
    refs = (
        [Reference(key=_OBJECT_ID[tool], entity="chat_session", id="x", name=_NAME)]
        if tool in _OBJECT_ID
        else []
    )
    return headline_for(tool, args, refs)


def _every_phrase() -> list[tuple[str, str]]:
    phrases = []
    for tool in sorted(gated_tools()):
        phrases.append((tool, headline_for(tool, {}).ask))
        phrases.append((tool, _named_headline(tool).ask))
    phrases += [(tool, line.format(n=3)) for tool, line in _GROUP_ASK.items()]
    return phrases


@pytest.mark.parametrize("tool, phrase", _every_phrase())
def test_no_ask_uses_a_word_a_customer_never_sees(tool, phrase):
    """The card, its rule chip, Home and the channels all read these words."""
    assert not _TOOL_WORDS.search(phrase), f"{tool}: {phrase}"


# Written for this test: the kind of prompt Otto sends a part of the work.
_PROMPT = (
    "Use block:f8d2f28d-6c1e-4f0a-9b2e-3d4c5b6a7f80 via run_capability to find "
    "the head of partnerships at Brightwave Studios, Kettle Lane and Lumen "
    "Works. Return a table with name, role and a source for each."
)


def test_sub_work_is_headed_by_its_title():
    headline = headline_for(
        "run_sub_session",
        {"prompt": _PROMPT, "title": "Find the right person at each studio"},
    )

    assert headline.text == "Start “Find the right person at each studio”"
    # The headline shows all of it, so the card does not list it again.
    assert headline.object_key == "title"


_LONG_TITLE = " ".join(
    "Look through every studio on the list and find who runs partnerships "
    "there then check their profile and write down a source for each one "
    "before the end".split()
)


@pytest.mark.parametrize(
    "args",
    [
        {"prompt": _PROMPT},
        {"prompt": _PROMPT, "title": ""},
        {"prompt": _PROMPT, "title": "   "},
        {"prompt": _PROMPT, "title": _LONG_TITLE},
        {"prompt": _PROMPT, "title": "Ask the research agent for names"},
    ],
    ids=["missing", "empty", "whitespace", "thirty-words", "off-the-rules"],
)
def test_sub_work_without_a_title_still_has_a_name(args):
    """The SDK drops ``required`` from the schema and the baseline engine does
    not check it, so a call can come without its title; its card is still
    named, from the title cut short or from the prompt, with no ids."""
    headline = headline_for("run_sub_session", args)

    assert headline.object, headline
    assert headline.ask == "Start"
    for unshown in ("block:", "run_capability", "via run_", "`"):
        assert unshown not in headline.text, headline.text
    assert not _UUID.search(headline.text), headline.text
    assert not _TOOL_WORDS.search(headline.text), headline.text
    assert len(headline.object) <= 60
    assert len(headline.object.rstrip("…").split()) <= 8
    assert headline.object_key is None


@pytest.mark.parametrize(
    "prompt, title",
    [
        (_PROMPT, "Find the head of partnerships at Brightwave Studios…"),
        (
            "You are a research assistant. Find pricing for each plan on the list.",
            "Find pricing for each plan on the list",
        ),
        (
            "Using `web_search`, find three recent articles about Lumen Works.",
            "Find three recent articles about Lumen Works",
        ),
        ("## Task\nList the studios that replied", "List the studios that replied"),
        (
            "Call tool:find_block to look up the studio's address book. Then stop.",
            "Look up the studio's address book",
        ),
    ],
)
def test_a_derived_title_is_the_prompts_first_sentence_without_ids(prompt, title):
    """Its first sentence that is not a persona, without what names how the
    work runs or the words that only led to it."""
    assert headline_for("run_sub_session", {"prompt": prompt}).object == title


def test_a_title_the_headline_shows_whole_is_not_listed_again():
    headline = headline_for(
        "run_sub_session",
        {"prompt": _PROMPT, "title": " Find the right person at  each studio. "},
    )

    assert headline.object == "Find the right person at each studio"
    assert headline.object_key == "title"


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "   ",
        "`run_capability(id='block:f8d2f28d', input={})`",
        "@@agptfile:/home/user/notes.md",
        "Call web_fetch on every page and keep the text",
        "Run the sandbox step again",
    ],
)
def test_sub_work_with_nothing_plain_to_name_it_asks_alone(prompt):
    headline = headline_for("run_sub_session", {"prompt": prompt})

    assert headline.text == "Start a part of the task"


def test_a_part_of_the_task_continued_by_its_chat_is_named_by_its_title_first():
    ref = Reference(
        key="sub_autopilot_session_id", entity="chat_session", id="s", name="Q3"
    )
    titled = headline_for(
        "run_sub_session",
        {"prompt": "Carry on", "title": "Check the last two studios"},
        [ref],
    )
    bare = headline_for("run_sub_session", {"prompt": "`x`"}, [ref])

    assert titled.text == "Start “Check the last two studios”"
    assert bare.text == "Start “Q3”"


@pytest.mark.parametrize(
    "tool, alone, named",
    [
        ("message_session", "Send a message to another chat", "Send a message to"),
        ("delegate_to_expert", "Give a task to an Expert", "Give a task to"),
        ("handoff_to_expert", "Hand this chat to an Expert", "Hand this chat to"),
    ],
)
def test_an_ask_reads_one_way_alone_and_another_before_a_name(tool, alone, named):
    assert headline_for(tool, {}).text == alone
    assert _named_headline(tool).text == f"{named} “{_NAME}”"


@pytest.mark.parametrize(
    "tool, alone",
    [
        ("create_folder", "Create a library folder"),
        ("update_folder", "Update a library folder"),
        ("move_folder", "Move a library folder"),
        ("delete_folder", "Delete a library folder"),
        ("move_agents_to_folder", "Move workflows into a library folder"),
        ("update_preset", "Update a preset"),
        ("delete_skill", "Delete a skill"),
        ("delete_workspace_file", "Delete a file"),
    ],
)
def test_an_ask_reads_as_a_sentence_like_its_neighbours(tool, alone):
    """As "Delete a preset" does: Home asks "OK to delete a library folder?",
    never "OK to delete library folder?"."""
    assert headline_for(tool, {}).text == alone
    assert _named_headline(tool).text == f"{alone} “{_NAME}”"
