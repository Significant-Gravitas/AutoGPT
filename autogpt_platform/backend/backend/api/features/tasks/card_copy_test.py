"""The words on Home cards: the Expert asks in first person. Pure."""

import re
from datetime import datetime, timezone

import pytest

from backend.api.features.onboarding_dump import intro, role_task_sets
from backend.copilot.gate.headline import _ASK, _OBJECT_ID, gated_tools, headline_for
from backend.copilot.gate.reads import read_headline
from backend.copilot.gate.references import Reference
from backend.copilot.tasks.level1 import PAUSED
from backend.copilot.tasks.words import SIGN_IN, fallback_title, lower_first
from backend.copilot.turn_pause import TurnPause
from backend.data.expert_task_models import ExpertTaskStep

from .answered import TaskAnswered
from .card_copy import WHY_NOW, answered_line, approvals_ask, idea_ask, result_lead
from .feed_fixtures import NOW, OFFSITE, RESULT_LEADS, S, compose, task_row
from .models import ApprovalPart
from .views import ViewInputs, task_view


def test_idea_asks_in_first_person():
    assert (
        idea_ask("Find 20 design agencies in Berlin")
        == "Want me to find 20 design agencies in Berlin?"
    )
    assert idea_ask("LinkedIn posts for the week.") == (
        "Want me to start “LinkedIn posts for the week”?"
    )
    assert idea_ask("A digest of yesterday's orders") == (
        "Want me to start “A digest of yesterday's orders”?"
    )


def test_an_idea_whose_title_is_no_verb_is_quoted_not_asked_as_one():
    title = (
        "every Monday, a churn and trial-to-paid digest with what moved and "
        "why, in Slack"
    )
    assert idea_ask(title) == f"Want me to start “{title}”?"
    assert idea_ask("Weekly numbers in one place") == (
        "Want me to start “Weekly numbers in one place”?"
    )


def test_an_idea_asks_its_stored_sentence_as_written():
    ask = "Want a churn and trial-to-paid digest every Monday, in Slack?"
    assert idea_ask("every Monday, a churn digest", ask) == ask
    assert idea_ask("Find 20 agencies", "  ") == "Want me to find 20 agencies?"


def test_every_role_set_and_generic_starter_title_is_asked_as_something_to_do():
    assert idea_ask(
        "Build a list of 25 companies that look like your best customers"
    ) == ("Want me to build a list of 25 companies that look like your best customers?")
    titles = [
        task.title
        for tasks in role_task_sets.ROLE_FALLBACK_TASKS.values()
        for task in tasks
    ]
    titles += [prompt.title for prompt in intro.fallback_prompts()]
    for title in titles:
        assert idea_ask(title) == f"Want me to {lower_first(title)}?", title


def test_stuck_names_the_step_that_failed():
    task = task_row(
        "t",
        S.STUCK,
        steps=[
            ExpertTaskStep(name="List them", state="done"),
            ExpertTaskStep(name="Export the invoices", state="failed"),
        ],
    )
    card = compose([task]).cards[0]
    assert card.kind == "stuck"
    assert "Export the invoices" in card.ask


def test_a_task_paused_for_budget_asks_to_carry_on():
    daily = TurnPause(reason="daily").summary
    feed = compose(
        [
            task_row("budget", S.NEEDS_YOU, waiting_on=daily, age_hours=3),
            task_row("plain", S.NEEDS_YOU, waiting_on=PAUSED, age_hours=2),
        ]
    )
    cards = {card.task.id: card for card in feed.cards}
    assert cards["budget"].ask == (
        "I paused to stay within today's budget. Want me to carry on?"
    )
    assert cards["plain"].ask == "I paused. Want me to carry on?"
    for card in cards.values():
        assert card.why_now != WHY_NOW["question"]
        assert card.why_now.startswith("Nothing more runs")


def _parts(count: int, tool: str = "") -> list[ApprovalPart]:
    at = datetime(2026, 12, 1, tzinfo=timezone.utc)
    return [
        ApprovalPart(review_id=f"r{n}", tool_call_id=f"c{n}", tool=tool, created_at=at)
        for n in range(count)
    ]


@pytest.mark.parametrize(
    "tool, ask, count, line",
    [
        (
            "create_folder",
            "Create a library folder",
            10,
            "OK to create these 10 library folders?",
        ),
        ("post_to_chat_platform", "Post a message", 2, "OK to post these 2 messages?"),
        ("delete_schedule", "Delete a schedule", 3, "OK to delete these 3 schedules?"),
        (
            "setup_agent_webhook_trigger",
            "Set up the trigger",
            2,
            "OK to set up these 2 triggers?",
        ),
        ("bash_exec", "Run a command", 2, "OK to run these 2 commands?"),
        (
            "install_expert_workflow",
            "Give an Expert a workflow",
            3,
            "OK to give an Expert a workflow, all 3?",
        ),
        (
            "memory_forget_confirm",
            "Forget memories",
            3,
            "OK to forget memories, all 3?",
        ),
        ("web_fetch", "Let Max read", 3, "OK to let Max read, all 3?"),
        ("run_capability", "Reply to inquiry", 4, "OK to reply to inquiry, all 4?"),
        ("run_capability", "Approve", 5, "OK to approve, all 5?"),
    ],
)
def test_a_grouped_ask_names_what_the_approvals_are(tool, ask, count, line):
    assert approvals_ask(ask, _parts(count, tool)) == line


def test_a_group_of_one_thing_asks_for_it_by_name():
    parts = _parts(3, "run_capability")
    for part in parts:
        part.headline = "Run “Gmail Send”"

    assert approvals_ask("Run", parts) == "OK to run “Gmail Send”, all 3?"


def test_parts_of_the_task_ask_together_by_what_they_are():
    titles = [
        "Find the right person at each studio",
        "Draft an intro for each person",
        "Check each studio's recent work",
    ]
    parts = _parts(3, "run_sub_session")
    for part, title in zip(parts, titles):
        part.headline = headline_for(
            "run_sub_session", {"prompt": "Do it.", "title": title}
        ).text

    assert approvals_ask("Start", parts) == "OK to start these 3 parts of the task?"


def test_a_group_ask_follows_the_tool_not_words_another_tool_shares():
    """A block's preview may ask in a tool's own words; it is not that tool."""
    parts = _parts(3, "run_capability")
    for n, part in enumerate(parts):
        part.headline = f"Create a library folder “Client {n}”"

    assert approvals_ask("Create a library folder", parts) == (
        "OK to create a library folder, all 3?"
    )


def test_named_parts_with_no_group_ask_are_counted_in_the_plain_ask():
    """“Give a task to” reads only before a name; several names count the
    ask that stands alone."""
    parts = _parts(3, "delegate_to_expert")
    for part, name in zip(parts, ("Ada", "Bo", "Cy")):
        part.headline = f"Give a task to “{name}”"
    same = _parts(2, "delegate_to_expert")
    for part in same:
        part.headline = "Give a task to “Ada”"

    assert approvals_ask("Give a task to", parts) == (
        "OK to give a task to an Expert, all 3?"
    )
    assert approvals_ask("Give a task to", same) == (
        "OK to give a task to “Ada”, all 2?"
    )


_ARTICLE_AFTER_COUNT = re.compile(
    r"these \d+ (a|an|the|another|this|these|your|my|our|up)\b"
)


def _named_parts(tool: str) -> tuple[str, list[ApprovalPart]]:
    """Three held calls of *tool*, each naming another object, and the ask
    their headlines open with."""
    parts = _parts(3, tool)
    ask = ""
    for part, name in zip(parts, ("Ada", "Bo", "Cy")):
        args = {key: name for key in _ASK[tool].keys}
        refs = (
            [Reference(key=_OBJECT_ID[tool], entity="chat_session", id="x", name=name)]
            if tool in _OBJECT_ID
            else []
        )
        headline = headline_for(tool, args, refs)
        part.headline, ask = headline.text, headline.ask
    return ask, parts


def _grouped_lines() -> list[tuple[str, str]]:
    lines = []
    for tool in sorted(gated_tools()):
        alone = headline_for(tool, {}).ask
        lines.append((alone, approvals_ask(alone, _parts(3, tool))))
        named, parts = _named_parts(tool)
        lines.append((alone, approvals_ask(named, parts)))
    for tool in ("web_fetch", "read_workspace_file", "unknown_tool"):
        for args in ({}, {"url": "https://example.com/a"}):
            ask = read_headline(tool, args, "Max").ask
            lines.append((ask, approvals_ask(ask, _parts(3, tool))))
    return lines


@pytest.mark.parametrize("ask, line", _grouped_lines())
def test_every_gated_ask_reads_right_as_a_group(ask, line):
    """Every ask the gate can make, grouped, whether its calls name their
    objects or not: either it names the things ("these 3 schedules") or it
    keeps its own words, as they read alone, and counts them."""
    assert line.startswith("OK to ") and line.endswith("?")
    assert not _ARTICLE_AFTER_COUNT.search(line), line
    assert not re.search(r"these \d+ .*\b(a|an|another)\b", line), line
    for word in ask.split():
        if word.endswith("s"):
            assert f"{word}es" not in line, line
    assert not re.search(r"\b\w+eds\b", line), line
    if "these 3" not in line:
        assert line == f"OK to {lower_first(ask)}, all 3?", line


def test_one_approval_asks_its_own_headline():
    [part] = _parts(1)
    part.headline = "Create a library folder “Client notes”"

    assert approvals_ask("Create a library folder", [part]) == (
        "OK to create a library folder “Client notes”?"
    )


_LONG_ASK = "Make a folder for each of my ten clients and put last month invoices in it"


@pytest.mark.parametrize(
    "title, ask",
    [
        ("Write the weekly report", "I finished “Write the weekly report”."),
        ("Write the report.", "I finished “Write the report”."),
        ("Can you find 20 agencies?", "I finished “Can you find 20 agencies?”"),
        ("Hello!", "I finished “Hello!”"),
        (
            fallback_title([], _LONG_ASK),
            "I finished “Make a folder for each of my ten clients and put last…”",
        ),
    ],
)
def test_a_finished_title_is_quoted_with_one_closing_mark(title, ask):
    """A title that ends a sentence of its own ("?", "!", or "…" where it was
    cut) closes the line; any other gets a full stop after the quote."""
    done = task_row("t", S.DONE, finished_at=NOW, title=title)

    [card] = compose([], finished=[done]).cards

    assert card.ask == ask


@pytest.mark.parametrize(
    "approved, declined, question, name, line",
    [
        (3, 2, False, "Nadia", "3 approved. Nadia is on it."),
        (1, 0, False, "Nadia", "1 approved. Nadia is on it."),
        (0, 5, False, "Nadia", "None approved. Nadia is carrying on without them."),
        (0, 1, False, "Nadia", "None approved. Nadia is carrying on without it."),
        (0, 0, True, "Nadia", "Nadia has your answer."),
        (3, 2, False, "", "3 approved."),
        (0, 2, False, "", "None approved."),
        (0, 0, True, "", "Your answer is in."),
        # Approvals whose results the chat has not got yet: nothing counted.
        (0, 0, False, "Nadia", "Nadia has your answer."),
        (0, 0, False, "", "Your answer is in."),
    ],
)
def test_an_answer_in_flight_says_what_was_answered_and_who_carries_on(
    approved, declined, question, name, line
):
    answered = TaskAnswered(
        approved=approved, declined=declined, question=question, at=NOW
    )

    assert answered_line(answered, name) == line


@pytest.mark.parametrize("result, lead", RESULT_LEADS)
def test_a_result_leads_with_what_was_found_else_its_line_else_its_title(result, lead):
    done = task_row("t", S.DONE, finished_at=NOW, title=OFFSITE, result=result)

    assert result_lead(task_view(done, ViewInputs())) == lead


def _steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


@pytest.mark.parametrize(
    "waiting_on, steps, ask",
    [
        pytest.param(
            "You to connect Reddit",
            _steps(("Read new posts", "doing"), ("Write the summary", "todo")),
            "Connect Reddit so I can read new posts?",
            id="the step in progress",
        ),
        pytest.param(
            "You to connect GitHub",
            _steps(("Read new issues", "done"), ("Sort them by label", "todo")),
            "Connect GitHub so I can sort them by label?",
            id="the first step not done",
        ),
        pytest.param(
            "You to connect GitHub and Notion",
            _steps(("Draft the notes", "doing")),
            "Connect GitHub and Notion so I can draft the notes?",
            id="two apps",
        ),
        pytest.param(
            "You to connect GitHub",
            _steps(("Issues overview", "doing")),
            "Connect GitHub so I can go on?",
            id="a step that is not something to do",
        ),
        pytest.param(
            "You to connect GitHub",
            [],
            "Connect GitHub so I can go on?",
            id="no steps",
        ),
        pytest.param(
            SIGN_IN,
            _steps(("Read new posts", "doing")),
            "Can you connect the account I need?",
            id="no app named",
        ),
    ],
)
def test_a_sign_in_card_names_the_app_and_what_it_is_for(waiting_on, steps, ask):
    """The Expert asks for the app by name, and says what it needs it for:
    the step it is on, when that names something to do."""
    task = task_row("t", S.NEEDS_YOU, steps=steps, waiting_on=waiting_on)

    feed = compose([task])

    assert [(card.kind, card.ask) for card in feed.cards] == [("setup", ask)]
