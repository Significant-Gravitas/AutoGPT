"""Otto's task email as the person reads it, in HTML and plain text."""

import re
from datetime import UTC, datetime

import pytest
from prisma.enums import ExpertTaskStatus, NotificationType

from backend.copilot.tasks.words import SIGN_IN
from backend.data.expert_task_emails import TaskEmailDue
from backend.data.notifications import TaskUpdateData, TaskUpdateItem
from backend.notifications.design_system_fixtures import URLS, scenarios
from backend.notifications.renderer import RenderedEmail, render
from backend.notifications.task_updates import build_task_update

TASK_SCENARIOS = [
    s for s in scenarios() if s.notification_type == NotificationType.TASK_UPDATE
]


def _render(data: TaskUpdateData) -> RenderedEmail:
    return render(
        NotificationType.TASK_UPDATE, data, "sam@example.com", URLS, first_name="Sam"
    )


def _task(**fields: object) -> TaskUpdateItem:
    return TaskUpdateItem.model_validate(
        {
            "kind": "needs_you",
            "title": "Quote follow-ups",
            "expert": "Max",
            "url": "https://platform.example/copilot?sessionId=c1#task-t1",
            **fields,
        }
    )


def test_the_three_preview_scenarios_are_there():
    assert [s.name for s in TASK_SCENARIOS] == [
        "task-update-needs-you",
        "task-update-ready-with-file",
        "task-update-three-at-once",
    ]


@pytest.mark.parametrize("scenario", TASK_SCENARIOS, ids=lambda s: s.name)
def test_every_task_links_to_its_card_and_the_footer_is_ottos(scenario):
    email = render(scenario.notification_type, scenario.data, "sam@example.com", URLS)

    for body in (email.html, email.text):
        for task in scenario.data.model_dump()["tasks"]:
            assert task["url"] in body
            assert re.search(r"#task-[\w-]+$", task["url"])
        assert "I only write when something needs you or is ready." in body
        assert "Change what I send" in body
        assert URLS.settings in body
        assert not re.search(r"\bjobs?\b|\bgraphs?\b|\bagents?\b", body, re.I)


def test_one_task_that_needs_you_names_the_expert_and_what_they_wait_on():
    email = _render(TaskUpdateData(tasks=[_task(waiting_on="Your OK on the email")]))

    assert email.subject == "Max needs you: Quote follow-ups"
    assert email.preheader == "Waiting on: Your OK on the email"
    for body in (email.html, email.text):
        assert "Max needs you to carry on with “Quote follow-ups”." in body
        assert "Your OK on the email" in body
        assert "See what Max needs" in body


def test_ottos_own_task_is_in_the_first_person():
    email = _render(
        TaskUpdateData(
            tasks=[
                _task(expert=None, title="Monthly invoices"),
                _task(kind="ready", expert=None, title="Plan the offsite"),
            ]
        )
    )

    for body in (email.html, email.text):
        assert "I need you: Monthly invoices" in body
        assert "See what I need" in body
        assert "Ready from me: Plan the offsite" in body


def test_a_finished_task_says_the_result_is_ready_and_lists_its_files():
    email = _render(
        TaskUpdateData(
            tasks=[
                _task(
                    kind="ready",
                    summary="Three subject lines to pick from.",
                    files=["a.docx", "b.csv", "c.png"],
                    more_files=2,
                )
            ]
        )
    )

    assert email.subject == "Your result is ready: Quote follow-ups"
    for body in (email.html, email.text):
        assert "Max finished “Quote follow-ups”." in body
        assert "It comes with 5 files: a.docx, b.csv, c.png and 2 more." in body
        assert "See the result" in body


def test_several_tasks_count_what_is_not_listed_and_open_home():
    email = _render(
        TaskUpdateData(
            tasks=[_task(), _task(kind="ready", title="December newsletter")],
            more_needs_you=1,
            more_ready=2,
        )
    )

    assert email.subject == "2 tasks need you and 3 results are ready"
    for body in (email.html, email.text):
        assert "And 3 more on Home." in body
        assert "Open Home" in body
        assert URLS.chat in body
    html_order = [email.html.index("Quote follow-ups"), email.html.index("December")]
    assert html_order == sorted(html_order)


def test_words_from_the_record_are_escaped():
    email = _render(TaskUpdateData(tasks=[_task(title="<b>Plan</b> & go")]))

    assert "<b>Plan</b>" not in email.html
    assert "&lt;b&gt;Plan&lt;/b&gt; &amp; go" in email.html
    assert email.subject == "Max needs you: <b>Plan</b> & go"


@pytest.mark.parametrize(
    "kinds, intro",
    [
        (
            ["needs_you", "ready"],
            "Hi Sam, here's what needs you and what's ready, most urgent first:",
        ),
        (
            ["needs_you", "needs_you"],
            "Hi Sam, here's what needs you, most urgent first:",
        ),
        (["ready", "ready"], "Hi Sam, here's what's ready:"),
    ],
)
def test_several_tasks_are_introduced_by_what_they_are(kinds, intro):
    email = _render(
        TaskUpdateData(
            tasks=[_task(kind=kind, title=f"T{i}") for i, kind in enumerate(kinds)]
        )
    )

    assert intro in email.text
    assert intro in email.html
    assert "in this order" not in email.text


def test_a_longer_emails_home_button_says_it_came_from_the_email():
    home = "https://platform.example/copilot?from=task_email&email=e1&link=button"
    email = _render(
        TaskUpdateData(
            tasks=[_task(), _task(kind="ready", title="Plan the offsite")],
            home_url=home,
        )
    )

    assert f'href="{home.replace("&", "&amp;")}"' in email.html
    assert f"Open Home: {home}" in email.text


def test_a_result_with_a_next_step_says_where_to_say_yes():
    email = _render(
        TaskUpdateData(
            tasks=[_task(kind="ready", next_step="write this report every week")]
        )
    )

    for body in (email.html, email.text):
        assert (
            "Max offers a next step: write this report every week. "
            "Say yes on Home or in the chat." in body
        )


def test_ottos_own_next_step_is_in_the_first_person():
    email = _render(
        TaskUpdateData(
            tasks=[_task(kind="ready", expert=None, next_step="plan next week too")]
        )
    )

    for body in (email.html, email.text):
        assert "I can do a next step: plan next week too." in body


def test_a_next_step_is_printed_as_the_payload_cased_it():
    """The payload cases the next step for the middle of the sentence (a
    name such as "LinkedIn" keeps its capitals), so the email prints it as
    it comes, the way Home and the chat say it."""
    email = _render(
        TaskUpdateData(
            tasks=[_task(kind="ready", next_step="LinkedIn post every Monday")]
        )
    )

    for body in (email.html, email.text):
        assert "Max offers a next step: LinkedIn post every Monday." in body


def _parts(email: RenderedEmail) -> list[str]:
    return [email.html, email.text, email.subject, email.preheader or ""]


@pytest.mark.parametrize(
    "kind, said",
    [
        ("ready", "Max finished “Can you find 20 agencies?”"),
        ("needs_you", "Max needs you to carry on with “Can you find 20 agencies?”"),
    ],
)
def test_a_title_that_ends_in_its_own_mark_gets_no_full_stop_after_it(kind, said):
    email = _render(
        TaskUpdateData(tasks=[_task(kind=kind, title="Can you find 20 agencies?")])
    )

    assert said in email.text
    assert said in email.html
    for part in _parts(email):
        assert "?." not in part
        assert "?”." not in part


@pytest.mark.parametrize(
    "kind, said",
    [
        ("ready", "Max finished “Write the weekly report”."),
        ("needs_you", "Max needs you to carry on with “Write the weekly report”."),
    ],
)
def test_a_titles_own_full_stop_goes_after_the_quote_as_on_home(kind, said):
    email = _render(
        TaskUpdateData(tasks=[_task(kind=kind, title="Write the weekly report.")])
    )

    assert said in email.text
    assert said in email.html
    assert email.preheader == said
    for part in _parts(email):
        assert ".”" not in part


def test_a_title_cut_short_gets_no_full_stop_after_its_ellipsis():
    title = "Make a folder for each of my ten clients and put last…"
    email = _render(TaskUpdateData(tasks=[_task(kind="ready", title=title)]))

    assert email.preheader == f"Max finished “{title}”"
    for part in _parts(email):
        assert "…." not in part
        assert "…”." not in part


def test_a_next_step_cut_short_gets_no_full_stop_after_its_ellipsis():
    step = "write this report every week and send it to the whole…"
    email = _render(TaskUpdateData(tasks=[_task(kind="ready", next_step=step)]))

    for body in (email.html, email.text):
        assert f"Max offers a next step: {step} Say yes on Home or in the chat." in (
            body
        )
        assert "…." not in body


def _sign_in(task_id: str, minutes: int) -> TaskEmailDue:
    return TaskEmailDue(
        task_id=task_id,
        user_id="u1",
        session_id=f"chat-{task_id}",
        title=f"Connect {task_id}",
        status=ExpertTaskStatus.NEEDS_YOU,
        expert_name="Max",
        waiting_on=SIGN_IN,
        ask="sign_in",
        result=None,
        untold_at=datetime(2026, 12, 4, 9, minutes, tzinfo=UTC),
        state_key=f"key-{task_id}",
    )


def _email(*due: TaskEmailDue) -> RenderedEmail:
    data = build_task_update(
        list(due), base_url="https://platform.example", max_tasks=5
    )
    return _render(data)


def test_a_sign_in_names_the_account_it_waits_for():
    email = _email(_sign_in("a", 0))

    assert email.preheader == "Waiting on: A connected account"
    assert "What Max needs from you: A connected account" in email.text
    assert "WHAT MAX NEEDS FROM YOU" in email.html
    assert "A connected account" in email.html
    for part in _parts(email):
        assert "You to connect" not in part


def test_a_sign_in_in_a_list_names_the_account_it_waits_for():
    email = _email(_sign_in("a", 0), _sign_in("b", 1))

    for body in (email.html, email.text):
        assert body.count("Waiting on: A connected account") == 2
        assert "You to connect" not in body
