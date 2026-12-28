"""Otto's task email payload: order, cap, and what each task says."""

from datetime import UTC, datetime, timedelta

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus, NotificationType

from backend.copilot.tasks.card_link import task_card_path
from backend.copilot.tasks.words import SIGN_IN
from backend.data.expert_task_emails import TaskEmailDue
from backend.data.expert_task_models import ExpertTaskFile, ExpertTaskResult
from backend.notifications import task_updates

_T0 = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
_BASE = "https://platform.example"
# How a link names the person's own organization.
_PERSONAL = "organizationId=__personal__&teamId=__org_home__"


def _due(
    task_id: str,
    status: ExpertTaskStatus,
    minutes: int,
    *,
    expert: str | None = "Max",
    waiting_on: str | None = None,
    result: ExpertTaskResult | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> TaskEmailDue:
    return TaskEmailDue(
        task_id=task_id,
        user_id="u1",
        session_id=f"chat-{task_id}",
        organization_id=organization_id,
        team_id=team_id,
        title=f"Task {task_id}",
        status=status,
        expert_name=expert,
        waiting_on=waiting_on,
        result=result,
        untold_at=_T0 + timedelta(minutes=minutes),
        state_key=f"key-{task_id}",
    )


def test_tasks_that_need_you_come_before_results_and_oldest_first():
    due = [
        _due("ready-new", ExpertTaskStatus.DONE, 30, result=ExpertTaskResult()),
        _due("needs-new", ExpertTaskStatus.NEEDS_YOU, 20),
        _due("ready-old", ExpertTaskStatus.DONE, 1, result=ExpertTaskResult()),
        _due("needs-old", ExpertTaskStatus.NEEDS_YOU, 10),
    ]

    data = task_updates.build_task_update(due, base_url=_BASE, max_tasks=5)

    assert [t.title for t in data.tasks] == [
        "Task needs-old",
        "Task needs-new",
        "Task ready-old",
        "Task ready-new",
    ]
    assert [t.kind for t in data.tasks] == ["needs_you"] * 2 + ["ready"] * 2
    assert (data.more_needs_you, data.more_ready) == (0, 0)


def test_tasks_past_the_cap_are_counted_not_listed():
    due = [_due(f"n{i}", ExpertTaskStatus.NEEDS_YOU, i) for i in range(3)] + [
        _due(f"r{i}", ExpertTaskStatus.DONE, i, result=ExpertTaskResult())
        for i in range(3)
    ]

    data = task_updates.build_task_update(due, base_url=_BASE, max_tasks=2)

    assert [t.title for t in data.tasks] == ["Task n0", "Task n1"]
    assert (data.more_needs_you, data.more_ready) == (1, 3)
    assert data.task_ids == ["n0", "n1", "n2", "r0", "r1", "r2"]


def test_each_task_links_to_its_card_and_names_who_has_it():
    waiting = _due(
        "a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on="Your OK on the email"
    )
    finished = _due(
        "b",
        ExpertTaskStatus.DONE,
        1,
        expert=None,
        result=ExpertTaskResult(
            summary="Three subject lines to pick from.",
            files=[
                ExpertTaskFile(id=f"f{i}", name=f"draft-{i}.docx") for i in range(5)
            ],
        ),
    )

    data = task_updates.build_task_update(
        [waiting, finished], base_url=_BASE, max_tasks=5
    )
    first, second = data.tasks

    assert first.url == (
        f"{_BASE}"
        f"{task_card_path('chat-a', 'a', None, None, email_id=data.email_id, link='task')}"
    )
    assert first.url.endswith("#task-a")
    assert (first.expert, first.waiting_on, first.summary) == (
        "Max",
        "Your OK on the email",
        None,
    )
    assert second.expert is None
    assert second.summary == "Three subject lines to pick from."
    assert second.files == ["draft-0.docx", "draft-1.docx", "draft-2.docx"]
    assert second.more_files == 2


def test_long_words_from_the_record_are_trimmed():
    long_text = "word " * 200
    due = _due(
        "a",
        ExpertTaskStatus.DONE,
        0,
        result=ExpertTaskResult(summary=long_text),
    ).model_copy(update={"title": long_text})

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.summary is not None and task.summary.endswith("…")
    assert len(task.summary) <= task_updates.SUMMARY_MAX_CHARS
    assert len(task.title) <= task_updates.TITLE_MAX_CHARS


@pytest.mark.parametrize(
    "ask, cards, told",
    [
        ("approval", 2, "Your OK on 2 actions"),
        ("approval", 1, "Your OK on 1 action"),
        ("approval", 0, None),
        ("sign_in", 0, "Your OK on 3 actions"),
        (None, 2, "Your OK on 3 actions"),
    ],
)
def test_words_that_count_cards_count_only_the_cards_still_waiting(ask, cards, told):
    """The record said three cards wait; some were answered since. Words of
    no known kind of ask are the record's."""
    due = _due(
        "a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on="Your OK on 3 actions"
    ).model_copy(update={"ask": ask, "cards": cards})

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.waiting_on == told


@pytest.mark.parametrize(
    "ask, words, cards, told",
    [
        ("question", "Your answer", 0, "Your answer"),
        ("question", "Your answer", 1, "Your answer and your OK on 1 action"),
        ("sign_in", SIGN_IN, 2, "A connected account and your OK on 2 actions"),
        (
            "unconfirmed",
            "Can't confirm 1. Please check.",
            1,
            "Can't confirm 1. Please check. Also your OK on 1 action.",
        ),
    ],
)
def test_the_words_of_another_ask_name_the_cards_waiting_behind_it(
    ask, words, cards, told
):
    """The email records every card that waits: it names them too."""
    due = _due("a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on=words).model_copy(
        update={"ask": ask, "cards": cards}
    )

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.waiting_on == told


@pytest.mark.parametrize(
    "cards, headline, told",
    [
        (0, None, "A connected account"),
        (
            1,
            "Create library folder “Client notes”",
            "A connected account and your OK to create library folder “Client notes”",
        ),
    ],
)
def test_a_sign_in_is_named_as_the_account_it_waits_for(cards, headline, told):
    """The record's words ("You to connect an account") read on from "Waiting
    on" on Home; the email says them after "Waiting on:" and "What Max needs
    from you:", so it names the thing."""
    due = _due("a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on=SIGN_IN).model_copy(
        update={"ask": "sign_in", "cards": cards, "card_headline": headline}
    )

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.waiting_on == told


@pytest.mark.parametrize(
    "cards, headline, told",
    [
        (0, None, "A connected GitHub account"),
        (
            1,
            "Create library folder “Client notes”",
            "A connected GitHub account and your OK to create library folder "
            "“Client notes”",
        ),
    ],
)
def test_a_sign_in_names_the_app_it_waits_for(cards, headline, told):
    """A sign-in that names its app ("You to connect GitHub" on the record)
    is told as the account it waits for, never in the record's words."""
    due = _due(
        "a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on="You to connect GitHub"
    ).model_copy(update={"ask": "sign_in", "cards": cards, "card_headline": headline})

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.waiting_on == told


@pytest.mark.parametrize(
    "ask, cards, new, emailed_before, told",
    [
        ("approval", 2, 2, False, "Your OK on 2 actions"),
        ("approval", 2, 1, True, "Your OK on 2 actions (1 new)"),
        ("approval", 1, 1, True, "Your OK on 1 new action"),
        ("approval", 2, 2, True, "Your OK on 2 new actions"),
        ("approval", 2, 0, True, "Your OK on 2 actions"),
        ("question", 1, 1, True, "Your answer and your OK on 1 new action"),
    ],
)
def test_cards_no_email_told_are_named_as_new_once_the_task_was_emailed(
    ask, cards, new, emailed_before, told
):
    """So an email about something new never repeats an earlier one."""
    due = _due("a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on="Your answer")
    due = due.model_copy(
        update={
            "ask": ask,
            "cards": cards,
            "new_cards": new,
            "emailed_before": emailed_before,
        }
    )

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.waiting_on == told


def test_the_event_is_a_task_update_for_the_user():
    data = task_updates.build_task_update(
        [_due("a", ExpertTaskStatus.NEEDS_YOU, 0)], base_url=_BASE, max_tasks=5
    )

    event = task_updates.task_update_event("u1", data)

    assert (event.type, event.user_id, event.data) == (
        NotificationType.TASK_UPDATE,
        "u1",
        data,
    )


def test_a_one_task_emails_button_opens_its_card_saying_it_came_from_it():
    data = task_updates.build_task_update(
        [_due("a", ExpertTaskStatus.NEEDS_YOU, 0)],
        base_url=_BASE,
        max_tasks=5,
        email_id="email-1",
    )

    assert data.email_id == "email-1"
    assert data.tasks[0].url == (
        f"{_BASE}/copilot?{_PERSONAL}&sessionId=chat-a&task=a&from=task_email"
        "&email=email-1&link=button#task-a"
    )


def test_each_task_and_the_home_button_of_a_longer_email_say_where_they_came_from():
    data = task_updates.build_task_update(
        [_due(n, ExpertTaskStatus.NEEDS_YOU, i) for i, n in enumerate("ab")],
        base_url=_BASE,
        max_tasks=5,
        email_id="email-2",
    )

    assert [t.url for t in data.tasks] == [
        f"{_BASE}/copilot?{_PERSONAL}&sessionId=chat-{n}&task={n}&from=task_email"
        f"&email=email-2&link=task#task-{n}"
        for n in "ab"
    ]
    assert data.home_url == f"{_BASE}/copilot?from=task_email&email=email-2&link=button"


def test_a_task_in_a_team_organization_opens_its_chat_there():
    """The chat opens in its own organization and team, whichever one the
    app showed last."""
    data = task_updates.build_task_update(
        [
            _due(
                "a",
                ExpertTaskStatus.NEEDS_YOU,
                0,
                organization_id="org-1",
                team_id="team-1",
            )
        ],
        base_url=_BASE,
        max_tasks=5,
        email_id="email-1",
    )

    assert data.tasks[0].url == (
        f"{_BASE}/copilot?organizationId=org-1&teamId=team-1&sessionId=chat-a"
        "&task=a&from=task_email&email=email-1&link=button#task-a"
    )


def test_every_email_has_its_own_id():
    due = [_due("a", ExpertTaskStatus.NEEDS_YOU, 0)]

    first = task_updates.build_task_update(due, base_url=_BASE, max_tasks=5)
    second = task_updates.build_task_update(due, base_url=_BASE, max_tasks=5)

    assert first.email_id and second.email_id
    assert first.email_id != second.email_id


def test_the_email_records_who_has_each_task_it_tells_and_how_it_started():
    due = [
        _due("r", ExpertTaskStatus.DONE, 0, result=ExpertTaskResult()).model_copy(
            update={"expert_id": "expert-1", "origin": ExpertTaskOrigin.SCHEDULE}
        ),
        _due("n", ExpertTaskStatus.NEEDS_YOU, 1, expert=None),
    ]

    data = task_updates.build_task_update(due, base_url=_BASE, max_tasks=1)

    assert [t.model_dump() for t in data.told] == [
        {"task_id": "n", "expert_id": None, "origin": None, "kind": "needs_you"},
        {
            "task_id": "r",
            "expert_id": "expert-1",
            "origin": "SCHEDULE",
            "kind": "ready",
        },
    ]


@pytest.mark.parametrize(
    "new, emailed_before, told",
    [
        (1, False, "Your OK to create library folder “Client notes”"),
        (1, True, "Your OK to create library folder “Client notes” (new)"),
        (0, True, "Your OK to create library folder “Client notes”"),
    ],
)
def test_one_card_that_waits_is_named_by_its_headline(new, emailed_before, told):
    """As Home and the chat ask it; several cards are counted."""
    due = _due("a", ExpertTaskStatus.NEEDS_YOU, 0, waiting_on="Your OK on 1 action")
    due = due.model_copy(
        update={
            "ask": "approval",
            "cards": 1,
            "new_cards": new,
            "emailed_before": emailed_before,
            "card_headline": "Create library folder “Client notes”",
        }
    )

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.waiting_on == told


def test_a_plain_result_line_is_left_to_the_files_line():
    """ "Finished: report.md" says nothing the files line does not."""
    files = [ExpertTaskFile(id="f1", name="report.md")]
    plain = ExpertTaskResult(summary="Finished: report.md", files=files)
    written = ExpertTaskResult(summary="The weekly report is ready", files=files)

    [quiet, said] = task_updates.build_task_update(
        [
            _due("a", ExpertTaskStatus.DONE, 0, result=plain),
            _due("b", ExpertTaskStatus.DONE, 1, result=written),
        ],
        base_url=_BASE,
        max_tasks=5,
    ).tasks

    assert (quiet.summary, quiet.files) == (None, ["report.md"])
    assert said.summary == "The weekly report is ready"


def test_a_next_step_offered_is_named_with_the_result():
    due = _due("a", ExpertTaskStatus.DONE, 0, result=ExpertTaskResult()).model_copy(
        update={"next_step": "Write this report every week"}
    )

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    # Cased for the middle of Otto's sentence, as Home's asks are.
    assert task.next_step == "write this report every week"


@pytest.mark.parametrize(
    "title", ["LinkedIn post every Monday", "YouTube recap weekly"]
)
def test_a_next_step_named_by_a_name_keeps_its_capitals(title):
    due = _due("a", ExpertTaskStatus.DONE, 0, result=ExpertTaskResult()).model_copy(
        update={"next_step": title}
    )

    [task] = task_updates.build_task_update([due], base_url=_BASE, max_tasks=5).tasks

    assert task.next_step == title
