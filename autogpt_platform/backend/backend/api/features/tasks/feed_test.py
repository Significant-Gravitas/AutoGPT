"""The Home feed from task records: which cards, in which order, and what a
quiet day offers. Pure: no database, no clock."""

from datetime import UTC, datetime, timedelta

import pytest

from backend.api.features.onboarding_dump.models import IdeaGet, SuggestedTask
from backend.copilot.tasks.words import (
    PAUSED,
    QUESTION,
    SIGN_IN,
    approvals_line,
    fallback_standing,
)
from backend.data.expert_task_models import ExpertTaskResult, ExpertTaskStep
from backend.data.expert_task_reads import AskingText

from . import card_copy
from .feed import to_ideas
from .feed_fixtures import (
    MAX,
    NOW,
    S,
    answered_card,
    approval_link,
    chat_row,
    compose,
    idea,
    task_row,
    waiting_card,
)
from .views import TaskCadence


def test_needs_you_first_by_what_it_holds_up_then_oldest_then_results():
    question = task_row(
        "q", S.NEEDS_YOU, session_id="shared", waiting_on="Your answer", age_hours=1
    )
    blocked = task_row("a", S.NEEDS_YOU, session_id="shared", age_hours=1)
    stuck_old = task_row("s1", S.STUCK, age_hours=30)
    stuck_new = task_row("s2", S.STUCK, age_hours=2)
    done = task_row(
        "d", S.DONE, finished_at=NOW, result=ExpertTaskResult(summary="All set")
    )

    feed = compose(
        [stuck_new, blocked, stuck_old, question],
        finished=[done],
        links={"a": [approval_link("a", "r1"), approval_link("a", "r2")]},
        reviews=[waiting_card("r1", 1), waiting_card("r2", 1)],
        chats={
            "shared": chat_row(
                "shared",
                question="Which list?",
                question_asked_at=NOW - timedelta(hours=1),
            )
        },
    )

    assert [card.task.id for card in feed.cards] == ["q", "s1", "s2", "a", "d"]
    assert feed.cards[0].kind == "question"
    assert feed.cards[0].ask == "Which list?"
    assert feed.cards[0].holds == 2
    assert feed.cards[-1].kind == "result"
    assert feed.idea is None


def test_approvals_of_one_kind_and_park_are_one_card_never_across_tasks():
    first = task_row("t1", S.NEEDS_YOU)
    second = task_row("t2", S.NEEDS_YOU)
    links = {
        "t1": [
            approval_link("t1", "r1"),
            approval_link("t1", "r2"),
            approval_link("t1", "r3", turn="t2"),
            approval_link("t1", "r4", subject="calendar"),
        ],
        "t2": [approval_link("t2", "r5")],
    }

    feed = compose(
        [first, second],
        links=links,
        reviews=[waiting_card(f"r{n}") for n in range(1, 6)],
    )

    parts = sorted(
        sorted(part.review_id for part in card.approvals) for card in feed.cards
    )
    assert parts == [["r1", "r2"], ["r3"], ["r4"], ["r5"]]
    assert all(card.kind == "approvals" for card in feed.cards)
    assert {card.task.id for card in feed.cards if len(card.approvals) == 2} == {"t1"}
    assert len({card.id for card in feed.cards}) == 4


def test_an_answered_approval_is_not_a_part():
    task = task_row("t1", S.NEEDS_YOU)
    feed = compose(
        [task],
        links={"t1": [approval_link("t1", "r1"), approval_link("t1", "gone")]},
        reviews=[waiting_card("r1")],
    )
    assert [p.review_id for card in feed.cards for p in card.approvals] == ["r1"]


def test_a_skipped_card_goes_behind_the_others_that_need_you_and_stays_marked():
    """Skipped still needs the customer: behind the other asks, ahead of new
    results."""
    skipped = task_row("old", S.STUCK, age_hours=40, skipped_at=NOW)
    other = task_row("new", S.STUCK, age_hours=1)
    done = task_row("d", S.DONE, finished_at=NOW)

    feed = compose([skipped, other], finished=[done])

    assert [card.task.id for card in feed.cards] == ["new", "old", "d"]
    assert feed.cards[1].skipped and feed.cards[1].task.skipped


def test_a_turn_after_the_skip_brings_the_card_back():
    task = task_row(
        "t",
        S.STUCK,
        age_hours=40,
        skipped_at=NOW - timedelta(hours=2),
        last_turn_at=NOW - timedelta(hours=1),
    )
    other = task_row("new", S.STUCK, age_hours=0)

    feed = compose([task, other])

    assert [card.task.id for card in feed.cards] == ["t", "new"]
    assert not feed.cards[0].skipped


def test_a_running_chat_shows_working_and_asks_nothing():
    task = task_row("t", S.NEEDS_YOU, waiting_on="Your answer")
    feed = compose([task], chats={"chat-t": chat_row("chat-t", "running")})

    assert feed.cards == []
    assert feed.summary.working == 1
    max_row = next(row for row in feed.team if row.expert == MAX)
    assert max_row.state == "working"


def test_an_archived_chat_cancels_and_leaves_home():
    task = task_row("t", S.STUCK)
    feed = compose([task], chats={"chat-t": chat_row("chat-t", archived=True)})
    assert feed.cards == []


def test_a_task_closed_with_nothing_to_show_is_no_card_but_stays_in_the_finished_list():
    """Seen the moment it finished (``seen_at == finished_at``): the keeper
    closed it quietly, so there is no result to show, today or later."""
    quiet = task_row("quiet", S.DONE, finished_at=NOW, seen_at=NOW)
    new = task_row("new", S.DONE, finished_at=NOW - timedelta(hours=1))
    feed = compose([], finished=[quiet, new])

    assert [card.task.id for card in feed.cards] == ["new"]
    assert [view.id for view in feed.finished] == ["quiet", "new"]
    assert feed.finished_this_week == 2


def _finished_today():
    """Four finished tasks of Max's: a new result, one seen since, one
    closed with nothing to show, and one seen and finished yesterday."""
    return [
        task_row("new", S.DONE, finished_at=NOW - timedelta(hours=3)),
        task_row(
            "seen",
            S.DONE,
            finished_at=NOW - timedelta(hours=2),
            seen_at=NOW - timedelta(hours=1),
        ),
        task_row(
            "quiet",
            S.DONE,
            finished_at=NOW - timedelta(hours=4),
            seen_at=NOW - timedelta(hours=4),
        ),
        task_row(
            "old",
            S.DONE,
            finished_at=NOW - timedelta(hours=30),
            seen_at=NOW - timedelta(hours=29),
        ),
    ]


def test_a_result_seen_today_stays_after_the_new_ones_and_is_not_news():
    """A result looked at once stays on Home for the day, after the new
    ones and marked seen; only the new one counts as news."""
    feed = compose([], finished=_finished_today())

    assert [(card.task.id, card.task.seen) for card in feed.cards] == [
        ("new", False),
        ("seen", True),
    ]
    assert all(card.kind == "result" for card in feed.cards)
    assert feed.summary.new_results == 1
    assert _max_row(feed).new_results == 1
    assert _max_row(feed).state == "new_result"


def test_a_seen_result_alone_keeps_the_day_quiet():
    """Nothing new and nothing to answer: the seen result stays, and the
    day still offers its idea; Max has nothing new."""
    [_, seen, *_] = _finished_today()
    ideas = [idea(n) for n in range(5)]

    feed = compose([], finished=[seen], ideas=ideas)

    assert [card.task.id for card in feed.cards] == ["seen"]
    assert feed.idea == ideas[0]
    assert feed.other_ideas == ideas[1:4]
    assert feed.summary.new_results == 0
    assert _max_row(feed).state == "ready"


def test_a_quiet_day_offers_one_idea_and_three_more():
    ideas = [idea(n) for n in range(5)]
    feed = compose([], ideas=ideas)
    assert feed.idea == ideas[0]
    assert feed.other_ideas == ideas[1:4]


def test_an_idea_serves_the_ask_and_what_you_get_stored_with_it():
    gets = [
        IdeaGet(label="Who churned", detail="accounts that cancelled, with their plan"),
        IdeaGet(label="What moved", detail="the change since last week, and why"),
    ]
    planned = SuggestedTask(
        id="0",
        title="every Monday, a churn and trial-to-paid digest, in Slack",
        prompt="Send me the digest.",
        ask="Want a churn and trial-to-paid digest every Monday, in Slack?",
        gets=gets,
    )
    stored_before = SuggestedTask(
        id="1", title="every Monday, a churn digest", prompt="Send it."
    )

    [new, old] = to_ideas([planned, stored_before], {})

    assert new.ask == "Want a churn and trial-to-paid digest every Monday, in Slack?"
    assert new.gets == gets
    assert old.ask == "Want me to start “every Monday, a churn digest”?"
    assert old.gets == []


def test_a_day_with_a_card_offers_no_idea():
    feed = compose([task_row("s", S.STUCK)], ideas=[idea(n) for n in range(5)])
    assert feed.idea is None and feed.other_ideas == []


def test_an_expert_whose_name_did_not_load_still_owns_their_cards():
    """A failed team read must not turn every Expert's card into Otto's."""
    feed = compose(
        [
            task_row("m", S.STUCK, expert_id="max"),
            task_row("o", S.STUCK, expert_id=None),
        ],
        experts={},
    )
    owners = {card.task.id: card.expert for card in feed.cards}
    assert owners["m"] is not None and owners["m"].id == "max"
    assert owners["o"] is None
    rows = {row.expert.id if row.expert else "otto": row for row in feed.team}
    assert rows["max"].needs_you == 1 and rows["otto"].needs_you == 1


@pytest.mark.parametrize("allow_multiple", [False, True])
def test_a_question_card_offers_the_options_the_chat_asked_with(allow_multiple):
    task = task_row("q", S.NEEDS_YOU, waiting_on="Your answer")
    feed = compose(
        [task],
        chats={
            "chat-q": chat_row(
                "chat-q",
                question="Which headline?",
                question_options=["Deadlines", "Thank you"],
                question_allow_multiple=allow_multiple,
            )
        },
    )

    [card] = feed.cards
    assert card.kind == "question" and card.ask == "Which headline?"
    assert card.options == ["Deadlines", "Thank you"]
    assert card.allow_multiple is allow_multiple


def _asking(**chat_fields):
    task = task_row("q", S.NEEDS_YOU, waiting_on="Your answer")
    chat = chat_row(
        "chat-q",
        question="OK to send this to the 12 people on the list?",
        question_options=["Yes, send it", "No, change it"],
        **chat_fields,
    )
    return task, {"chat-q": chat}


def test_a_question_card_shows_what_the_pick_decides():
    """The choices sit next to what the Expert wrote when it asked (the
    draft a "Yes, send it" sends), so a pick is never made blind."""
    task, chats = _asking()
    draft = "Hi Lena,\n\nThanks for your order. It ships Monday."

    [card] = compose(
        [task], chats=chats, asking_texts={"chat-q": AskingText(text=draft)}
    ).cards

    assert card.options == ["Yes, send it", "No, change it"]
    assert card.context == draft


def test_a_question_whose_turn_wrote_nothing_offers_its_choices_alone():
    task, chats = _asking()

    [card] = compose([task], chats=chats).cards

    assert card.options == ["Yes, send it", "No, change it"]
    assert card.context is None


_NOT_ALL_SHOWN = {
    "too_long": AskingText(text="x" * (card_copy.ASKING_TEXT_MAX_CHARS + 1)),
    "not_whole": AskingText(text="Checked contact 13.", whole=False),
}


@pytest.mark.parametrize("asking_texts", ["too_long", "not_whole", "unread"])
def test_a_question_whose_subject_cannot_all_be_shown_is_answered_in_the_chat(
    asking_texts,
):
    """Too long for the card, more than was read (short as what is left
    may be), or not read: a pick on Home would decide something the person
    cannot see there, so the chat answers it."""
    task, chats = _asking()
    written = _NOT_ALL_SHOWN.get(asking_texts)

    [card] = compose(
        [task],
        chats=chats,
        asking_texts={"chat-q": written} if written else None,
        asking_unread=asking_texts == "unread",
    ).cards

    assert card.kind == "question"
    assert card.options == [] and card.allow_multiple is False
    assert card.context is None


def test_an_ask_in_words_offers_no_options():
    """Only the chat's own question has options; a pause or a plain wait
    is answered in the chat."""
    task = task_row("w", S.NEEDS_YOU, waiting_on="The client's reply")

    [card] = compose([task]).cards

    assert card.kind == "question"
    assert card.options == [] and card.allow_multiple is False


_FIVE = [f"r{n}" for n in range(1, 6)]
_STEPS = [
    ExpertTaskStep(name="Make the folders", state="doing"),
    ExpertTaskStep(name="Tell you they are ready", state="todo"),
]


def _answered_five(chat_status: str = "idle", *, ago: timedelta, **chat_fields):
    """Five folders waiting on the person's OK, three approved and two
    declined *ago*, with the keeper yet to read the answers: the record
    still waits on them."""
    task = task_row(
        "t", S.NEEDS_YOU, waiting_on=approvals_line(5), steps=_STEPS, standing=None
    )
    at = NOW - ago
    return compose(
        [task],
        links={"t": [approval_link("t", review) for review in _FIVE]},
        reviews=[answered_card(r, approved=n < 3, at=at) for n, r in enumerate(_FIVE)],
        chats={"chat-t": chat_row("chat-t", chat_status, updated_at=at, **chat_fields)},
    )


def _max_row(feed):
    return next(row for row in feed.team if row.expert == MAX)


def test_a_task_whose_approvals_were_just_answered_asks_nothing_until_the_keeper_reads_them():
    """The answers flip the review rows at once; the record changes only at
    the keeper's write after the Expert's next reply. Meanwhile no card asks
    for an OK that was given: the task reads as working, with the answer."""
    feed = _answered_five(ago=timedelta(seconds=10))

    assert feed.cards == []
    assert feed.summary.working == 1
    assert feed.summary.carrying_on == 1
    assert _max_row(feed).state == "working"
    assert _max_row(feed).line == "3 approved. Max is on it."
    [working] = _max_row(feed).working_tasks
    assert working.line == "3 approved. Max is on it."


def test_a_task_whose_approvals_were_just_answered_while_its_chat_runs_says_the_answer():
    feed = _answered_five("running", ago=timedelta(minutes=5))

    assert feed.cards == []
    assert feed.summary.carrying_on == 1
    assert _max_row(feed).line == "3 approved. Max is on it."


def test_a_task_whose_approvals_were_all_declined_carries_on_without_them():
    task = task_row("t", S.NEEDS_YOU, waiting_on=approvals_line(2))
    at = NOW - timedelta(seconds=10)
    feed = compose(
        [task],
        links={"t": [approval_link("t", "r1"), approval_link("t", "r2")]},
        reviews=[answered_card(r, approved=False, at=at) for r in ("r1", "r2")],
        chats={"chat-t": chat_row("chat-t", updated_at=at)},
    )

    assert feed.cards == []
    assert _max_row(feed).line == "None approved. Max is carrying on without them."


def test_a_question_answered_in_the_chat_asks_nothing_until_the_keeper_reads_it():
    """The person answered (the chat's question is closed) and the reply
    has not been read by the keeper yet: no card asks for the answer."""
    task = task_row("q", S.NEEDS_YOU, waiting_on=QUESTION, steps=_STEPS)
    feed = compose(
        [task],
        chats={"chat-q": chat_row("chat-q", updated_at=NOW - timedelta(seconds=10))},
    )

    assert feed.cards == []
    assert feed.summary.working == 1 and feed.summary.carrying_on == 1
    assert _max_row(feed).line == "Max has your answer."


def test_answers_no_turn_picked_up_in_two_minutes_ask_again():
    """A wake that never started (the running cap, a refusal) must not read
    as work for ever: past the grace the task asks as before."""
    feed = _answered_five(ago=timedelta(minutes=2, seconds=1))

    [card] = feed.cards
    assert card.kind == "question" and card.ask == "I need your OK in the chat."
    assert feed.summary.carrying_on == 0 and feed.summary.working == 0


def test_one_card_answered_and_another_waiting_still_asks():
    task = task_row("t", S.NEEDS_YOU, waiting_on=approvals_line(2))
    at = NOW - timedelta(seconds=10)
    feed = compose(
        [task],
        links={"t": [approval_link("t", "r1"), approval_link("t", "r2")]},
        reviews=[answered_card("r1", approved=True, at=at), waiting_card("r2")],
        chats={"chat-t": chat_row("chat-t", updated_at=at)},
    )

    [card] = feed.cards
    assert card.kind == "approvals"
    assert [part.review_id for part in card.approvals] == ["r2"]
    assert feed.summary.carrying_on == 0


def test_an_open_question_still_asks_though_approvals_were_answered():
    feed = _answered_five(
        ago=timedelta(seconds=10),
        question="Which folder first?",
        question_asked_at=NOW - timedelta(seconds=5),
    )

    [card] = feed.cards
    assert card.kind == "question" and card.ask == "Which folder first?"
    assert feed.summary.carrying_on == 0


def test_an_experts_opening_question_needs_the_person_and_names_them():
    """A new hire's onboarding card leaves no question open on the chat; its
    task waits on the answer all the same, so the Expert's row says they
    need the person (never Ready), and the card names them, right after
    the kickoff turn ended and the keeper read it."""
    task = task_row(
        "k",
        S.NEEDS_YOU,
        waiting_on=QUESTION,
        title="Getting started",
        last_turn_at=NOW - timedelta(seconds=20),
    )
    ended = chat_row(
        "chat-k",
        updated_at=NOW - timedelta(seconds=30),
        questions=[
            "Which product outcome should I start with?",
            "Which calendar should I read?",
        ],
    )

    feed = compose([task], chats={"chat-k": ended})

    [card] = feed.cards
    assert card.kind == "question" and card.expert == MAX
    # The headline is the Expert's first question; the choices stay in the
    # chat, so the card answers there.
    assert card.ask == "Which product outcome should I start with?"
    assert card.options == []
    assert (_max_row(feed).state, _max_row(feed).needs_you) == ("needs_you", 1)


def test_an_opening_question_nobody_could_read_still_asks_for_the_answer():
    """With the questions unknown (the read failed or found none), the card
    keeps today's words."""
    task = task_row("k", S.NEEDS_YOU, waiting_on=QUESTION, title="Getting started")

    [card] = compose([task]).cards

    assert card.ask == "I need your answer in the chat."


def test_a_question_card_asking_several_leads_with_the_first():
    """``ask_question`` with several questions stores them joined; the card
    leads with the first, as asked, and the chat answers them all."""
    task = task_row("q", S.NEEDS_YOU, waiting_on=QUESTION)
    chat = chat_row(
        "chat-q",
        question="Which folder first?; Which name?",
        question_asked_at=NOW - timedelta(minutes=5),
        questions=["Which folder first?", "Which name?"],
    )

    [card] = compose([task], chats={"chat-q": chat}).cards

    assert card.kind == "question"
    assert card.ask == "Which folder first?"
    assert card.options == []


def test_in_motion_lists_the_tasks_being_worked_on_newest_first():
    """Working now: a task stored working, one whose chat runs a turn though
    its record still waits on the person, and one carrying answers the
    keeper has not read yet. A finished, scheduled or stuck task is not in
    motion: it is a result, a repeat or a card."""
    working = task_row("w", S.WORKING, age_hours=3)
    running = task_row("r", S.NEEDS_YOU, waiting_on=QUESTION, age_hours=2)
    answered = task_row(
        "a", S.NEEDS_YOU, waiting_on=approvals_line(2), steps=_STEPS, age_hours=1
    )
    at = NOW - timedelta(seconds=10)

    feed = compose(
        [
            working,
            running,
            answered,
            task_row("s", S.SCHEDULED),
            task_row("x", S.STUCK),
        ],
        finished=[task_row("d", S.DONE, finished_at=NOW)],
        links={"a": [approval_link("a", "r1"), approval_link("a", "r2")]},
        reviews=[answered_card(r, approved=True, at=at) for r in ("r1", "r2")],
        chats={
            "chat-r": chat_row("chat-r", "running"),
            "chat-a": chat_row("chat-a", updated_at=at),
        },
    )

    assert [view.id for view in feed.in_motion] == ["a", "r", "w"]
    assert [view.live_status for view in feed.in_motion] == [S.WORKING] * 3
    assert feed.summary.working == 3


_WAITS = [
    pytest.param(SIGN_IN, False, id="a sign-in"),
    pytest.param("You to connect GitHub", False, id="a sign-in naming its app"),
    pytest.param(PAUSED, False, id="a pause"),
    pytest.param(approvals_line(3), True, id="approvals still waiting"),
]


@pytest.mark.parametrize("waiting_on, with_cards", _WAITS)
def test_a_task_in_motion_only_because_its_chat_runs_names_its_step(
    waiting_on, with_cards
):
    """Its record still says what it waited on, which no card asks while the
    chat runs: In motion names the step in progress, as the team row does,
    never "Waiting on ..."."""
    steps = [ExpertTaskStep(name="Find the right person at each studio", state="doing")]
    waiting = task_row(
        "t1",
        S.NEEDS_YOU,
        steps=steps,
        waiting_on=waiting_on,
        standing=fallback_standing(steps, S.NEEDS_YOU, waiting_on),
    )
    cards = (
        {"links": {"t1": [approval_link("t1", "r1")]}, "reviews": [waiting_card("r1")]}
        if with_cards
        else {}
    )

    feed = compose(
        [waiting], chats={"chat-t1": chat_row("chat-t1", "running")}, **cards
    )

    assert feed.cards == []
    [view] = feed.in_motion
    assert view.standing == "Find the right person at each studio"
    assert [member.line for member in feed.team if member.line] == [view.standing]


_READING = [
    ExpertTaskStep(name="Read new issues on the repo", state="doing"),
    ExpertTaskStep(name="Sort them by label", state="todo"),
]


def test_a_sign_in_asked_during_the_reply_needs_you_at_once():
    """The start during the reply records the ask on the task, still stored
    Working, the moment "Connect your apps" shows. The Expert's reply goes
    on (it may try another way), but nothing it needs the account for runs
    until the person connects it: Home says so now, naming the app, and does
    not count the task as in motion."""
    task = task_row(
        "t1",
        S.WORKING,
        steps=_READING,
        waiting_on="You to connect GitHub",
        standing="Read new issues on the repo",
    )

    feed = compose([task], chats={"chat-t1": chat_row("chat-t1", "running")})

    assert [(card.kind, card.ask) for card in feed.cards] == [
        ("setup", "Connect GitHub so I can read new issues on the repo?")
    ]
    [card] = feed.cards
    assert card.task.live_status == S.NEEDS_YOU
    assert card.task.standing == "Waiting on you to connect GitHub"
    assert (feed.summary.needs_you, feed.summary.working) == (1, 0)
    assert feed.in_motion == []
    assert (_max_row(feed).state, _max_row(feed).needs_you) == ("needs_you", 1)


def test_a_sign_in_beside_every_step_ticked_asks_nothing():
    """A record kept before the fix waits on a sign-in though the work
    finished without it: no card asks for it beside a full set of ticks."""
    done = [ExpertTaskStep(name=step.name, state="done") for step in _READING]
    task = task_row("t1", S.NEEDS_YOU, steps=done, waiting_on=SIGN_IN)

    feed = compose([task])

    assert [(card.kind, card.ask) for card in feed.cards] == []


def test_in_motion_shows_at_most_twenty_and_counts_them_all():
    tasks = [task_row(f"w{n}", S.WORKING, age_hours=n + 1) for n in range(25)]

    feed = compose(tasks)

    assert [view.id for view in feed.in_motion] == [f"w{n}" for n in range(20)]
    assert feed.summary.working == 25


def test_a_repeat_says_how_many_weeks_in_a_row_it_delivered():
    """Counted from its delivered runs: three Fridays in a row up to this
    week. A repeat with no delivered run says none."""
    weekly = task_row("s", S.SCHEDULED)
    new = task_row("n", S.SCHEDULED)

    feed = compose(
        [weekly, new],
        deliveries={"s": [NOW - timedelta(days=days) for days in (0, 7, 14)]},
    )

    weeks = {view.id: view.weeks_in_a_row for view in feed.scheduled}
    assert weeks == {"s": 3, "n": 0}


def test_a_repeat_counts_its_weeks_in_its_schedule_s_time_zone():
    """Sunday night in Los Angeles is Monday in UTC: the two runs fall in
    two weeks in UTC and in one in the schedule's own zone."""
    late_sunday = datetime(2026, 11, 30, 7, 0, tzinfo=UTC)
    monday = datetime(2026, 11, 23, 16, 0, tzinfo=UTC)
    deliveries = {"s": [monday, late_sunday], "u": [monday, late_sunday]}
    la = TaskCadence(crons=["0 23 * * 0"], timezone="America/Los_Angeles")

    feed = compose(
        [task_row("s", S.SCHEDULED), task_row("u", S.SCHEDULED)],
        deliveries=deliveries,
        cadences={"s": la},
    )

    weeks = {view.id: view.weeks_in_a_row for view in feed.scheduled}
    assert weeks == {"s": 1, "u": 2}
