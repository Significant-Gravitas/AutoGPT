"""The Home feed, composed from what ``sources`` read. Pure: no I/O, no clock.

Cards come first (``cards.py``), then the team row that counts them
(``team.py``), what else needs the customer (the old Home's rows, without the
approvals and questions a card already shows), the tasks being worked on, the
finished and scheduled lists, and on a quiet day (nothing needs the customer
and nothing new; a result already seen does not count) one idea to start, with
more behind "Another idea".
"""

from collections.abc import Sequence
from datetime import datetime

from prisma.enums import ExpertTaskStatus

from backend.api.features.home.models import HomeAttentionItem
from backend.api.features.onboarding_dump.models import SuggestedTask
from backend.data.expert_task_models import ExpertTask

from .card_copy import idea_ask
from .cards import compose_cards, is_new_result
from .deliveries import weeks_in_a_row
from .models import (
    HomeFeed,
    HomeIdea,
    HomeTaskCard,
    ScheduledTaskView,
    TaskExpert,
    TaskView,
)
from .team import compose_team, summarize
from .views import ViewInputs, task_view

FINISHED_SHOWN = 20
IN_MOTION_SHOWN = 20
OTHER_IDEAS = 3


def compose_home_feed(
    *,
    open_tasks: Sequence[ExpertTask],
    finished_tasks: Sequence[ExpertTask],
    finished_this_week: int,
    inputs: ViewInputs,
    roster: Sequence[TaskExpert],
    ideas: Sequence[HomeIdea],
    now: datetime,
    attention: Sequence[HomeAttentionItem] = (),
) -> HomeFeed:
    views = {
        task.id: task_view(task, inputs) for task in [*open_tasks, *finished_tasks]
    }
    open_views = [views[task.id] for task in open_tasks]
    cards = compose_cards(open_tasks, finished_tasks, views, inputs, now)
    rows = not_on_cards(attention, cards)
    quiet = is_quiet(cards, rows)
    return HomeFeed(
        cards=cards,
        attention=rows,
        team=compose_team(roster, cards, open_views),
        summary=summarize(cards, open_views),
        idea=ideas[0] if quiet and ideas else None,
        other_ideas=list(ideas[1 : 1 + OTHER_IDEAS]) if quiet else [],
        finished_this_week=finished_this_week,
        in_motion=_in_motion(open_views),
        finished=[views[task.id] for task in finished_tasks[:FINISHED_SHOWN]],
        scheduled=_scheduled(open_views, inputs, now),
    )


def is_quiet(
    cards: Sequence[HomeTaskCard], attention: Sequence[HomeAttentionItem]
) -> bool:
    """Nothing needs the customer and nothing is new: the cards left, if
    any, are results already seen."""
    return not attention and not any(
        card.kind != "result" or is_new_result(card) for card in cards
    )


def not_on_cards(
    attention: Sequence[HomeAttentionItem], cards: Sequence[HomeTaskCard]
) -> list[HomeAttentionItem]:
    """The rows no card already asks: an approval that is a part of a card,
    or a chat's question that a card shows, is left out."""
    shown = {f"approval-{part.review_id}" for card in cards for part in card.approvals}
    shown |= {
        f"question-{card.task.session_id}" for card in cards if card.kind == "question"
    }
    return [item for item in attention if item.id not in shown]


def to_ideas(
    suggested: Sequence[SuggestedTask], experts: dict[str, TaskExpert]
) -> list[HomeIdea]:
    """The suggested tasks nobody started or dismissed, as ideas."""
    return [
        HomeIdea(
            suggested_task_id=task.id,
            title=task.title,
            prompt=task.prompt,
            ask=idea_ask(task.title, task.ask),
            why=task.why,
            icon=task.icon,
            # An idea's Expert may have left the team: then Otto offers it.
            expert=experts.get(task.expert_id) if task.expert_id else None,
            expert_template_id=task.expert_template_id,
            gets=task.gets,
        )
        for task in suggested
        if task.state == "open"
    ]


def _in_motion(open_views: Sequence[TaskView]) -> list[TaskView]:
    """The tasks being worked on now (read as working: stored so, their chat
    runs a turn, or they carry an answer the keeper has not read yet), the
    most recently updated first."""
    working = [
        view for view in open_views if view.live_status == ExpertTaskStatus.WORKING
    ]
    working.sort(key=lambda view: (view.updated_at, view.id), reverse=True)
    return working[:IN_MOTION_SHOWN]


def _scheduled(
    open_views: Sequence[TaskView], inputs: ViewInputs, now: datetime
) -> list[ScheduledTaskView]:
    """The repeats, the next to run first (one whose next run is unknown
    after those), each with its weeks in a row, read in its schedule's zone."""
    scheduled = [
        view for view in open_views if view.live_status == ExpertTaskStatus.SCHEDULED
    ]
    scheduled.sort(
        key=lambda view: (view.next_run_at is None, view.next_run_at or view.created_at)
    )
    return [
        ScheduledTaskView(
            **view.model_dump(),
            weeks_in_a_row=weeks_in_a_row(
                inputs.deliveries.get(view.id, []), now, _zone(inputs, view.id)
            ),
        )
        for view in scheduled
    ]


def _zone(inputs: ViewInputs, task_id: str) -> str | None:
    cadence = inputs.cadences.get(task_id)
    return cadence.timezone if cadence is not None else None
