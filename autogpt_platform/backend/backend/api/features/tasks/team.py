"""The "Your team" row: one state under Otto and each hired Expert, counted
from the same cards and tasks Home shows, so the row and the cards agree. A
result already seen stays on Home for the day but is news to nobody."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from .cards import is_new_result
from .models import (
    HomeFeedSummary,
    HomeTaskCard,
    TaskExpert,
    TaskView,
    TeamMemberState,
    TeamMemberStateName,
    TeamWorkingTask,
)

S = ExpertTaskStatus
# Needs you, then a new result, then working, as the cards come; scheduled
# and ready keep the roster's order.
_RANK: dict[TeamMemberStateName, int] = {
    "needs_you": 0,
    "new_result": 1,
    "working": 2,
    "scheduled": 3,
    "ready": 3,
}
_OTTO = ""


class _Counts(BaseModel):
    needs_you: int = 0
    new_results: int = 0
    working: int = 0
    scheduled: int = 0
    next_run_at: datetime | None = None
    line: str | None = None
    """What the most recently updated working task is doing."""
    line_at: datetime | None = None
    working_tasks: list[tuple[datetime, TeamWorkingTask]] = []


def compose_team(
    roster: Sequence[TaskExpert],
    cards: Sequence[HomeTaskCard],
    open_views: Sequence[TaskView],
) -> list[TeamMemberState]:
    """Otto first, then the roster in order, ranked by state. An Expert no
    longer on the roster whose tasks still show gets a place too."""
    counts: defaultdict[str, _Counts] = defaultdict(_Counts)
    people: dict[str, TaskExpert | None] = {_OTTO: None}
    people |= {expert.id: expert for expert in roster}
    for card in cards:
        key = _key(card.expert)
        people.setdefault(key, card.expert)
        if card.kind != "result":
            counts[key].needs_you += 1
        elif is_new_result(card):
            counts[key].new_results += 1
    for view in open_views:
        _count_view(counts, people, view)
    rows = [_row(expert, counts[key]) for key, expert in people.items()]
    return sorted(rows, key=lambda row: _RANK[row.state])


def summarize(
    cards: Sequence[HomeTaskCard], open_views: Sequence[TaskView]
) -> HomeFeedSummary:
    return HomeFeedSummary(
        needs_you=sum(card.kind != "result" for card in cards),
        new_results=sum(is_new_result(card) for card in cards),
        working=sum(view.live_status == S.WORKING for view in open_views),
        carrying_on=sum(view.answered is not None for view in open_views),
    )


def _count_view(
    counts: defaultdict[str, _Counts],
    people: dict[str, TaskExpert | None],
    view: TaskView,
) -> None:
    if view.live_status not in (S.WORKING, S.SCHEDULED):
        return
    key = _key(view.expert)
    people.setdefault(key, view.expert)
    member = counts[key]
    if view.live_status == S.WORKING:
        member.working += 1
        # The view words it: the answer it carries, else what it does now.
        line = view.standing
        if member.line_at is None or view.updated_at > member.line_at:
            member.line, member.line_at = line, view.updated_at
        working = TeamWorkingTask(
            id=view.id,
            title=view.title,
            session_id=view.session_id,
            organization_id=view.organization_id,
            team_id=view.team_id,
            line=line,
        )
        member.working_tasks.append((view.updated_at, working))
        return
    member.scheduled += 1
    if view.next_run_at is not None and (
        member.next_run_at is None or view.next_run_at < member.next_run_at
    ):
        member.next_run_at = view.next_run_at


def _row(expert: TaskExpert | None, counts: _Counts) -> TeamMemberState:
    return TeamMemberState(
        expert=expert,
        state=_state(counts),
        needs_you=counts.needs_you,
        new_results=counts.new_results,
        working=counts.working,
        scheduled=counts.scheduled,
        next_run_at=counts.next_run_at,
        line=counts.line,
        working_tasks=[
            task
            for _, task in sorted(
                counts.working_tasks, key=lambda pair: pair[0], reverse=True
            )
        ],
    )


def _state(counts: _Counts) -> TeamMemberStateName:
    if counts.needs_you:
        return "needs_you"
    if counts.new_results:
        return "new_result"
    if counts.working:
        return "working"
    if counts.scheduled:
        return "scheduled"
    return "ready"


def _key(expert: TaskExpert | None) -> str:
    return expert.id if expert is not None else _OTTO
