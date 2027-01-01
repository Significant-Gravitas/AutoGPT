"""What a scheduled chat tells its owner when one of its runs was skipped.

The scheduler skips a scheduled chat's run when its owner may not start a
turn: no plan, a lost ChatGPT connection, or a used-up usage limit. A repeating
schedule stays registered and picks up again by itself once that changes.
Skipping is right; skipping without a word is not. So the chat gets one note
per window saying why, with the fix on a button (SECRT-2879).

The note is a card for the owner, not part of the conversation: its metadata
keeps it out of everything the model reads (``hidden_rows``).
"""

import logging
import uuid
from asyncio import timeout
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from backend.copilot.hidden_rows import HIDDEN_FROM_MODEL_KEY
from backend.copilot.scheduled_chats.cadence import runs_more_than_weekly
from backend.copilot.turn_queue import TurnRefusal
from backend.data.db_accessors import chat_db, org_plan_db
from backend.data.entitlement import team_org_snapshot
from backend.util.dropped_cancel import raise_a_dropped_cancel

logger = logging.getLogger(__name__)

# The ``kind`` the chat page renders as a card rather than a reply.
NOTICE_METADATA_KIND = "scheduled_chat_notice"

BILLING_PATH = "/settings/billing"
INTEGRATIONS_PATH = "/settings/integrations"

_MESSAGE_NAMESPACE = uuid.UUID("5d0a3a4e-2f3b-5c8e-9a51-6e7c0b1d2f43")
_TITLE_MAX = 60
_ORGANIZATION_TIMEOUT_SECONDS = 5

# Skipped before it started: a used-up limit, no plan, a lost ChatGPT plan.
# Failed after it started (``failure_notices``): a connection, an unlinked chat
# platform, the run's own spending or step limit, any other error, and the
# note that a paused chat was resumed.
NoticeReason = Literal[
    "usage",
    "no_plan",
    "codex_access",
    "connection",
    "chat_link",
    "budget",
    "error",
    "resumed",
]
# What became of the skipped run: a repeating schedule keeps its next time, a
# one-shot either waits for its usage window to reset or is gone, at once or
# after PLAN_RENEWAL_WAIT_DAYS of waiting for its organization's plan.
SkippedRun = Literal["recurring", "waits_for_reset", "dropped", "waited_out"]
PLAN_RENEWAL_WAIT_DAYS = 90


class NoticeLink(BaseModel):
    """A button that opens a page, such as billing."""

    kind: Literal["link"] = "link"
    label: str
    href: str


class NoticeResume(BaseModel):
    """A button that resumes the paused scheduled chat the note is about."""

    kind: Literal["resume"] = "resume"
    label: str = "Resume"


class NoticeReconnect(BaseModel):
    """A button that opens the connect dialog for one provider, and resumes
    the scheduled chat once the connection is made."""

    kind: Literal["reconnect"] = "reconnect"
    label: str
    provider: str


class NoticeRunLessOften(BaseModel):
    """A button that offers cadences that run the scheduled chat less often,
    so its runs fit the owner's usage limit."""

    kind: Literal["run_less_often"] = "run_less_often"
    label: str = "Run less often"


NoticeAction = Annotated[
    Union[NoticeLink, NoticeResume, NoticeReconnect, NoticeRunLessOften],
    Field(discriminator="kind"),
]


class PlanOrganization(BaseModel):
    """The organization whose plan a scheduled chat runs on."""

    name: str | None = None
    # False when it couldn't be read whether it is one: somebody's own place has an
    # organization id too.
    certain: bool = True


class ScheduledChatNotice(BaseModel):
    reason: NoticeReason
    headline: str
    body: str
    # When the schedule runs again by itself, where it does.
    resumes_at: datetime | None = None
    actions: list[NoticeAction]
    # Names the window this note covers, so a schedule says it once per
    # window: part of the message id.
    window_key: str

    @property
    def content(self) -> str:
        """The text, for anything that shows the message without the card."""
        return f"{self.headline}. {self.body}"

    def metadata(self, *, schedule_key: str, title: str) -> dict[str, Any]:
        return {
            "kind": NOTICE_METADATA_KIND,
            HIDDEN_FROM_MODEL_KEY: True,
            "reason": self.reason,
            "schedule_key": schedule_key,
            "title": title,
            "headline": self.headline,
            "body": self.body,
            "resumes_at": self.resumes_at.isoformat() if self.resumes_at else None,
            "actions": [action.model_dump() for action in self.actions],
        }


def skip_notice(
    refusal: TurnRefusal,
    *,
    title: str,
    now: datetime,
    run: SkippedRun,
    user_timezone: str | None = None,
    crons: list[str] | None = None,
    organization: PlanOrganization | None = None,
) -> ScheduledChatNotice | None:
    """What to tell the owner about a run *refusal* stopped, or None when
    there is nothing for them to do (a banned account, or an outage on our
    side) or the run only waits for an ended plan's renewal: the chat and the
    Scheduled page say so while it does. Once a one-shot has *waited_out* its
    days it is gone, and its chat is told.
    Times are in *user_timezone*, the one the schedule was made in, else
    UTC. *crons* are the schedule's, for offering to run it less often.
    *organization* is the one without a plan (`plan_organization`), None when
    the owner's own plan decides."""
    if refusal.kind == "usage" and refusal.window in ("daily", "weekly"):
        notice = _usage_notice(
            refusal, title=title, run=run, user_timezone=user_timezone
        )
        # Its runs could fit the allowance: only a repeating schedule, with
        # something less often than it to offer. Every skipped run gets here
        # and its window's note is written once, so the dialog builds the
        # ladder, not this.
        if run == "recurring" and runs_more_than_weekly(
            crons or [], user_timezone or "UTC", now
        ):
            notice.actions.append(NoticeRunLessOften())
        return notice
    if refusal.kind == "usage":
        return _plan_notice(
            title=title,
            run=run,
            headline="Skipped: your trial's usage limit is used up",
            window_key=f"trial:{_iso_week(now)}",
        )
    if refusal.kind == "no_plan":
        return _plan_notice(
            title=title,
            run=run,
            headline="Skipped: scheduled chats need a plan",
            window_key=f"no_plan:{_iso_week(now)}",
            organization=organization,
        )
    if refusal.kind == "plan_ended" and run == "waited_out":
        return _waited_out_notice(title=title, organization=organization, now=now)
    if refusal.kind == "codex_access":
        # A one-shot is gone by now; only a repeating schedule comes back.
        after = (
            " Reconnect it in Settings and the chat runs again at its next time."
            if run == "recurring"
            else " Reconnect it in Settings, then ask for it again."
        )
        return ScheduledChatNotice(
            reason="codex_access",
            headline="Skipped: your ChatGPT connection isn't available",
            body=(
                f"“{title}” didn't run: it runs on your ChatGPT plan, which "
                f"Otto can't use right now.{after}"
            ),
            actions=[NoticeLink(label="Open settings", href=INTEGRATIONS_PATH)],
            window_key=f"codex_access:{_iso_week(now)}",
        )
    return None


def _usage_notice(
    refusal: TurnRefusal,
    *,
    title: str,
    run: SkippedRun,
    user_timezone: str | None,
) -> ScheduledChatNotice:
    daily = refusal.window == "daily"
    resets_at = refusal.resets_at
    if resets_at is None:
        when = "when the limit resets"
    else:
        local = _in_timezone(resets_at, user_timezone)
        clock = f"{local:%H:%M} {local.tzname()}"
        # Monday 00:00 UTC is still Sunday for someone in Chicago.
        when = (
            f"when the limit resets at {clock}"
            if daily
            else f"when the limit resets on {local:%A} at {clock}"
        )
    if run == "waits_for_reset":
        body = f"“{title}” will run {when}."
    elif run == "recurring":
        body = f"“{title}” didn't run. Scheduled chats run again {when}."
    else:
        body = f"“{title}” didn't run."
    return ScheduledChatNotice(
        reason="usage",
        headline=(
            "Skipped: daily usage limit reached"
            if daily
            else "Skipped: weekly usage limit reached"
        ),
        body=body,
        resumes_at=resets_at if run != "dropped" else None,
        actions=[NoticeLink(label="Upgrade", href=BILLING_PATH)],
        window_key=(
            f"usage:{refusal.window}:"
            f"{resets_at.isoformat() if resets_at else 'unknown'}"
        ),
    )


def _plan_notice(
    *,
    title: str,
    run: SkippedRun,
    headline: str,
    window_key: str,
    organization: PlanOrganization | None = None,
) -> ScheduledChatNotice:
    """No window resets these, so a repeating schedule waits for a plan, and
    the note repeats at most weekly while it does. A single chat is gone."""
    if organization is None:
        plan, one = "you choose a plan", "you have one"
    elif not organization.certain:
        plan, one = "there is a plan", "there is one"
    else:
        holder = organization.name or "your organization"
        plan, one = f"{holder} has a plan", f"{holder} has one"
    if run == "recurring":
        after = f"Scheduled chats start again once {plan}."
    else:
        after = f"Scheduled chats need a plan. Ask for it again once {one}."
    body = f"“{title}” didn't run. {after}"
    return ScheduledChatNotice(
        reason="no_plan",
        headline=headline,
        body=body,
        actions=[NoticeLink(label="Choose a plan", href=BILLING_PATH)],
        window_key=window_key,
    )


def _waited_out_notice(
    *, title: str, organization: PlanOrganization | None, now: datetime
) -> ScheduledChatNotice:
    holder = (organization.name if organization else None) or "your organization"
    return ScheduledChatNotice(
        reason="no_plan",
        headline=(
            f"Skipped: waited {PLAN_RENEWAL_WAIT_DAYS} days for the plan to be renewed"
        ),
        body=(
            f"“{title}” never ran. Ask for it again once {holder}'s plan is renewed."
        ),
        actions=[NoticeLink(label="Choose a plan", href=BILLING_PATH)],
        window_key=f"plan_renewal:{_iso_week(now)}",
    )


async def plan_organization(
    refusal: TurnRefusal, organization_id: str | None, *, run: SkippedRun | None = None
) -> PlanOrganization | None:
    """The organization whose plan stopped the run, for the note's words. None when it
    is the owner's own plan, or the note names none."""
    if refusal.kind != "no_plan" and run != "waited_out":
        return None
    organization = PlanOrganization(certain=False)
    try:
        async with timeout(_ORGANIZATION_TIMEOUT_SECONDS):
            team = await team_org_snapshot(organization_id)
            raise_a_dropped_cancel()
            if team is None:
                return None
            organization.certain = True
            organization.name = await org_plan_db().query_org_name(team.org_id)
    except Exception:
        logger.warning(
            f"Could not read organization {organization_id} for a skipped chat's note",
            exc_info=True,
        )
    return organization


def schedule_title(*, routine_title: str | None, message: str) -> str:
    """How the note names the scheduled chat: a routine by its title, a
    follow-up by the start of the message it sends."""
    if routine_title:
        return routine_title
    first_line = next(
        (line.strip() for line in message.splitlines() if line.strip()), ""
    )
    if len(first_line) <= _TITLE_MAX:
        return first_line or "Scheduled chat"
    return f"{first_line[: _TITLE_MAX - 1].rstrip()}…"


def notice_message_id(*, user_id: str, schedule_key: str, window_key: str) -> str:
    """Deterministic, so a second skip in the same window writes nothing."""
    return str(uuid.uuid5(_MESSAGE_NAMESPACE, f"{user_id}:{schedule_key}:{window_key}"))


async def post_notice(
    notice: ScheduledChatNotice,
    *,
    user_id: str,
    schedule_key: str,
    title: str,
    session_id: str | None,
    expert_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> bool:
    """Post *notice* where its owner will see it, and say whether it posted.

    Into the scheduled chat's own thread when it has one. A run that would
    have opened a fresh chat has none yet, so the note goes to the expert's
    latest thread, or for an AutoPilot schedule into a new chat named for the
    schedule, where its run would have gone: both in the schedule's
    organization and team. An expert's threads only exist inside an
    organization, so an expert schedule without one gets no note. The message
    id keeps that to one chat per window.
    """
    message_id = notice_message_id(
        user_id=user_id, schedule_key=schedule_key, window_key=notice.window_key
    )
    metadata = notice.metadata(schedule_key=schedule_key, title=title)
    db = chat_db()
    if session_id is not None:
        return await db.append_session_message(
            session_id=session_id,
            user_id=user_id,
            content=notice.content,
            message_id=message_id,
            metadata=metadata,
        )
    if expert_id is not None:
        if organization_id is None:
            return False
        posted_in = await db.append_expert_run_message(
            user_id=user_id,
            expert_id=expert_id,
            content=notice.content,
            message_id=message_id,
            organization_id=organization_id,
            team_id=team_id,
            metadata=metadata,
        )
    else:
        posted_in = await db.append_plain_session_message(
            user_id=user_id,
            content=notice.content,
            message_id=message_id,
            metadata=metadata,
            title=title,
            organization_id=organization_id,
            team_id=team_id,
        )
    return posted_in is not None


def _iso_week(now: datetime) -> str:
    year, week, _ = now.isocalendar()
    return f"{year}-W{week:02d}"


def _in_timezone(when: datetime, user_timezone: str | None) -> datetime:
    """*when* on the owner's clock, or UTC when their zone is unknown."""
    if user_timezone:
        try:
            return when.astimezone(ZoneInfo(user_timezone))
        except (ZoneInfoNotFoundError, ValueError):
            pass
    return when.astimezone(timezone.utc)
