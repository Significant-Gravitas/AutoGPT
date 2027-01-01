"""The alert cause catalog.

An Alert fires only for states where the platform is blocked on the human. Each
cause carries exactly the slots its sentences need, and knows how to render
itself three ways: as the primary block of an Alert, as a secondary "also
waiting" line when several alerts coalesce into one email, and as an attention
card in the Briefing when it was deduped, capped or has persisted.

Every sentence is assembled from those slots — there is no hand-written copy
per condition — and the CTA verb is always the fix, never "View dashboard".
"""

from datetime import datetime
from typing import Annotated, Generic, Literal, TypeVar, Union

from prisma.enums import AlertCause
from pydantic import BaseModel, Field

from backend.data.notifications import AlertAlsoItem, AlertFact, BriefingAttentionItem

# Blocked-on-everything first, forecasts last. The order is load-bearing: it
# picks which condition leads a coalesced Alert, and the Briefing's first
# attention card gets the strong amber rule.
SEVERITY: dict[AlertCause, int] = {
    AlertCause.ZERO_BALANCE: 0,
    AlertCause.AUTH_EXPIRED: 1,
    AlertCause.SCHEDULE_SKIPPED: 2,
    AlertCause.PAUSED_FAILURES: 3,
    AlertCause.CONTINUOUS_ERROR: 4,
    AlertCause.BLOCK_FAILED: 5,
    AlertCause.GUARDRAIL: 6,
    AlertCause.AWAITING_INPUT: 7,
    AlertCause.AWAITING_REVIEW: 8,
    AlertCause.LOW_BALANCE: 9,
}

# Why a schedule's runs fail the workflow's checks when they fire.
ScheduleProblem = Literal[
    "key_removed",
    "key_unusable",
    "inputs_invalid",
    "step_disabled",
    "not_shared",
    "only_to_view",
]


class EndedShare(BaseModel):
    """A schedule's workflow is no longer shared with the schedule's team, or only to
    view. Only names everybody in the organization may know: the schedule's whole team
    reads them."""

    problem: Literal["not_shared", "only_to_view"]
    # The schedule's team.
    team: str
    # Who shares it: the team that owns it, or the person whose own it is. Neither
    # where that team is private, or the person has left.
    from_team: str | None = None
    from_person: str | None = None


AlertCauseT = TypeVar("AlertCauseT", bound=AlertCause)


class BaseCause(BaseModel, Generic[AlertCauseT]):
    """Slots plus the four renderings every cause owes the email system."""

    cause: AlertCauseT
    # Relative path into the platform; the base URL is applied at render time
    # so a stored condition still links correctly after a domain change.
    cta_path: str

    @property
    def subject_line(self) -> str:
        return self.headline

    @property
    def preheader(self) -> str:
        return self.body

    @property
    def headline(self) -> str:
        raise NotImplementedError

    @property
    def body(self) -> str:
        raise NotImplementedError

    @property
    def cta_label(self) -> str:
        raise NotImplementedError

    @property
    def agent_label(self) -> str:
        """Name shown in bold on a coalesced line and in the Briefing card."""
        raise NotImplementedError

    @property
    def tag(self) -> str | None:
        """Short all-caps chip on the Briefing attention card."""
        return None

    @property
    def facts(self) -> list[AlertFact]:
        """Used when the load-bearing detail is data rather than prose."""
        return []

    @property
    def microcopy(self) -> str | None:
        return None

    def also_item(self, base_url: str) -> AlertAlsoItem:
        return AlertAlsoItem(
            agent=self.agent_label,
            text=self.body,
            link_label=self.cta_label,
            url=f"{base_url}{self.cta_path}",
        )

    def attention_item(self, base_url: str) -> BriefingAttentionItem:
        return BriefingAttentionItem(
            agent=self.agent_label,
            title=self.headline,
            tag=self.tag,
            body=self.body,
            cta_label=self.cta_label,
            cta_url=f"{base_url}{self.cta_path}",
        )


class AuthExpiredCause(BaseCause[Literal[AlertCause.AUTH_EXPIRED]]):
    cause: Literal[AlertCause.AUTH_EXPIRED] = AlertCause.AUTH_EXPIRED
    agent: str
    provider: str
    expired_at_label: str
    runs_skipped: int
    next_try_label: str

    @property
    def headline(self) -> str:
        return f"{self.agent} is stuck"

    @property
    def subject_line(self) -> str:
        return f"{self.agent} is stuck: {self.provider} needs a reconnect"

    @property
    def preheader(self) -> str:
        return (
            f"{self.provider}’s connection expired at {self.expired_at_label}, so "
            f"{self.agent} can’t run."
        )

    @property
    def body(self) -> str:
        runs = (
            "1 scheduled run has"
            if self.runs_skipped == 1
            else f"{self.runs_skipped} scheduled runs have"
        )
        return (
            f"{self.preheader} {runs} been skipped; the next try is at "
            f"{self.next_try_label}. Until then, its schedule is on hold."
        )

    @property
    def cta_label(self) -> str:
        return f"Reconnect {self.provider}"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return f"{self.runs_skipped} runs skipped" if self.runs_skipped else None

    @property
    def microcopy(self) -> str | None:
        return "Usually takes under a minute"


class ScheduleSkippedCause(BaseCause[Literal[AlertCause.SCHEDULE_SKIPPED]]):
    """A schedule whose runs fail the workflow's checks when they fire, or whose
    workflow its team may no longer run.

    The schedule is kept and each run skipped, so it can run again; deleting
    it is the owner's call. Edit Schedule picks a schedule's keys (#17543),
    so a key problem is fixed there, except on a schedule that runs for an
    expert, whose keys it doesn't offer. Its inputs can't be changed there,
    so for those the fix offered is a new schedule.
    """

    cause: Literal[AlertCause.SCHEDULE_SKIPPED] = AlertCause.SCHEDULE_SKIPPED
    agent: str
    problem: ScheduleProblem
    schedule: str | None = None
    # The removed key, as the Integrations page lists it.
    provider: str | None = None
    key_title: str | None = None
    # The switched-off step, as the builder names it.
    step: str | None = None
    # The schedule runs for an expert: Edit Schedule offers it no keys.
    for_expert: bool = False
    ended_share: EndedShare | None = None

    @property
    def headline(self) -> str:
        return f"{self.agent} is skipping its scheduled runs"

    @property
    def subject_line(self) -> str:
        reason = (
            _share_ended(self.ended_share)
            if self.ended_share
            else _SKIP_REASONS[self.problem]
        )
        return f"{self.headline}: {reason}"

    @property
    def preheader(self) -> str:
        schedule = (
            f"its schedule “{self.schedule}”" if self.schedule else "its schedule"
        )
        if self.problem == "key_removed":
            return f"{self._removed_key} that {schedule} ran on was removed."
        if self.problem == "key_unusable":
            return f"One of the keys {schedule} runs on can’t be used."
        if self.problem == "inputs_invalid":
            return (
                f"The inputs {schedule} runs with no longer pass the workflow’s "
                "checks."
            )
        if self.ended_share:
            ended = _share_ended(self.ended_share)
            if self.ended_share.problem == "not_shared":
                ended = f"I{ended[1:]}"
            return f"{ended}, so {schedule} can’t start a run."
        step = f"Its step “{self.step}”" if self.step else "One of its steps"
        return f"{step} is switched off, so {schedule} can’t start a run."

    @property
    def body(self) -> str:
        if self.ended_share:
            return f"{self.preheader} {_ended_share_fix(self.ended_share)}"
        expert_fix = _EXPERT_KEY_FIXES.get(self.problem) if self.for_expert else None
        return f"{self.preheader} {expert_fix or _SKIP_FIXES[self.problem]}"

    @property
    def cta_label(self) -> str:
        # Switched off by the platform more often than not, so the schedule
        # comes back on its own: the button shows the step, it doesn't ask for
        # it to be replaced.
        if self.problem == "step_disabled":
            return "See the step"
        return "See the schedule"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return "runs skipped"

    @property
    def _removed_key(self) -> str:
        if not self.provider:
            return "A key"
        title = f" “{self.key_title}”" if self.key_title else ""
        return f"The {self.provider} key{title}"


# The Library says the same in SKIPPED_RUNS_COPY and EXPERT_KEY_FIXES
# (frontend, SkippedRunsNotice/helpers.ts): change them together.
_SKIP_REASONS: dict[ScheduleProblem, str] = {
    "key_removed": "the key it used was removed",
    "key_unusable": "it can’t use one of its keys",
    "inputs_invalid": "its inputs no longer pass the workflow’s checks",
    "step_disabled": "one of its steps is switched off",
}


def _share_ended(ended: EndedShare) -> str:
    if ended.problem == "only_to_view":
        return f"{ended.team} can only view it now"
    return f"it is no longer shared with {ended.team}"


def _ended_share_fix(ended: EndedShare) -> str:
    who = ended.from_person or "whoever shares it"
    if ended.from_team:
        who = f"a team admin of {ended.from_team}"
    return (
        f"The schedule is kept and skips each run until {ended.team} can run it "
        f"again: ask {who}, or delete the schedule."
    )


_SKIP_FIXES: dict[ScheduleProblem, str] = {
    "key_removed": (
        "The schedule is kept and skips each run until it has another key: "
        "edit the schedule and choose one."
    ),
    "key_unusable": (
        "The schedule is kept and skips each run until it has a key that works: "
        "edit the schedule and choose one."
    ),
    "inputs_invalid": (
        "The schedule is kept and skips each run until they pass: schedule the "
        "workflow again with inputs that do, then delete this schedule."
    ),
    "step_disabled": (
        "The schedule is kept and runs again once its switched-off steps are "
        "back on. To run it sooner, replace them and make a new schedule, then "
        "delete this one."
    ),
}

# Edit Schedule offers no keys on a schedule that runs for an expert, so its
# key problems are fixed with a new schedule.
_EXPERT_KEY_FIXES: dict[ScheduleProblem, str] = {
    "key_removed": (
        "The schedule is kept and skips each run until it has another key: "
        "schedule the workflow again with one, then delete this schedule."
    ),
    "key_unusable": (
        "The schedule is kept and skips each run until it has a key that works: "
        "schedule the workflow again with one, then delete this schedule."
    ),
}


def schedule_skipped_key(schedule_id: str, generation: str) -> str:
    """The cause key of a schedule's skipped-runs alert: one per generation of
    the schedule's notice."""
    return f"schedule_skipped:{schedule_id}:{generation}"


def parse_schedule_skipped_key(key: str) -> tuple[str, str] | None:
    """The schedule and the notice generation a skipped-runs cause key names."""
    kind, _, rest = key.partition(":")
    schedule_id, _, generation = rest.rpartition(":")
    if kind != "schedule_skipped" or not schedule_id or not generation:
        return None
    return schedule_id, generation


class ScheduleSkippedAlertRef(BaseModel):
    """A skipped-runs alert, as the alert engine asks the scheduler about it."""

    schedule_id: str
    generation: str
    # When its row was raised: a run of the schedule since then ends it.
    raised_at: datetime


class PausedFailuresCause(BaseCause[Literal[AlertCause.PAUSED_FAILURES]]):
    cause: Literal[AlertCause.PAUSED_FAILURES] = AlertCause.PAUSED_FAILURES
    agent: str
    step: str
    consecutive_failures: int

    @property
    def headline(self) -> str:
        return f"{self.agent} paused itself"

    @property
    def preheader(self) -> str:
        return (
            f"The step “{self.step}” failed on {self.consecutive_failures} "
            "consecutive runs."
        )

    @property
    def body(self) -> str:
        return f"{self.preheader} It stays paused until you take a look."

    @property
    def cta_label(self) -> str:
        return "See the failing step"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return f"{self.consecutive_failures} fails on one step"


class BlockFailedCause(BaseCause[Literal[AlertCause.BLOCK_FAILED]]):
    cause: Literal[AlertCause.BLOCK_FAILED] = AlertCause.BLOCK_FAILED
    agent: str
    step: str
    failure_count: int
    error: str

    @property
    def headline(self) -> str:
        return f"{self.agent} keeps failing on one step"

    @property
    def preheader(self) -> str:
        return f"Every run gets as far as “{self.step}” and stops there."

    @property
    def body(self) -> str:
        return (
            f"{self.preheader} The rest of {self.agent} is fine: "
            "this one step needs a look."
        )

    @property
    def cta_label(self) -> str:
        return "See the failing step"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return f"{self.failure_count} failures"

    @property
    def facts(self) -> list[AlertFact]:
        return [
            AlertFact(label="Failing step", value=self.step),
            AlertFact(label="Failures", value=str(self.failure_count)),
            AlertFact(label="Error", value=self.error),
        ]


class ContinuousErrorCause(BaseCause[Literal[AlertCause.CONTINUOUS_ERROR]]):
    cause: Literal[AlertCause.CONTINUOUS_ERROR] = AlertCause.CONTINUOUS_ERROR
    agent: str
    days: int
    failing_since_label: str
    consecutive_failures: int
    error: str
    credits_spent: float
    fix_label: str = "See what’s failing"

    @property
    def headline(self) -> str:
        day_word = "day" if self.days == 1 else "days"
        return f"{self.agent} has been failing for {self.days} {day_word}"

    @property
    def body(self) -> str:
        return (
            f"Every scheduled run since {self.failing_since_label} has ended the same "
            "way, and each attempt still costs credits."
        )

    @property
    def cta_label(self) -> str:
        return self.fix_label

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return f"failing {self.days}d"

    @property
    def facts(self) -> list[AlertFact]:
        return [
            AlertFact(label="Failing since", value=self.failing_since_label),
            AlertFact(
                label="Consecutive failures", value=str(self.consecutive_failures)
            ),
            AlertFact(label="Error", value=self.error),
            AlertFact(
                label="Credits spent retrying", value=f"{self.credits_spent:,.2f}"
            ),
        ]


class AwaitingReviewCause(BaseCause[Literal[AlertCause.AWAITING_REVIEW]]):
    cause: Literal[AlertCause.AWAITING_REVIEW] = AlertCause.AWAITING_REVIEW
    agent: str
    count: int
    since_label: str

    @property
    def headline(self) -> str:
        return f"{self.agent} is waiting on your review"

    @property
    def preheader(self) -> str:
        output = "1 output" if self.count == 1 else f"{self.count} outputs"
        return f"{output} waiting since {self.since_label}."

    @property
    def body(self) -> str:
        return f"{self.preheader} Nothing sends until you approve or dismiss."

    @property
    def cta_label(self) -> str:
        return f"Review {self.count} output" + ("" if self.count == 1 else "s")

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return f"{self.count} waiting"


class AwaitingInputCause(BaseCause[Literal[AlertCause.AWAITING_INPUT]]):
    cause: Literal[AlertCause.AWAITING_INPUT] = AlertCause.AWAITING_INPUT
    agent: str
    field_name: str

    @property
    def headline(self) -> str:
        return f"{self.agent} needs an input from you"

    @property
    def body(self) -> str:
        return f"Its current run is waiting for a value for “{self.field_name}”."

    @property
    def cta_label(self) -> str:
        return "Provide the input"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return "waiting on input"


class LowBalanceCause(BaseCause[Literal[AlertCause.LOW_BALANCE]]):
    """The forecast slots are optional on purpose.

    A run-out date is only worth stating when it is derived from what the
    account actually spends. With too little history the alert still says the
    balance is low — it just does not invent a date, because a wrong date in
    this email is worse than no date.
    """

    cause: Literal[AlertCause.LOW_BALANCE] = AlertCause.LOW_BALANCE
    days_left: int | None = None
    daily_rate_display: str | None = None
    balance_display: str
    runs_out_label: str | None = None
    scheduled_agents: int

    @property
    def headline(self) -> str:
        if self.days_left is None:
            return "Your credits are running low"
        day_word = "day" if self.days_left == 1 else "days"
        return f"Your credits run out in about {self.days_left} {day_word}"

    @property
    def preheader(self) -> str:
        if self.days_left is None:
            return f"{self.balance_display} left."
        return (
            f"At about {self.daily_rate_display} a day, the {self.balance_display} "
            f"you have left runs out around {self.runs_out_label}."
        )

    @property
    def body(self) -> str:
        agents = (
            "1 scheduled workflow would stop"
            if self.scheduled_agents == 1
            else f"{self.scheduled_agents} scheduled workflows would stop"
        )
        if self.days_left is None:
            # No usable spend history: state the balance and the stake, and
            # stop short of a date we cannot stand behind.
            return f"{self.preheader} {agents} when it runs out."
        return f"{self.preheader} {agents}."

    @property
    def cta_label(self) -> str:
        return "Top up credits"

    @property
    def agent_label(self) -> str:
        return "Your balance"

    @property
    def tag(self) -> str | None:
        if self.days_left is None:
            return "low balance"
        day_word = "day" if self.days_left == 1 else "days"
        return f"~{self.days_left} {day_word} left"


class ZeroBalanceCause(BaseCause[Literal[AlertCause.ZERO_BALANCE]]):
    cause: Literal[AlertCause.ZERO_BALANCE] = AlertCause.ZERO_BALANCE
    agent: str
    shortfall_display: str

    @property
    def headline(self) -> str:
        return f"{self.agent} stopped: you are out of credits"

    @property
    def preheader(self) -> str:
        return f"{self.agent} needs {self.shortfall_display} more to finish."

    @property
    def body(self) -> str:
        return f"{self.preheader} It stays stopped until you top up."

    @property
    def cta_label(self) -> str:
        return "Top up credits"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return "out of credits"


class GuardrailCause(BaseCause[Literal[AlertCause.GUARDRAIL]]):
    cause: Literal[AlertCause.GUARDRAIL] = AlertCause.GUARDRAIL
    agent: str
    limit_display: str
    period_noun: str
    reset_label: str

    @property
    def headline(self) -> str:
        return f"{self.agent} hit its budget"

    @property
    def preheader(self) -> str:
        return (
            f"Reached its {self.limit_display} budget for this "
            f"{self.period_noun} and stopped mid-run."
        )

    @property
    def body(self) -> str:
        return f"{self.preheader} Resumes {self.reset_label}."

    @property
    def cta_label(self) -> str:
        return "Review budget"

    @property
    def agent_label(self) -> str:
        return self.agent

    @property
    def tag(self) -> str | None:
        return "budget hit"


AlertCausePayload = Annotated[
    Union[
        AuthExpiredCause,
        ScheduleSkippedCause,
        PausedFailuresCause,
        BlockFailedCause,
        ContinuousErrorCause,
        AwaitingReviewCause,
        AwaitingInputCause,
        LowBalanceCause,
        ZeroBalanceCause,
        GuardrailCause,
    ],
    Field(discriminator="cause"),
]

_BY_CAUSE: dict[AlertCause, type[BaseCause]] = {
    AlertCause.AUTH_EXPIRED: AuthExpiredCause,
    AlertCause.SCHEDULE_SKIPPED: ScheduleSkippedCause,
    AlertCause.PAUSED_FAILURES: PausedFailuresCause,
    AlertCause.BLOCK_FAILED: BlockFailedCause,
    AlertCause.CONTINUOUS_ERROR: ContinuousErrorCause,
    AlertCause.AWAITING_REVIEW: AwaitingReviewCause,
    AlertCause.AWAITING_INPUT: AwaitingInputCause,
    AlertCause.LOW_BALANCE: LowBalanceCause,
    AlertCause.ZERO_BALANCE: ZeroBalanceCause,
    AlertCause.GUARDRAIL: GuardrailCause,
}


def parse_cause(cause: AlertCause, data: dict) -> BaseCause:
    """Rebuild a stored condition into its cause model."""
    return _BY_CAUSE[cause].model_validate(data)
