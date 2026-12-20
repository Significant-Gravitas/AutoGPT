"""A collection's rules: which change runs which workflow, and the bounds on it."""

from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

MAX_RULES_PER_COLLECTION = 5
# Runs one rule may start; the owner may lower them, never raise them.
RULE_HOURLY_CAP = 60
RULE_DAILY_CAP = 500
# The most a rule's monthly dollar limit can be, in cents; the owner sets it.
MAX_RULE_MONTHLY_CAP_CENTS = 1_000_000
# Runs all of one user's rules may start in an hour.
USER_HOURLY_RULE_RUNS = 200
# A change made this many rule runs deep fires nothing, which ends every cycle.
MAX_RULE_DEPTH = 3
MAX_FAILED_STARTS = 5
# Past its rule's daily cap window a change or a lost run is too late to start.
GIVE_UP_AFTER = timedelta(days=1)
MAX_RULE_INPUTS = 6
MAX_RULE_VALUE_CHARS = 200
# A date rule runs this many days before (negative) or after the date, at most.
MAX_RULE_DAYS = 365
# Date rules are checked once a day from this local hour, the briefing's.
DATE_RULE_HOUR = 7
# Mornings a date pass missed are caught up this many days back, at most.
DATE_CATCH_UP_DAYS = 2

RuleEvent = Literal["row_added", "field_changed", "field_set_to", "date_reached"]
RuleValue = str | float | bool
FireStatus = Literal["claimed", "started", "failed"]
InputSource = Annotated[str, Field(min_length=1, max_length=121)]


class RuleSpec(BaseModel):
    """A rule as Otto or the page sets it; *workflow* is a library entry's id."""

    name: str = Field(min_length=1, max_length=80)
    event: RuleEvent
    field: str | None = None
    value: RuleValue | None = None
    # date_reached only: days after the date the rule runs, negative for before.
    days: int | None = Field(default=None, ge=-MAX_RULE_DAYS, le=MAX_RULE_DAYS)
    workflow: str = Field(min_length=1)
    inputs: dict[str, InputSource] = Field(
        default_factory=dict, max_length=MAX_RULE_INPUTS
    )
    hourly_cap: int = Field(default=RULE_HOURLY_CAP, ge=1, le=RULE_HOURLY_CAP)
    daily_cap: int = Field(default=RULE_DAILY_CAP, ge=1, le=RULE_DAILY_CAP)
    # What its runs may cost over the last 30 days before it pauses itself.
    monthly_cap_cents: int | None = Field(
        default=None, ge=1, le=MAX_RULE_MONTHLY_CAP_CENTS
    )
    enabled: bool = True

    @field_validator("name")
    @classmethod
    def _named(cls, name: str) -> str:
        if not name.strip():
            raise ValueError("A rule needs a name")
        return name.strip()


class RuleWorkflow(BaseModel):
    """The library entry a rule runs, read where the user's credentials can be
    matched, so the store can check the rule against it."""

    library_agent_id: str
    name: str
    input_names: list[str]
    required_inputs: list[str]
    # Input name -> credentials meta, as add_graph_execution takes them.
    credentials: dict[str, dict[str, Any]] = Field(default_factory=dict)
    graph_id: str = ""
    # The version a rule runs: only its runs price one.
    graph_version: int = 0
    # What a run costs at least before it has run: its steps' list prices.
    preflight_cents: int = 0
    # The expert whose rule this is: its runs are that expert's.
    expert_id: str | None = None


class RuleUpdate(BaseModel):
    enabled: bool | None = None
    hourly_cap: int | None = Field(default=None, ge=1, le=RULE_HOURLY_CAP)
    daily_cap: int | None = Field(default=None, ge=1, le=RULE_DAILY_CAP)
    # Sent as null, it removes the limit; left out, it stays as it is.
    monthly_cap_cents: int | None = Field(
        default=None, ge=1, le=MAX_RULE_MONTHLY_CAP_CENTS
    )


class CollectionRuleInfo(BaseModel):
    id: str
    collection_id: str
    name: str
    event: RuleEvent
    field: str | None = None
    value: RuleValue | None = None
    days: int | None = None
    library_agent_id: str
    workflow_name: str
    inputs: dict[str, str]
    enabled: bool
    # Set when the rule stopped itself; switching it on clears it.
    paused_reason: str | None = None
    hourly_cap: int
    daily_cap: int
    monthly_cap_cents: int | None = None
    runs_last_hour: int = 0
    # What the runs it started in the last 30 days cost; a workflow one of
    # those runs started itself is not counted.
    runs_last_30_days: int = 0
    cost_last_30_days_cents: int = 0
    updated_at: datetime


class PausedRule(BaseModel):
    name: str
    reason: str


class PausedRuleNotice(BaseModel):
    """A rule that stopped itself, for Home to tell its owner."""

    rule_id: str
    rule_name: str
    collection_id: str
    collection_name: str
    reason: str
    paused_at: datetime


class RuleCause(BaseModel):
    """The run or chat that made a write, the rule that started that run, and
    how many rule runs deep it is."""

    rule_id: str | None = None
    depth: int = 0
    run_id: str | None = None
    session_id: str | None = None
    # A write taken back, or a value a row looks up from the written one: what
    # it changes is recorded and matched by no rule.
    quiet: bool = False
    # Set with quiet on a value a row looks up from the written one, so its
    # history entry says why no rule ran.
    looked_up: bool = False


class RuleStart(BaseModel):
    """A run the dispatcher claimed for a rule, for the scheduler to start."""

    fire_id: str
    rule_id: str
    user_id: str
    graph_id: str
    graph_version: int
    inputs: dict[str, Any]
    credentials: dict[str, dict[str, Any]] = Field(default_factory=dict)
    expert_id: str | None = None
    # The library entry's, so the run is in the workflow's organization, as a
    # schedule's run is in the schedule's.
    organization_id: str | None = None
    team_id: str | None = None


NO_CAUSE = RuleCause()
# Put back, restore and undo, which start no rule.
TAKE_BACK = RuleCause(quiet=True)
