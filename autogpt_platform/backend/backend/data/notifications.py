"""Payloads for every email the platform sends.

Four product-notification families (Briefing, Alert, Verdict, Ops), Otto's
task updates, and the account/billing service messages. Each model is exactly
the render context its Jinja template expects, minus the per-recipient values
(`user_email`, `urls`) which the renderer injects — so a payload can be
queued, persisted and replayed without carrying a copy of our own URLs around.

There is deliberately no per-run notification type. A finished run is evidence
for the Briefing's highlights, not a message of its own.
"""

import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Generic, Literal, Optional, Self, TypeVar, Union
from uuid import uuid4

from prisma.enums import (
    BriefingFrequency,
    ExpertTaskOrigin,
    NotificationType,
    SubmissionStatus,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
    model_validator,
)

from backend.util.logging import TruncatedLogger

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[NotificationService]")

NotificationDataType_co = TypeVar(
    "NotificationDataType_co", bound="BaseNotificationData", covariant=True
)


class BaseNotificationData(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ─────────────────────────── The Briefing ───────────────────────────


class BriefingPeriod(BaseModel):
    label: str = Field(
        description='Range shown in the eyebrow, "Mon 27 Jul – Sun 2 Aug"'
    )
    noun: str = Field(description='"this week" / "yesterday" / "in July"')
    adjective: str = Field(description='"week" / "day" / "month"')
    frequency: Literal["daily", "weekly", "monthly"]


class BriefingTotals(BaseModel):
    """Server-side invariants: `runs` equals the sum of the ledger's runs, and
    `agents_active` equals `len(ledger)` — the lede counts the agents that ran
    and the ledger lists exactly those."""

    runs: int
    agents_active: int
    agents_idle: int = 0
    failed: int = 0
    credits_used: float
    credits_balance: float
    usd_estimate: float | None = None


class BriefingAttentionItem(BaseModel):
    agent: str
    title: str
    tag: str | None = None
    body: str
    cta_label: str
    cta_url: str


class BriefingHighlight(BaseModel):
    agent: str
    gist: str
    link_label: str
    url: str


class BriefingLedgerRow(BaseModel):
    agent: str
    runs: int
    credits: float
    issues_label: str | None = None
    issues_kind: Literal["fail", "warn"] | None = None


class BriefingData(BaseNotificationData):
    mode: Literal["standard", "quiet"] = "standard"
    period: BriefingPeriod
    totals: BriefingTotals
    standout: str | None = None
    subject_note: str | None = None
    # Order is load-bearing: sorted by severity, because the first card gets
    # the strong amber rule and the rest a lighter one.
    attention: list[BriefingAttentionItem] = Field(default_factory=list)
    highlights: list[BriefingHighlight] = Field(default_factory=list)
    # Arrives pre-sorted by interestingness, and already capped: the payload
    # carries what the email shows plus a count of what it does not, rather
    # than every row a busy account produced.
    ledger: list[BriefingLedgerRow] = Field(default_factory=list)
    # Pre-aggregated so the "+ N quieter agents ran M times" line survives the
    # cap: the rows themselves are dropped, their totals are not.
    ledger_overflow: int = 0
    ledger_overflow_runs: int = 0
    ledger_overflow_issues: int = 0
    only_agent: str | None = None
    quiet_summary: str | None = None


# ───────────────────────────── The Alert ─────────────────────────────


class AlertFact(BaseModel):
    label: str
    value: str


class AlertPrimary(BaseModel):
    headline: str
    body: str
    cta_label: str
    cta_url: str
    # Written from the cause catalog, not left to the template to guess: the
    # subject states the blockage and its cause, and the preheader carries the
    # detail that decides whether this needs opening now.
    subject: str
    preheader: str
    microcopy: str | None = None
    facts: list[AlertFact] = Field(default_factory=list)


class AlertAlsoItem(BaseModel):
    agent: str
    text: str
    link_label: str
    url: str


class AlertData(BaseNotificationData):
    timestamp_label: str
    primary: AlertPrimary
    also: list[AlertAlsoItem] = Field(default_factory=list)
    also_label: str | None = None


# ──────────────────────────── The Verdict ────────────────────────────


class VerdictData(BaseNotificationData):
    """A store submission was reviewed. `changes` is the preferred shape — the
    review UI should collect discrete items — with free-text `comments` as the
    fallback. Empty and whitespace-only feedback are both handled by the
    template rather than papered over here."""

    outcome: Literal["approved", "changes"]
    agent_name: str
    version: int = 1
    reviewer_name: str
    reviewed_at_label: str
    comments: str = ""
    changes: list[str] = Field(default_factory=list)
    closing_note: str | None = None
    store_url: str | None = None
    share_url: str | None = None
    resubmit_url: str | None = None


# ────────────────────────── Ops (internal) ──────────────────────────


class OpsData(BaseNotificationData):
    """Internal refunds-team mail. Not customer-facing, and the only family
    that must NOT carry List-Unsubscribe headers."""

    kind: Literal["request", "processed"]
    user_name: str
    user_email: str
    user_id: str
    transaction_id: str
    refund_request_id: str
    amount_cents: int
    balance_cents: int
    reason: str = ""
    recipient: str
    stripe_url: str
    admin_url: str
    # Absolute, never a duration — the email is read hours later.
    age_label: str | None = None
    requested_at_label: str | None = None
    processed_at_label: str | None = None


# ───────────────────── Account & billing messages ─────────────────────


class SubscriptionPlan(BaseModel):
    name: str = Field(description='"Pro" / "Max"')
    cycle: Literal["monthly", "yearly"]
    cycle_noun: Literal["month", "year"]
    label: str = Field(description='"Pro · monthly"')
    price_display: str = Field(description='"$50.00 / month"')


class CardDetails(BaseModel):
    brand: str
    last4: str


class LifecycleData(BaseNotificationData):
    """Shared shape for the billing emails. `user_name` is the greeting name;
    every other sentence is assembled from the slots below by the template."""

    user_name: str
    plan: SubscriptionPlan


class SubscriptionWelcomeData(LifecycleData):
    renews_label: str
    experts_enabled: bool = False


class PaymentFailedData(LifecycleData):
    amount_display: str
    card: CardDetails
    next_retry_label: str | None = None


class PaymentFinalNoticeData(LifecycleData):
    amount_display: str
    payment_url: str | None = None
    last_attempt_label: str | None = None
    # Transitional: old queued notices carry a renewal date, not an attempt date.
    pauses_label: str | None = None


class SubscriptionCancelledData(LifecycleData):
    access_until_label: str


class SubscriptionResumedData(LifecycleData):
    renews_label: str


class SubscriptionEndedData(LifecycleData):
    ended_label: str
    due_to_payment: bool


class TrialUpdateData(LifecycleData):
    notice_key: str | None = None
    kind: Literal[
        "started",
        "ending",
        "expiring",
        "last_call",
        "canceled",
        "resumed",
        "ended",
        "converted",
        "payment_failed",
    ]
    ends_label: str
    started_label: str | None = None
    onboarding_credit_amount: int
    offer_version: str


# ──────────────────────────── Task updates ────────────────────────────


# What a task email tells about a task: it needs the person, or it is ready.
TaskEmailKind = Literal["needs_you", "ready"]


class TaskUpdateItem(BaseModel):
    """One task in Otto's email: what it needs from the person, or what is ready."""

    kind: TaskEmailKind
    title: str
    expert: str | None = Field(
        default=None, description="The Expert who has the task; None is Otto."
    )
    waiting_on: str | None = None
    summary: str | None = None
    files: list[str] = Field(default_factory=list)
    more_files: int = 0
    next_step: str | None = Field(
        default=None, description="The next step the Expert offers, by its title."
    )
    url: str = Field(description="The task's chat, opened at the task's card.")


class TaskEmailTold(BaseModel):
    """One task an email tells about, as its analytics record it: ids and
    kinds only."""

    task_id: str
    expert_id: str | None = None
    origin: ExpertTaskOrigin | None = None
    kind: TaskEmailKind


class TaskUpdateData(BaseNotificationData):
    """Otto's email when tasks need the person or have results. `tasks` arrives
    most urgent first and already capped; the counts carry the rest."""

    tasks: list[TaskUpdateItem] = Field(min_length=1)
    more_needs_you: int = 0
    more_ready: int = 0
    task_ids: list[str] = Field(
        default_factory=list,
        description="Every task the email tells about, listed or counted.",
    )
    email_id: str = Field(
        default="", description="The email's own id, which its links carry."
    )
    told: list[TaskEmailTold] = Field(
        default_factory=list,
        description="Every task the email tells about, in its order, for analytics.",
    )
    home_url: str | None = Field(
        default=None,
        description="Home, from the button of an email about several tasks.",
    )
    queued_at: datetime | None = Field(
        default=None,
        description="When the email was queued: its sent events' time, so a "
        "redelivery the next day is still the same event.",
    )


NotificationData = Union[
    BriefingData,
    AlertData,
    VerdictData,
    OpsData,
    SubscriptionWelcomeData,
    PaymentFailedData,
    PaymentFinalNoticeData,
    SubscriptionCancelledData,
    SubscriptionResumedData,
    SubscriptionEndedData,
    TrialUpdateData,
    TaskUpdateData,
]

_DATA_TYPES: dict[NotificationType, type[BaseNotificationData]] = {
    NotificationType.BRIEFING: BriefingData,
    NotificationType.ALERT: AlertData,
    NotificationType.VERDICT: VerdictData,
    NotificationType.OPS: OpsData,
    NotificationType.SUBSCRIPTION_WELCOME: SubscriptionWelcomeData,
    NotificationType.PAYMENT_FAILED: PaymentFailedData,
    NotificationType.PAYMENT_FINAL_NOTICE: PaymentFinalNoticeData,
    NotificationType.SUBSCRIPTION_CANCELLED: SubscriptionCancelledData,
    NotificationType.SUBSCRIPTION_RESUMED: SubscriptionResumedData,
    NotificationType.SUBSCRIPTION_ENDED: SubscriptionEndedData,
    NotificationType.TRIAL_UPDATE: TrialUpdateData,
    NotificationType.TASK_UPDATE: TaskUpdateData,
}

# Which Jinja template family renders each type. The billing messages all share
# `lifecycle`, branching internally on `kind`.
_TEMPLATES: dict[NotificationType, str] = {
    NotificationType.BRIEFING: "briefing",
    NotificationType.ALERT: "alert",
    NotificationType.VERDICT: "verdict",
    NotificationType.OPS: "ops",
    NotificationType.SUBSCRIPTION_WELCOME: "lifecycle",
    NotificationType.PAYMENT_FAILED: "lifecycle",
    NotificationType.PAYMENT_FINAL_NOTICE: "lifecycle",
    NotificationType.SUBSCRIPTION_CANCELLED: "lifecycle",
    NotificationType.SUBSCRIPTION_RESUMED: "lifecycle",
    NotificationType.SUBSCRIPTION_ENDED: "lifecycle",
    NotificationType.TRIAL_UPDATE: "trial",
    NotificationType.TASK_UPDATE: "task_update",
}

# The `kind` slot the lifecycle template branches on.
_LIFECYCLE_KINDS: dict[NotificationType, str] = {
    NotificationType.SUBSCRIPTION_WELCOME: "welcome",
    NotificationType.PAYMENT_FAILED: "payment_failed",
    NotificationType.PAYMENT_FINAL_NOTICE: "final_notice",
    NotificationType.SUBSCRIPTION_CANCELLED: "cancel_confirmed",
    NotificationType.SUBSCRIPTION_RESUMED: "cancel_reversed",
    NotificationType.SUBSCRIPTION_ENDED: "ended",
}


def get_notif_data_type(
    notification_type: NotificationType,
) -> type[BaseNotificationData]:
    return _DATA_TYPES[notification_type]


def get_template_family(notification_type: NotificationType) -> str:
    return _TEMPLATES[notification_type]


def get_lifecycle_kind(notification_type: NotificationType) -> str | None:
    """The `kind` the shared lifecycle template branches on, or None for the
    four product-notification families, which have a template each."""
    return _LIFECYCLE_KINDS.get(notification_type)


class DeliveryStream(Enum):
    """Which sender identity and reputation the message goes out on. Marketing
    mail (the onboarding tour, the monthly changelog) is not here: it is sent
    from MailerLite, and the backend only manages who is in its audience."""

    BILLING = "billing"
    PRODUCT = "product"
    OPS = "ops"


_STREAMS: dict[NotificationType, DeliveryStream] = {
    NotificationType.BRIEFING: DeliveryStream.PRODUCT,
    NotificationType.ALERT: DeliveryStream.PRODUCT,
    NotificationType.VERDICT: DeliveryStream.PRODUCT,
    NotificationType.OPS: DeliveryStream.OPS,
    NotificationType.SUBSCRIPTION_WELCOME: DeliveryStream.BILLING,
    NotificationType.PAYMENT_FAILED: DeliveryStream.BILLING,
    NotificationType.PAYMENT_FINAL_NOTICE: DeliveryStream.BILLING,
    NotificationType.SUBSCRIPTION_CANCELLED: DeliveryStream.BILLING,
    NotificationType.SUBSCRIPTION_RESUMED: DeliveryStream.BILLING,
    NotificationType.SUBSCRIPTION_ENDED: DeliveryStream.BILLING,
    NotificationType.TRIAL_UPDATE: DeliveryStream.BILLING,
    NotificationType.TASK_UPDATE: DeliveryStream.PRODUCT,
}


def get_delivery_stream(notification_type: NotificationType) -> DeliveryStream:
    return _STREAMS[notification_type]


# Product mail only. Billing is service mail that `wants_notification` always
# allows, so advertising an opt-out we do not honour would be a broken
# unsubscribe under Gmail/Yahoo bulk-sender rules.
def supports_list_unsubscribe(notification_type: NotificationType) -> bool:
    return get_delivery_stream(notification_type) is DeliveryStream.PRODUCT


class PassWorkKind(str, Enum):
    """Which scheduled pass produced a unit of per-user work."""

    BRIEFING = "briefing"
    ALERT_FLUSH = "alert_flush"
    WELCOME = "welcome"
    TASK_UPDATE = "task_update"


class PassWorkEvent(BaseModel):
    """One user's share of a scheduled pass.

    Carries the pass's own notion of "now" rather than letting the consumer
    read the clock: a message that waits in the queue must still be assembled
    for the period it was scheduled for, and the dedupe key has to be stable
    across a redelivery.
    """

    kind: PassWorkKind
    user_id: str
    scheduled_for: datetime
    # Only the identifier, never the payload: a checkout session that sat in
    # the queue is re-read from Stripe so the work acts on current state.
    # Empty for the scheduled kinds, which key off `user_id` alone.
    context: dict[str, str] = Field(default_factory=dict)


class BaseEventModel(BaseModel):
    type: NotificationType
    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))


class NotificationScope(BaseModel):
    organization_id: str | None = None
    team_id: str | None = None

    @model_validator(mode="after")
    def validate_team_scope(self) -> Self:
        if self.team_id is not None and self.organization_id is None:
            raise ValueError("Notification team scope requires an organization")
        return self


class NotificationEventModel(BaseEventModel, Generic[NotificationDataType_co]):
    id: str = Field(default_factory=lambda: str(uuid4()))
    data: NotificationDataType_co
    authorization_scopes: list[NotificationScope] = Field(default_factory=list)
    source_store_listing_version_id: str | None = None
    expected_store_listing_status: SubmissionStatus | None = None
    expected_store_listing_reviewed_at: datetime | None = None

    @field_validator("type", mode="before")
    @classmethod
    def uppercase_type(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v

    @model_validator(mode="after")
    def require_resource_authorization(self) -> Self:
        if (
            self.type
            in {
                NotificationType.ALERT,
                NotificationType.BRIEFING,
                NotificationType.VERDICT,
            }
            and not self.authorization_scopes
        ):
            raise ValueError(
                f"{self.type.value} notification requires authorization provenance"
            )
        if (
            self.type is NotificationType.VERDICT
            and self.source_store_listing_version_id is None
        ):
            raise ValueError("VERDICT notification requires its reviewed version")
        if (
            self.type is NotificationType.VERDICT
            and len(self.authorization_scopes) != 1
        ):
            raise ValueError("VERDICT notification requires one exact source scope")
        if self.type is NotificationType.VERDICT and (
            self.expected_store_listing_status is None
            or self.expected_store_listing_reviewed_at is None
        ):
            raise ValueError("VERDICT notification requires its exact review revision")
        return self


class NotificationResult(BaseModel):
    success: bool
    message: Optional[str] = None


class AudienceAction(Enum):
    """Membership changes the backend owns. The tour → changelog handoff is
    deliberately absent: MailerLite's automation owns that edge. Both edges of
    the trial group are the backend's."""

    ENROLL_TOUR = "enroll_tour"
    ADD_CHANGELOG = "add_changelog"
    REMOVE_CHANGELOG = "remove_changelog"
    ADD_TRIAL = "add_trial"
    REMOVE_TRIAL = "remove_trial"
    # No group change: only the subscriber's fields.
    UPDATE_FIELDS = "update_fields"
    # Nothing queues this: a signup stays out of MailerLite until it opens
    # checkout. It exists so an older queued or dead-lettered message still
    # parses, and only updates someone MailerLite already has (see
    # `mailerlite.record_signup`).
    SIGNUP = "signup"
    # Someone opened Stripe checkout: into the checkout openers group, with
    # the fields GTM segments them on (see `mailerlite.record_checkout_opened`).
    CHECKOUT_OPENED = "checkout_opened"
    # The account refused marketing: an existing subscriber is marked
    # unsubscribed, and nobody is created (see `mailerlite.unsubscribe`). The
    # only change queued for an opted-out account, since it is the refusal.
    UNSUBSCRIBE = "unsubscribe"
    # The onboarding answers. On cloud the paywall comes first, so they are
    # given after checkout opened: they fill in someone MailerLite already has
    # and never create anyone (see `mailerlite.record_onboarding_profile`).
    ONBOARDING_PROFILE = "onboarding_profile"
    # The subscription status and its dates, from the lifecycle snapshot
    # PostHog gets too. Only the fields that differ are written, into someone
    # MailerLite already has; nobody is created (see
    # `mailerlite.record_lifecycle`).
    LIFECYCLE_FIELDS = "lifecycle_fields"


class SubscriberField(str, Enum):
    """MailerLite field keys the backend writes: our custom fields, and
    MailerLite's built-in `country`. GTM segments on these, so a key is renamed
    only together with MailerLite."""

    STATUS = "subscription_status"
    SIGNUP = "signup_date"
    TRIAL_STARTED = "trial_started_date"
    SUBSCRIPTION_STARTED = "subscription_started_date"
    SUBSCRIPTION_CANCELED = "subscription_canceled_date"
    SUBSCRIPTION_ENDED = "subscription_ended_date"
    # The checkout opener's segmentation (see `audience_enrichment`).
    CHECKOUT_OPENED = "checkout_opened_date"
    EMAIL_TYPE = "email_type"
    SIGNIN_METHOD = "signin_method"
    # The role picked in onboarding, as labelled there, and what was typed
    # after picking Other (see `data/onboarding_role.py`).
    ROLE = "role"
    ROLE_OTHER = "role_other"
    # Built into MailerLite, so never created: the full English name.
    COUNTRY = "country"
    COUNTRY_CODE = "country_code"
    COUNTRY_SOURCE = "country_source"
    EXCLUDE_DE_AT = "exclude_de_at"


class SubscriptionStatus(str, Enum):
    """Exactly one of these is a subscriber's `subscription_status`: the same
    values, by the same rules, as the PostHog person property
    (`data/posthog_lifecycle.py`). Only a paying subscriber is `subscribed`.
    GTM segments on these, so a value changes only together with MailerLite."""

    SIGNED = "signed"
    IN_TRIAL = "in_trial"
    # The user canceled their trial.
    TRIAL_CANCELED = "trial_canceled"
    # The trial ended without a payment and without the user canceling it.
    TRIAL_EXPIRED = "trial_expired"
    SUBSCRIBED = "subscribed"
    SUBSCRIPTION_CANCELED = "subscription_canceled"
    # A payment failed and Stripe is retrying it; access is lost meanwhile.
    PAYMENT_FAILED = "payment_failed"
    SUBSCRIPTION_ENDED = "subscription_ended"


class AudienceEventModel(BaseModel):
    """A MailerLite audience change, queued rather than called inline so a
    MailerLite outage can never fail payment processing."""

    action: AudienceAction
    email: EmailStr
    user_id: str
    # Written with the group change, or alone for UPDATE_FIELDS and SIGNUP. A
    # date is YYYY-MM-DD; None clears the field, and a field left out is
    # untouched. CHECKOUT_OPENED's are merged with what MailerLite holds first.
    fields: dict[SubscriberField, str | None] = Field(default_factory=dict)


class NotificationPreference(BaseModel):
    """The volume knob from the Briefing footer, not a checkbox list. Billing
    and account messages are service mail and are not represented here — they
    are sent regardless of these settings."""

    user_id: str
    # Built from the stored address; EmailStr rejects reserved domains on read.
    email: str
    briefing_frequency: BriefingFrequency = BriefingFrequency.WEEKLY
    alerts_enabled: bool = True
    store_verdicts_enabled: bool = True
    daily_limit: int = 3

    @property
    def wants_briefing(self) -> bool:
        return self.briefing_frequency is not BriefingFrequency.OFF


class NotificationPreferenceDTO(BaseModel):
    # Not validated: the settings pages echo the stored address, which
    # EmailStr may reject (reserved domains), and the endpoint ignores it.
    email: str = Field(
        description="The account's address, as shown in the form. Ignored on "
        "update: an account's address changes only through the verified "
        "change-email flow."
    )
    briefing_frequency: BriefingFrequency
    alerts_enabled: bool
    store_verdicts_enabled: bool
    daily_limit: int = Field(
        default=3,
        description="Max product emails per day; 0 sends none. Account and "
        "billing messages are service mail and ignore it.",
    )
