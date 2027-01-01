"""Server-side product analytics: the activation events GTM reports on.

One vocabulary, emitted once per real user action from the backend choke
points (execution creation, executor completion, chat-turn persistence, the
scheduler, webhook delivery), so PostHog funnels and experiments count the
same things the ``analytics.*`` SQL views count from the primary tables.

Event vocabulary (PostHog event name -> SQL equivalent), named after the
product analytics plan:

- ``agent_run_started``   human-initiated agent run (manual UI, API key, copilot
                          tool).  AgentGraphExecution.triggerSource IN
                          ('manual', 'api', 'copilot'); an expert's workflow run
                          has ``expert_id`` set and ``kind: workflow_run``.
- ``chat_message_sent``   user turn in an Autopilot or expert chat
                          (``expert_id`` set).  ChatMessage role='user' on a
                          session with interactive origin.
- ``agent_run_finished``  terminal run outcome (``status``: completed | failed),
                          with ``via`` (the run's triggerSource) so failures can
                          be split by how they started. Includes subgraph and
                          automated runs; filter to human triggers when
                          comparing outcomes with run-start events. A top-level expert run is
                          ``expert_id`` set and ``is_subgraph_run`` false.
- ``schedule_created``    a schedule was registered (``target``: agent | autopilot |
                          expert).  ActivityEvent category SCHEDULE / schedule.created.
- ``schedule_fired``      a schedule produced work.  For agent/expert targets the run
                          row carries triggerSource='schedule' and triggerRef=schedule
                          id; for autopilot targets the session has origin='automation'.
- ``trigger_fired``       a webhook produced a run (triggerSource='webhook').
- ``expert_hired``        a user hired an expert from a template (sent from
                          ``experts_db.hire_expert``, so every surface counts, and
                          from ``team_expert_hiring.hire_for_team``).
- ``integration_connected`` a user connected a credential (OAuth or manual).
                          IntegrationCredential rows by createdByUserId.
- ``credential_oauth_started`` the backend issued an OAuth login URL.  With
                          ``integration_connected`` and the event below it gives
                          started / connected / failed per provider.
- ``credential_oauth_exchange_failed`` the OAuth callback returned an error, by
                          ``failure_class``.  No SQL equivalent: nothing is stored.

``agent_run_started`` is not the same as a "task": the ``analytics.*`` views
count a copilot-started run through the chat turn that asked for it, so a
task is ``agent_run_started`` with ``via`` other than ``copilot``, plus
every ``chat_message_sent``. Event names live in
``backend.util.posthog_events``; the full list and the task filter are in
``docs/engineering/tracking-plan.md``.

Every emitter is best-effort: tracking can never break the work it describes.
"""

import logging
import re
from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

from backend.data.experiments import list_assignments
from backend.data.onboarding_role import OnboardingRole
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

if TYPE_CHECKING:
    from posthog import Posthog

    from backend.data.execution import GraphExecutionEntry, GraphExecutionMeta
    from backend.data.model import GraphExecutionStats

logger = logging.getLogger(__name__)


ScheduleTarget = Literal["agent", "autopilot", "expert"]

# Where an OAuth callback failed. Dashboards and alerts group on these values,
# so renaming one breaks them.
OAuthExchangeFailureClass = Literal[
    "invalid_state",  # state token missing, expired or for another provider
    "provider_unavailable",  # no OAuth handler, or client id/secret not set
    "token_exchange",  # the provider rejected the code, or the exchange raised
    "credential_merge",  # the new token could not be stored on an existing one
]

_DETAIL_MAX_CHARS = 200
# The patterns below backtrack on long runs, and an error can embed a whole
# response body, so they only ever see this much of it.
_DETAIL_SCAN_MAX_CHARS = 2000
_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)[?#]\S*")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Long runs with a digit look like codes, tokens or ids; words and exception
# names do not.
_TOKEN_RE = re.compile(r"(?=[\w~+=-]*\d)[\w~+=-]{20,}")

# Triggers that mean "a person asked for this run now". Schedule and webhook
# runs are reported as schedule_fired / trigger_fired by their own emitters,
# and nested sub-graph runs are an implementation detail of the parent run.
HUMAN_RUN_TRIGGERS = frozenset({"manual", "api", "copilot"})


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def track(
    user_id: str | None,
    event: PostHogEvent,
    properties: dict[str, Any] | None = None,
    *,
    dedup_key: str | None = None,
    timestamp: datetime | None = None,
) -> None:
    """Send one event for *user_id*, dropping unset properties. Silently
    no-ops when analytics is off or there is no user."""
    posthog_client.capture(
        user_id,
        event,
        {k: v for k, v in (properties or {}).items() if v is not None},
        dedup_key=dedup_key,
        timestamp=timestamp,
    )


def track_agent_run_started(
    *,
    user_id: str,
    graph_id: str,
    graph_exec_id: str,
    trigger: str | None,
    trigger_ref: str | None = None,
    expert_id: str | None = None,
    preset_id: str | None = None,
    is_dry_run: bool = False,
) -> None:
    trigger_value = _enum_value(trigger)
    if is_dry_run or trigger_value not in HUMAN_RUN_TRIGGERS:
        return
    properties = {
        "graph_id": graph_id,
        "graph_exec_id": graph_exec_id,
        "via": trigger_value,
        "via_ref": trigger_ref,
        "expert_id": expert_id,
        "preset_id": preset_id,
    }
    if expert_id:
        properties["kind"] = "workflow_run"
    track(user_id, PostHogEvent.AGENT_RUN_STARTED, properties)


def track_agent_run_finished(
    *,
    user_id: str,
    graph_id: str,
    graph_exec_id: str,
    status: Any,
    trigger: str | None,
    expert_id: str | None = None,
    failure_reason: Any = None,
    cost_cents: int | None = None,
    duration_seconds: float | None = None,
    is_dry_run: bool = False,
    is_subgraph_run: bool = False,
) -> None:
    if is_dry_run:
        return
    status_value = _enum_value(status)
    if status_value not in ("COMPLETED", "FAILED"):
        return
    # Keyed on the run alone: the event fires before the terminal status is
    # persisted, so a failed persist requeues and finishes the run again,
    # possibly with another status. COMPLETED/FAILED are absorbing, so one
    # run never legitimately finishes twice.
    track(
        user_id,
        PostHogEvent.AGENT_RUN_FINISHED,
        {
            "status": status_value.lower(),
            "graph_id": graph_id,
            "graph_exec_id": graph_exec_id,
            "via": _enum_value(trigger),
            "expert_id": expert_id,
            "failure_reason": _enum_value(failure_reason),
            "cost_cents": cost_cents,
            "duration_seconds": duration_seconds,
            "is_subgraph_run": is_subgraph_run,
        },
        dedup_key=graph_exec_id,
    )


def handle_run_finished(
    graph_exec: "GraphExecutionEntry",
    exec_meta: "GraphExecutionMeta",
    exec_stats: "GraphExecutionStats",
) -> None:
    """Executor completion hook. Mirrors activity_events.handle_run_completed."""
    try:
        track_agent_run_finished(
            user_id=graph_exec.user_id,
            graph_id=graph_exec.graph_id,
            graph_exec_id=graph_exec.graph_exec_id,
            status=exec_meta.status,
            trigger=exec_meta.trigger_source,
            expert_id=exec_meta.expert_id,
            failure_reason=exec_stats.failure_reason,
            cost_cents=exec_stats.cost,
            duration_seconds=exec_stats.walltime,
            is_dry_run=exec_stats.is_dry_run,
            is_subgraph_run=(
                graph_exec.execution_context.parent_execution_id is not None
            ),
        )
    except Exception:
        logger.warning(
            "Failed to track run outcome for %s",
            graph_exec.graph_exec_id,
            exc_info=True,
        )


def track_chat_turn(
    *,
    user_id: str | None,
    session_id: str,
    expert_id: str | None = None,
    origin: str | None = None,
    source_platform: str | None = None,
    message_length: int | None = None,
    surface: str | None = None,
) -> None:
    """A person sent a chat message. Model-authored turns are not activation.

    ``origin`` is the channel (``web``, or the bot platform the message came
    from); the session's own origin only filters out automation turns.
    ``surface`` names a chat that is not ordinary chat, such as the
    onboarding interview; unset, the event carries no ``surface``.
    """
    if origin == "automation":
        return
    track(
        user_id,
        PostHogEvent.CHAT_MESSAGE_SENT,
        {
            "chat_session_id": session_id,
            "expert_id": expert_id,
            "origin": source_platform or "web",
            "kind": "chat_turn",
            "message_length": message_length,
            "surface": surface,
        },
    )


def schedule_target(*, expert_id: str | None, is_copilot_turn: bool) -> ScheduleTarget:
    if expert_id:
        return "expert"
    return "autopilot" if is_copilot_turn else "agent"


def track_schedule_created(
    *,
    user_id: str,
    schedule_id: str,
    target: ScheduleTarget,
    expert_id: str | None = None,
    cron: str | None = None,
    run_at: datetime | None = None,
    graph_id: str | None = None,
    session_id: str | None = None,
) -> None:
    track(
        user_id,
        PostHogEvent.SCHEDULE_CREATED,
        {
            "schedule_id": schedule_id,
            "target": target,
            "expert_id": expert_id,
            "cron": cron,
            "is_recurring": cron is not None,
            "run_at": run_at.isoformat() if run_at else None,
            "graph_id": graph_id,
            "chat_session_id": session_id,
        },
    )


def track_schedule_fired(
    *,
    user_id: str,
    schedule_id: str | None,
    target: ScheduleTarget,
    expert_id: str | None = None,
    graph_id: str | None = None,
    graph_exec_id: str | None = None,
    session_id: str | None = None,
) -> None:
    track(
        user_id,
        PostHogEvent.SCHEDULE_FIRED,
        {
            "schedule_id": schedule_id,
            "target": target,
            "expert_id": expert_id,
            "graph_id": graph_id,
            "graph_exec_id": graph_exec_id,
            "chat_session_id": session_id,
        },
    )


def track_trigger_fired(
    *,
    user_id: str,
    webhook_id: str,
    graph_id: str,
    graph_exec_id: str,
    expert_id: str | None = None,
    preset_id: str | None = None,
) -> None:
    track(
        user_id,
        PostHogEvent.TRIGGER_FIRED,
        {
            "webhook_id": webhook_id,
            "graph_id": graph_id,
            "graph_exec_id": graph_exec_id,
            "expert_id": expert_id,
            "preset_id": preset_id,
            "target": "expert" if expert_id else "agent",
        },
    )


def track_integration_connected(
    *,
    user_id: str,
    provider: str,
    credential_type: str,
    method: Literal["oauth", "manual", "device_code", "sign_in"],
    surface: Literal["api"] | None = None,
    mcp_server_url: str | None = None,
) -> None:
    track(
        user_id,
        PostHogEvent.INTEGRATION_CONNECTED,
        {
            "provider": _enum_value(provider),
            "credential_type": _enum_value(credential_type),
            "method": method,
            "surface": surface,
            "mcp_server_host": _host_name(mcp_server_url),
        },
    )


def _host_name(url: str | None) -> str | None:
    """The URL's host name alone, or None. Never the URL itself, which can
    carry credentials."""
    if not url:
        return None
    try:
        return urlparse(url).hostname
    except ValueError:
        return None


CheckoutKind = Literal["subscription", "top_up", "trial"]


def track_signup_completed(
    *, user_id: str, signup_method: str | None, marketing_consent: bool | None = None
) -> None:
    """A new account's sign-up, reported once (``User.signupReported``):
    by ``POST /api/auth/user`` for an account that owes the report, or by the
    call that set up an account from before the mark. ``signup_method`` is
    the auth provider.

    ``marketing_consent``, the signup browser's Cookiebot marketing answer,
    rides on the event itself, so the Meta Ads destination reads it from this
    event whatever order PostHog processes events in."""
    track(
        user_id,
        PostHogEvent.SIGNUP_COMPLETED,
        {
            "signup_method": signup_method,
            **marketing_consent_properties(marketing_consent),
        },
    )


def set_marketing_consent(*, user_id: str, value: bool) -> bool:
    """The account's Cookiebot marketing answer as the ``marketing_consent``
    person property the Meta Ads destination filters on. False when it wasn't
    queued."""
    return posthog_client.capture(
        user_id,
        PostHogEvent.SET_PERSON_PROPERTIES,
        marketing_consent_properties(value),
    )


def marketing_consent_properties(value: bool | None) -> dict[str, Any]:
    """The ``$set`` that puts the account's marketing answer on the person, for
    any event; nothing while the account has none."""
    return {} if value is None else {"$set": {"marketing_consent": value}}


def track_onboarding_completed(*, user_id: str) -> None:
    track(user_id, PostHogEvent.ONBOARDING_COMPLETED)


def set_onboarding_role(
    *,
    user_id: str,
    role: OnboardingRole,
    keep_existing: bool = False,
    client: "Posthog | None" = None,
) -> bool:
    """The role picked in onboarding as person properties, so funnels and
    retention can be split by it. Other's text is cleared for any other pick.
    `keep_existing` and `client` are for the backfill: a role PostHog already
    holds is the newer pick, so it is left alone, and the run sends on a client
    of its own (`posthog_client.send_each`). False when it wasn't queued."""
    person = {"onboarding_role": role.label, "onboarding_role_other": role.other}
    return posthog_client.capture(
        user_id,
        PostHogEvent.SET_PERSON_PROPERTIES,
        {"$set_once" if keep_existing else "$set": person},
        client=client,
    )


def set_onboarding_reply_step(*, user_id: str, step: str) -> bool:
    """Which reply step the onboarding wizard showed the person, ``interview``
    or ``brain_dump``, as a person property, so the two can be compared from
    the server where consent-gated browser events do not reach. False when it
    wasn't queued."""
    return posthog_client.capture(
        user_id,
        PostHogEvent.SET_PERSON_PROPERTIES,
        {"$set": {"onboarding_reply_step": step}},
    )


async def track_checkout_started(
    *,
    user_id: str,
    checkout_kind: CheckoutKind,
    surface: str | None = None,
    subscription_tier: str | None = None,
    billing_cycle: str | None = None,
) -> None:
    """A Stripe Checkout session was created and the user is sent to it.

    Carries the user's recorded experiment arms as ``$feature/<key>``, the
    property PostHog experiments read, so the pricing test can use this
    server-side event as a goal just like the browser's own events.
    """
    try:
        arms = await _experiment_arm_properties(user_id)
    except Exception:
        logger.warning("Failed to read experiment arms for user %s", user_id)
        arms = {}
    track(
        user_id,
        PostHogEvent.CHECKOUT_STARTED,
        {
            **arms,
            "checkout_kind": checkout_kind,
            "surface": surface,
            "subscription_tier": _enum_value(subscription_tier),
            "billing_cycle": billing_cycle,
        },
    )


async def _experiment_arm_properties(user_id: str) -> dict[str, str]:
    return {
        f"$feature/{assignment.experiment_key}": assignment.variant
        for assignment in await list_assignments(user_id)
    }


def track_subscription_ended(
    *,
    user_id: str,
    subscription_tier: str | None,
    billing_cycle: str | None,
    reason: str | None,
) -> None:
    track(
        user_id,
        PostHogEvent.SUBSCRIPTION_ENDED,
        {
            "subscription_tier": subscription_tier,
            "billing_cycle": billing_cycle,
            "reason": reason,
        },
    )


def track_listing_added_to_library(
    *,
    user_id: str,
    store_listing_version_id: str,
    graph_id: str,
    library_agent_id: str,
) -> None:
    """Deduplicated on the library entry: two concurrent adds of the same
    listing both reach here, the loser having restored the winner's row."""
    track(
        user_id,
        PostHogEvent.LISTING_ADDED_TO_LIBRARY,
        {
            "store_listing_version_id": store_listing_version_id,
            "graph_id": graph_id,
            "library_agent_id": library_agent_id,
        },
        dedup_key=library_agent_id,
    )


def track_listing_downloaded(
    *,
    user_id: str | None,
    store_listing_version_id: str,
    graph_id: str,
) -> None:
    """A signed-out download has no user, so ``track`` drops it."""
    track(
        user_id,
        PostHogEvent.LISTING_DOWNLOADED,
        {"store_listing_version_id": store_listing_version_id, "graph_id": graph_id},
    )


def track_credential_oauth_started(*, user_id: str, provider: str) -> None:
    track(
        user_id,
        PostHogEvent.CREDENTIAL_OAUTH_STARTED,
        {"provider": _enum_value(provider)},
    )


def track_credential_oauth_exchange_failed(
    *,
    user_id: str,
    provider: str,
    failure_class: OAuthExchangeFailureClass,
    status_code: int | None,
    detail: str,
    redact: Iterable[str] = (),
) -> None:
    track(
        user_id,
        PostHogEvent.CREDENTIAL_OAUTH_EXCHANGE_FAILED,
        {
            "provider": _enum_value(provider),
            "failure_class": failure_class,
            "status_code": status_code,
            "detail": safe_error_detail(detail, redact),
        },
    )


def safe_error_detail(detail: str, redact: Iterable[str] = ()) -> str:
    """An error message fit for analytics: no known secrets, query strings,
    emails or token-like strings, and at most ``_DETAIL_MAX_CHARS`` long."""
    for secret in redact:
        if secret:
            detail = detail.replace(secret, "[redacted]")
    detail = " ".join(detail.split())
    if len(detail) > _DETAIL_SCAN_MAX_CHARS:
        # Drop the word cut in half: a partial token or email would no longer
        # match the patterns below.
        detail = detail[:_DETAIL_SCAN_MAX_CHARS].rsplit(" ", 1)[0]
    detail = _URL_QUERY_RE.sub(r"\1?[redacted]", detail)
    detail = _EMAIL_RE.sub("[email]", detail)
    detail = _TOKEN_RE.sub("[redacted]", detail)
    return detail[:_DETAIL_MAX_CHARS]
