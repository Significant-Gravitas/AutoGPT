import functools
import ipaddress
import json
import logging
import os
import re
from enum import Enum
from typing import Any, Dict, Generic, List, Literal, Self, Set, Tuple, Type, TypeVar
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from backend.util.data import get_data_path
from backend.util.text_limits import MAX_URL_LENGTH
from backend.util.trusted_proxies import parse_trusted_proxies

logger = logging.getLogger(__name__)


@functools.cache
def _warn_single_bucket() -> None:
    logger.warning(
        "Private user data and public media share the legacy "
        "MEDIA_GCS_BUCKET_NAME bucket. Configure PRIVATE_USER_DATA_BUCKET and "
        "PUBLIC_SITE_MEDIA_BUCKET to keep user data out of the public bucket."
    )


T = TypeVar("T", bound=BaseSettings)

_SERVICE_NAME = "MainProcess"

# The Postmark REST API, the same root postmarker defaults to.
POSTMARK_DEFAULT_API_URL = "https://api.postmarkapp.com/"
# A POSTMARK_API_URL as written: a host of letters, digits, ".", "-" and "_"
# (a compose service name, such as the journeys stack's scripted_model) or a
# bracketed IPv6 address, an optional port and an optional "/". ASCII only:
# without re.ASCII, IGNORECASE lets the long s (U+017F) and the Kelvin sign
# (U+212A) match [a-z].
_POSTMARK_ROOT = re.compile(
    r"(?P<scheme>https?)://(?P<host>[a-z0-9._-]+|\[[0-9a-f:.]+\])"
    r"(?::(?P<port>[0-9]{1,5}))?/?",
    re.ASCII | re.IGNORECASE,
)


def _is_plain_host(host: str) -> bool:
    """A host name whose every label starts with a letter or digit, or a
    bracketed IPv6 address."""
    if host.startswith("["):
        try:
            ipaddress.IPv6Address(host[1:-1])
        except ValueError:
            return False
        return True
    return all(label[:1].isalnum() for label in host.removesuffix(".").split("."))


def _may_use_plain_http(host: str) -> bool:
    """Loopback, or a single-label name such as a compose service: plain http
    to either stays on this machine or its private network. Anywhere else the
    server token and every reset link would cross the network in the clear.
    A single label of digits, or one starting `0x`, is not a name: the
    resolver reads it as an IPv4 address written as one number
    (`134744072` and `0x08080808` are both 8.8.8.8)."""
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        label = host.removesuffix(".")
        is_number = label.isdigit() or label.startswith("0x")
        return "." not in label and not is_number


def _is_port(port: str | None) -> bool:
    return port is None or 0 < int(port) <= 65535


_DEFAULT_PORTS = {"http": ":80", "https": ":443"}
_HOST_AND_PORT = re.compile(r"(?P<name>.*?)(?P<port>:\d*)?")
_MUSE_CHALLENGE_TOKEN = re.compile(r"[A-Za-z0-9._~-]{8,200}")
_HOST_LABEL = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?")
# A top-level domain starts with a letter, so 127.1 or 127.0.0.0x1, which a
# browser reads as an address, can't pass for a name.
_TOP_LEVEL_LABEL = re.compile(r"[a-z][a-z0-9-]*")
_EXACT_URL_PATH = re.compile(r"/[A-Za-z0-9._~/-]*")


def exact_https_url_problem(url: str) -> str | None:
    """Why `url` can't be a URL that others are compared with for plain
    equality, or None. It must read `https://<host><path>` exactly as rebuilt
    from its parts: a lowercase DNS name, not an address, and a plain path
    below the root with no dot or empty segments, so no port, user, query,
    fragment, percent-escape or space, as client IDs and redirect URIs must
    be."""
    if len(url) > MAX_URL_LENGTH:
        return f"is longer than {MAX_URL_LENGTH} characters"
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return "isn't a URL"
    labels = host.split(".")
    segments = parts.path.split("/")
    if (
        url != f"https://{host}{parts.path}"
        or not _EXACT_URL_PATH.fullmatch(parts.path)
        or parts.path == "/"
        or "." in segments
        or ".." in segments
        or "" in segments[1:-1]
        or len(labels) < 2
        or len(host) > 253
        or not all(_HOST_LABEL.fullmatch(label) for label in labels)
        or not _TOP_LEVEL_LABEL.fullmatch(labels[-1])
    ):
        return (
            "must be https://, a lowercase host name and a plain path below "
            "the root, as clients send it"
        )
    return None


def host_authority(host: str) -> str:
    """A Host header's host and port as compared: lowercase, without a
    trailing dot on the name, and without port 80 or 443. A client may send
    a default port or leave it out, and behind a proxy the header doesn't
    say which scheme it came in on."""
    host = host.lower()
    match = _HOST_AND_PORT.fullmatch(host)
    if match is None:
        return host
    port = match["port"] or ""
    return match["name"].rstrip(".") + (
        "" if port in ("", ":", ":80", ":443") else port
    )


def url_authority(url: str) -> str:
    """The host and port a request to `url` names, as `host_authority` puts
    them."""
    return host_authority(urlsplit(url).netloc.rpartition("@")[2])


def get_service_name():
    return _SERVICE_NAME


def set_service_name(name: str):
    global _SERVICE_NAME
    _SERVICE_NAME = name


class AppEnvironment(str, Enum):
    LOCAL = "local"
    DEVELOPMENT = "dev"
    PRODUCTION = "prod"


class BehaveAs(str, Enum):
    LOCAL = "local"
    CLOUD = "cloud"


class UserNotificationsAudience(str, Enum):
    """Who product mail (Briefings, Alerts, Verdicts) may reach."""

    SUBSCRIBERS = "subscribers"
    EVERYONE = "everyone"


class FlagDefinitionCacheBackend(str, Enum):
    """Where PostHog flag definitions are shared between processes.

    PostHog bills one definitions fetch as ten flag requests, so a poller in
    every process makes the bill scale with replica count. ``REDIS`` elects one
    refresher and serves every other process from its copy.
    """

    REDIS = "redis"
    MEMORY = "memory"
    NONE = "none"


class UpdateTrackingModel(BaseModel, Generic[T]):
    _updated_fields: Set[str] = PrivateAttr(default_factory=set)

    def __setattr__(self, name: str, value) -> None:
        if name in UpdateTrackingModel.model_fields:
            self._updated_fields.add(name)
        super().__setattr__(name, value)

    def clear_updates(self) -> None:
        self._updated_fields.clear()

    def get_updates(self) -> Dict[str, Any]:
        return {field: getattr(self, field) for field in self._updated_fields}

    @property
    def updated_fields(self):
        return self._updated_fields


def _is_ip_address(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


class Config(UpdateTrackingModel["Config"], BaseSettings):
    """Config for the server."""

    # Documented in docs/platform/rate-limits.md: update it with any change here.
    num_graph_workers: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum number of workers to use for graph execution.",
    )

    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_graph_workers_per_user: int = Field(
        default=5,
        ge=1,
        le=1000,
        description=(
            "How many of an executor's graph workers one user's runs may hold "
            "at once; kept below `num_graph_workers` when that is 2 or more, "
            "and 1 when it is 1. Sub-workflow runs may hold one more per level "
            "of nesting, up to 4 more, so a run waiting on a sub-workflow never "
            "keeps it from starting; keep this at most `num_graph_workers` "
            "minus 5 for one user's runs never to hold every worker."
        ),
    )

    requeue_by_republishing: bool = Field(
        default=True,
        description="Send rate-limited messages to back of queue by republishing instead of front requeue to prevent blocking other users.",
    )

    # Documented in docs/platform/rate-limits.md: update it with any change here.
    graph_run_requeue_delay_seconds: int = Field(
        default=30,
        ge=1,
        le=3600,
        description=(
            "How long a run refused for want of a worker waits in the delay "
            "queue before it is offered to an executor again."
        ),
    )

    # FastAPI Thread Pool Configuration
    # IMPORTANT: FastAPI automatically offloads ALL sync functions to a thread pool:
    # - Sync endpoint functions (def instead of async def)
    # - Sync dependency functions (def instead of async def)
    # - Manually called run_in_threadpool() operations
    # Default thread pool size is only 40, which becomes a bottleneck under high concurrency
    fastapi_thread_pool_size: int = Field(
        default=60,
        ge=40,
        le=500,
        description="Thread pool size for FastAPI sync operations. All sync endpoints and dependencies automatically use this pool. Higher values support more concurrent sync operations but use more memory.",
    )
    ollama_host: str = Field(
        default="localhost:11434",
        description="Default Ollama host; exempted from SSRF checks.",
    )
    codex_temp_root: str = Field(
        default="",
        description="Optional tmpfs root for isolated Codex runtime homes.",
    )
    codex_max_active_processes: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Maximum Codex App Server children per backend process.",
    )
    codex_capacity_timeout_seconds: int = Field(
        default=10,
        ge=1,
        le=120,
        description="Maximum wait for a free Codex App Server process slot.",
    )
    codex_startup_timeout_seconds: int = Field(
        default=30,
        ge=5,
        le=300,
        description="Hard timeout for starting and initializing Codex App Server.",
    )
    codex_control_timeout_seconds: int = Field(
        default=60,
        ge=5,
        le=300,
        description="Hard timeout for Codex account and credential operations.",
    )
    codex_auth_checkpoint_interval_seconds: float = Field(
        default=0.25,
        ge=0.05,
        le=5,
        description="Interval for checkpointing Codex-managed credential rotation.",
    )
    codex_invocation_timeout_seconds: int = Field(
        default=180,
        ge=10,
        le=3600,
        description="Hard timeout for one native Codex invocation.",
    )
    codex_copilot_turn_timeout_seconds: int = Field(
        default=21600,
        ge=60,
        le=21600,
        description="Hard timeout for one native Codex expert turn.",
    )
    codex_copilot_tool_timeout_seconds: int = Field(
        default=900,
        ge=10,
        le=3600,
        description="Maximum wait for one dynamic tool callback during an expert turn.",
    )
    codex_login_timeout_seconds: int = Field(
        default=900,
        ge=60,
        le=3600,
        description="Lifetime of one ChatGPT device-code login attempt.",
    )
    pyro_host: str = Field(
        default="localhost",
        description="The default hostname of the Pyro server.",
    )
    pyro_client_comm_timeout: float = Field(
        default=15,
        description="The default timeout in seconds, for Pyro client connections.",
    )
    pyro_client_comm_retry: int = Field(
        default=100,
        description="How many times creating a service client is tried. A "
        "call's retries are bounded by its deadline "
        "(rpc_call_deadline_seconds), not by this.",
    )
    rpc_call_deadline_seconds: int = Field(
        default=300,
        ge=1,
        description="How long a retrying service client sends a call again, "
        "in all, from its first attempt. A stack without some service sets it "
        "short, so a call to that service fails fast.",
    )
    pyro_client_max_wait: float = Field(
        default=30.0,
        description="The maximum wait time in seconds for Pyro client retries.",
    )
    rpc_client_call_timeout: int = Field(
        default=300,
        description="The default timeout in seconds, for RPC client calls.",
    )
    llm_request_timeout_seconds: int = Field(
        default=600,
        ge=30,
        # Literal rather than an import of DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS
        # (1800): util must not import blocks. test_llm.py asserts this bound
        # stays under that cap, whatever it is set to.
        le=1500,
        description=(
            "Wall-clock cap on a single LLM provider request, covering the whole "
            "generation (the block path is non-streaming). An LLM block's retries "
            "share it, each getting what is left. Raising it lengthens how "
            "long a stalled provider holds one of `num_graph_workers` slots. "
            "AgentExecutor and expert blocks opt out of the per-node cap, so for those "
            "this is the only per-call wall-clock bound."
        ),
    )
    enable_subscription_credit_grant: bool = Field(
        default=False,
        description=(
            "If True, every paid Stripe subscription invoice grants AutoGPT"
            " credits equal to invoice.amount_paid. OFF by default — there is"
            " no product mandate for '$ paid == $ in credits', and prorated"
            " upgrade invoices each produce a separate grant (distinct"
            " invoice ids slip past the per-invoice idempotency key). Flip on"
            " per environment intentionally if/when product wants that UX."
        ),
    )
    enable_credit: bool = Field(
        default=False,
        description="If user credit system is enabled or not",
    )
    enable_platform_payment: bool = Field(
        default=False,
        description="Whether the platform is paid for: an account without a plan "
        "is paywalled and the billing pages offer plans. Off for self-hosted "
        "installs; the hosted platform sets it.",
    )
    org_plan_grace_days: int = Field(
        default=0,
        ge=0,
        le=365,
        description="Days a team organization keeps full access after its "
        "plan's end date, under a banner saying until when. 0 makes it "
        "read-only at the end date.",
    )
    mobile_min_app_version: str = Field(
        default="",
        description="Oldest mobile app version (MAJOR.MINOR.PATCH) still allowed "
        "in; an older app asks to be updated. Empty means no minimum.",
    )
    apns_topic: str = Field(
        default="co.agpt.autogpt.app",
        description="Bundle ID of the iPhone app that Live Activity pushes go to",
    )
    apns_use_sandbox: bool = Field(
        default=False,
        description="Send Live Activity pushes to APNs' sandbox, which only "
        "development builds of the iPhone app listen to",
    )
    refund_credit_tolerance_threshold: int = Field(
        default=500,
        description="Maximum number of credits above the balance to be auto-approved.",
    )
    low_balance_threshold: int = Field(
        default=500,
        description="Credit threshold for low balance notifications (100 = $1, default 500 = $5)",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    expert_weekly_credit_budget_default: int = Field(
        default=500,
        ge=0,
        description="Default weekly credit budget per hired expert when the expert has no explicit budget (100 = $1). 0 disables the guardrail.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    expert_spend_approval_threshold_default: int = Field(
        default=250,
        ge=0,
        description="Credits an expert may spend per window on her own; at this amount new work waits for the user's approval (100 = $1). 0 disables the check.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    expert_spend_approval_window: Literal["week", "day"] = Field(
        default="week",
        description="Accounting window for the spend-approval threshold: the ISO week the weekly budget also uses, or the UTC day.",
    )
    refund_notification_email: str = Field(
        default="refund@agpt.co",
        description="Email address to send refund notifications to.",
    )
    refund_request_time_key_format: str = Field(
        default="%Y-%W",  # This will allow for weekly refunds per user.
        description="Time key format for refund requests.",
    )
    execution_cost_count_threshold: int = Field(
        default=100,
        description="Number of executions after which the cost is calculated.",
    )
    execution_cost_per_threshold: int = Field(
        default=1,
        description="Cost per execution in cents after each threshold.",
    )
    execution_counter_expiration_time: int = Field(
        default=60 * 60 * 24,
        description="Time in seconds after which the execution counter is reset.",
    )
    execution_late_notification_threshold_secs: int = Field(
        default=5 * 60,
        description="Time in seconds after which the execution stuck on QUEUED status is considered late.",
    )
    cluster_lock_timeout: int = Field(
        default=300,
        description="Cluster lock timeout in seconds for graph execution coordination.",
    )
    execution_late_notification_checkrange_secs: int = Field(
        default=60 * 60,
        description="Time in seconds for how far back to check for the late executions.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_concurrent_graph_executions_per_user: int = Field(
        default=25,
        ge=1,
        le=1000,
        description="Maximum number of concurrent graph executions allowed per user per graph.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_inflight_copilot_turns_per_user: int = Field(
        default=15,
        ge=1,
        le=1000,
        description=(
            "Hard cap on in-flight (running + queued) expert "
            "chat turns per user. Once running >= "
            "``max_running_copilot_turns_per_user`` and the queue brings the "
            "total to this number, ``POST /chat/stream`` returns 429. "
            "Reached from the chat HTTP route, the AutoPilotBlock, and "
            "run_sub_session — all funnel through schedule_chat_turn / "
            "schedule_turn and share this cap."
        ),
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_running_copilot_turns_per_user: int = Field(
        default=5,
        ge=1,
        le=1000,
        description=(
            "Soft cap on concurrently *running* expert chat "
            "turns per user. Tasks submitted while the user is at this cap "
            "are queued in ``CopilotTaskQueue`` (FIFO) up to "
            "``max_inflight_copilot_turns_per_user`` total in-flight. "
            "Must be <= the in-flight cap; default 5 keeps shared-infra "
            "concurrency predictable while letting users batch-submit. "
            "Turns another session started (sub-sessions, delegations, "
            "handoffs) are admitted only below this cap minus one, so one "
            "slot is always left for the user's own message."
        ),
    )

    block_error_rate_threshold: float = Field(
        default=0.5,
        description="Error rate threshold (0.0-1.0) for triggering block error alerts.",
    )
    block_error_rate_check_interval_secs: int = Field(
        default=24 * 60 * 60,  # 24 hours
        description="Interval in seconds between block error rate checks.",
    )
    block_error_include_top_blocks: int = Field(
        default=3,
        description="Number of top blocks with most errors to show when no blocks exceed threshold (0 to disable).",
    )

    # Account erasure (SECRT-2854): erases accounts closed from Settings
    account_erasure_sweep_enabled: bool = Field(
        default=False,
        description=(
            "Run the job that erases closed accounts (every AccountDeletionRequest "
            "past its 14 days and not completed yet). Off by default. It runs in "
            "the database manager, which then needs the bucket, FalkorDB, PostHog "
            "personal key, MailerLite and Stripe settings and BAN_RECORD_HASH_KEY "
            "(docs/engineering/account-deletion.md)."
        ),
    )
    account_erasure_sweep_interval_secs: int = Field(
        default=60 * 60,
        ge=5 * 60,
        description="Interval in seconds between account erasure sweeps.",
    )
    copilot_session_file_sweep: Literal["off", "dry_run", "on"] = Field(
        default="off",
        description=(
            "The daily job that deletes Otto session files (workspaces/cli-"
            "sessions/ in the private bucket) whose chat no longer exists: off, "
            "dry_run (log counts only) or on. Only where no other database's "
            "chats are stored in that bucket: their files would look like a "
            "deleted chat's. Never runs in a pr-<n> preview "
            "(docs/engineering/account-deletion.md)."
        ),
    )
    account_erasure_stall_check_interval_secs: int = Field(
        default=60 * 60,
        ge=60,
        description=(
            "Interval in seconds between checks for account erasures that "
            "started and did not finish. Runs whether or not the erasure job is "
            "on, since the erase-account CLI claims requests too."
        ),
    )
    account_erasure_stall_alert_secs: int = Field(
        default=3 * 60 * 60,
        ge=30 * 60,
        description=(
            "Age in seconds of an erasure's claim (startedAt) with no completedAt "
            "after which it pages: a failed step, a service left unset or a "
            "crashed run (docs/engineering/account-deletion.md)."
        ),
    )
    account_erasure_unused_services: List[str] = Field(
        default=[],
        description=(
            "Outside services this stack does not use, so the account erasure "
            "may skip their step: a JSON list of any of buckets, e2b, falkordb, "
            'posthog, mailerlite, stripe, e.g. \'["posthog", "mailerlite"]\'. '
            "A step skipped for a service not listed stops the erasure before "
            "the account's rows go, and the request stays open."
        ),
    )

    # Auth identity <-> platform User invariant monitoring
    auth_identity_orphan_sweep_enabled: bool = Field(
        default=False,
        description=(
            "Run the sweep that heals auth identities with no platform User row. "
            "Off by default: its first run backfills every such identity, and "
            "each heal counts as a sign-up in PostHog."
        ),
    )
    auth_identity_orphan_check_interval_secs: int = Field(
        default=15 * 60,
        ge=60,
        description=(
            "Interval in seconds between sweeps for auth identities that have no "
            "platform User row. Each sweep heals what it finds and alerts."
        ),
    )
    auth_identity_orphan_grace_secs: int = Field(
        default=5 * 60,
        ge=0,
        description=(
            "Age in seconds an auth identity must reach before it counts as "
            "orphaned, so a sign-up still in flight is not flagged or healed early."
        ),
    )
    auth_identity_orphan_check_limit: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum orphaned auth identities healed per sweep.",
    )

    # Daily report of API activity by accounts without an active plan
    no_plan_activity_report_enabled: bool = Field(
        default=True,
        description=(
            "Count each account's authenticated API requests per day, and post a "
            "daily system alert listing what accounts without an active plan did. "
            "Needs ENABLE_PLATFORM_PAYMENT: with payment off it does nothing."
        ),
    )
    no_plan_activity_min_requests: int = Field(
        default=500,
        ge=1,
        description=(
            "Requests in one UTC day, internal and external API together, at "
            "which an account without an active plan is reported."
        ),
    )
    no_plan_activity_min_accounts_per_ip: int = Field(
        default=3,
        ge=2,
        description=(
            "Accounts without an active plan that signed up or signed in from one "
            "IP address in one UTC day at which they are reported as a group."
        ),
    )

    # Execution Accuracy Monitoring
    execution_accuracy_check_interval_hours: int = Field(
        default=24,
        description="Interval in hours between execution accuracy alert checks.",
    )

    # Embeddings
    store_embedding_model: str = Field(
        default="text-embedding-3-small",
        description=(
            "Embedding model used by the unified content embeddings service. "
            "Overridable so deployments with a compatible backend (vLLM, "
            "LiteLLM proxy, Ollama with an embedding model pulled, Azure "
            "OpenAI, ...) can swap models without code changes. Model MUST "
            "emit 1536-dim vectors to match the hardcoded pgvector column."
        ),
    )
    store_embedding_base_url: str = Field(
        default="",
        description=(
            "OpenAI-compatible /v1 endpoint for the unified content embeddings "
            "service. Empty (default) keeps today's routing: the chat endpoint "
            "under CHAT_USE_LOCAL=true, otherwise OpenAI or OpenRouter. Set it "
            "to send embeddings to their own server on any transport, e.g. when "
            "the chat server cannot serve /v1/embeddings."
        ),
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    public_search_requests_per_minute: int = Field(
        default=30,
        ge=1,
        description="Store search requests one signed-out client may make per minute.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    public_search_user_requests_per_minute: int = Field(
        default=120,
        ge=1,
        description="Store search requests one signed-in account may make per minute.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    public_search_embeddings_per_minute: int = Field(
        default=1000,
        ge=0,
        description=(
            "New query embeddings store search may request per minute across all "
            "clients; past it, store search ranks by text match alone."
        ),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="allow",
    )

    websocket_server_host: str = Field(
        default="0.0.0.0",
        description="The host for the websocket server to run on",
    )

    websocket_server_port: int = Field(
        default=8001,
        description="The port for the websocket server to run on",
    )

    websocket_server_metrics_port: int = Field(
        default=8014,
        description="The port the websocket server serves its Prometheus metrics "
        "on when ENABLE_METRICS is set: never the public websocket port, so a "
        "client of the server can't read them.",
    )

    voice_relay_host: str = Field(
        default="0.0.0.0",
        description="The host the onboarding voice interview's relay "
        "(voice-relay) listens on",
    )

    voice_relay_port: int = Field(
        default=8015,
        description="The port the voice relay serves its call socket "
        "(/voice/call) and its probes (/healthz, /readyz) on",
    )

    voice_relay_metrics_port: int = Field(
        default=8016,
        description="The port the voice relay serves its Prometheus metrics on "
        "when ENABLE_METRICS is set: never the call port, so a caller can't read "
        "them.",
    )

    voice_relay_public_url: str = Field(
        default="ws://localhost:8015/voice",
        description="The voice relay's base URL as the browser reaches it, such "
        "as wss://<API host>/voice. The voice interview's start route hands the "
        "browser this URL plus /call. Blank turns voice interviews off.",
    )

    voice_relay_drain_max_s: float = Field(
        default=330.0,
        ge=0,
        description="On SIGTERM the voice relay refuses new calls and waits up to "
        "this long for live ones to finish, then ends what is left with reason "
        "server_restart. Keep it under the pod's termination grace period.",
    )

    voice_relay_max_calls: int = Field(
        default=40,
        ge=1,
        description="Live calls one voice relay process takes at once; past it a "
        "new call is refused with close code 1013.",
    )

    voice_interview_max_concurrent: int = Field(
        default=25,
        ge=0,
        description="Live onboarding voice interviews across the platform; past "
        "it the start route answers 503 with Retry-After and the voice relay "
        "refuses a call with 1013. Set it the same on rest and voice-relay, and "
        "track the Gemini Live tier's session limit.",
    )

    voice_interview_daily_budget_usd: float = Field(
        default=25.0,
        ge=0,
        description="What onboarding voice interviews may spend across the "
        "platform in one UTC day; past it the start route answers 503 until the "
        "day turns.",
    )

    voice_interview_user_budget_usd: float = Field(
        default=0.50,
        ge=0,
        description="What one account may spend on onboarding voice "
        "interviews in all, calls and their transcripts together. It does not "
        "come back with time: once too little is left for a call, the start "
        "route answers 429, and a live call ends when the account's total "
        "reaches it. Set it the same on rest and voice-relay.",
    )

    voice_interview_hourly_starts: int = Field(
        default=10,
        ge=1,
        description="Onboarding voice call starts one person may make in an "
        "hour, counted at the start route whether or not the call goes live; "
        "past it the route answers 429 with Retry-After. A call can take two "
        "starts.",
    )

    voice_interview_daily_starts: int = Field(
        default=30,
        ge=1,
        description="Onboarding voice call starts one person may make in a "
        "UTC day, counted as the hourly ones are.",
    )

    voice_interview_model: str = Field(
        default="gemini-3.8-live",
        description="The Gemini Live model the onboarding voice interview runs "
        "on. It must have a price in backend.voice_relay.config.PRICES.",
    )

    voice_interview_voice: str = Field(
        default="Puck",
        description="The Gemini Live voice Otto speaks with in the onboarding "
        "voice interview",
    )

    voice_interview_spool_dir: str = Field(
        default="/tmp/voice-spool",
        description="Where the voice relay spools a call's recording before it "
        "is uploaded",
    )

    livekit_url: str = Field(
        default="",
        description="The LiveKit Cloud project's wss:// URL, whose rooms carry "
        "the audio of every onboarding voice interview call",
    )

    voice_livekit_project_exclusive: bool = Field(
        default=False,
        description="Whether this deployment is the only one on its LiveKit "
        "project. When true, the voice relay's sweep adopts and closes call "
        "rooms its registry has no entry for once they are older than any "
        "call's room can live; leave it false on a project other deployments "
        "share, such as the previews'.",
    )

    execution_manager_port: int = Field(
        default=8002,
        description="The port for execution manager daemon to run on",
    )

    num_copilot_workers: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of concurrent CoPilot executor workers",
    )

    copilot_executor_port: int = Field(
        default=8008,
        description="The port for CoPilot executor daemon to run on",
    )

    execution_scheduler_port: int = Field(
        default=8003,
        description="The port for execution scheduler daemon to run on",
    )

    database_api_port: int = Field(
        default=8005,
        description="The port for database server API to run on",
    )

    swap_credential_service_port: int = Field(
        default=8012,
        description="The port for the swap proxy's service "
        "(backend.copilot.swap_service)",
    )

    agent_api_host: str = Field(
        default="0.0.0.0",
        description="The host for agent server API to run on",
    )

    agent_api_port: int = Field(
        default=8006,
        description="The port for agent server API to run on",
    )

    agent_api_metrics_port: int = Field(
        default=8013,
        description="The port the agent server API serves its Prometheus metrics "
        "on when ENABLE_METRICS is set: never the public API port, so a client of "
        "the API can't read them.",
    )

    # Documented in docs/platform/deployment-environment-variables.md: update it
    # with any change here.
    server_keep_alive_timeout_seconds: int = Field(
        # A proxy that sends a request on a connection just as the server closes
        # it gets no answer, so the proxy has to be the one that closes an idle
        # connection. Google's load balancer keeps one open for 600 s and asks
        # backends for 620 s, or it answers 502
        # (backend_connection_closed_before_data_sent_to_client):
        # https://docs.cloud.google.com/load-balancing/docs/https/troubleshooting-ext-https-lbs
        default=620,
        ge=1,
        description="How long the API and WebSocket servers keep an idle "
        "connection open: longer than any proxy in front of them does.",
    )

    notification_service_port: int = Field(
        default=8007,
        description="The port for notification service daemon to run on",
    )

    platform_linking_service_port: int = Field(
        default=8009,
        description="The port for the platform_linking manager daemon to run on",
    )

    copilot_chat_bridge_port: int = Field(
        default=8010,
        description="The port for the CoPilot chat bridge (multi-platform bot) "
        "service daemon to run on",
    )

    batch_executor_port: int = Field(
        default=8011,
        description="The port for the BatchExecutor subprocess to run on. "
        "The service has no inbound RPC surface today — callers interact via "
        "the Redis-backed pending queue — but AppService requires every "
        "subprocess to expose /health_check on a port for supervision.",
    )

    otto_api_url: str = Field(
        default="",
        description="The URL for the Otto API service",
    )

    platform_base_url: str = Field(
        default="",
        description="Must be set so the application knows where it's hosted at. "
        "This is necessary to make sure webhooks find their way.",
    )

    mcp_base_url: str = Field(
        default="",
        description="An origin of the MCP server's own, such as "
        "https://mcp.agpt.co, where it answers at /mcp and serves nothing else. "
        "Empty: it answers at {platform_base_url}/api/v2/mcp only.",
    )

    muse_challenge_tokens: List[str] = Field(
        default=[],
        description="Tokens Meta's Muse developer portal issued to check that we "
        "run this MCP server, as a JSON list; the MCP host answers each at "
        "/.well-known/muse-challenge/<token>.",
    )

    quickbooks_use_sandbox: bool = Field(
        default=False,
        description="Connect QuickBooks Online sandbox companies, which an Intuit "
        "app's development keys reach, instead of real ones.",
    )

    claude_code_key_in_sandbox: bool = Field(
        default=False,
        description="Give the Claude Code block's E2B sandbox the user's Anthropic "
        "key instead of sending its model calls through this server's relay. Use it "
        "only when E2B's cloud cannot reach this server at platform_base_url.",
    )

    oauth_dynamic_client_registration: bool = Field(
        default=True,
        description="Let OAuth clients register themselves (RFC 7591), as MCP "
        "clients do to sign in without a client ID. Registered clients are public, "
        "must use PKCE, may send users to an https site, the loopback interface or "
        "a desktop app, and get only the MCP server's permissions; the consent page "
        "tells users the app is unreviewed and where it sends them. Turned off, no "
        "client can register, and those that did can't sign in.",
    )

    oauth_client_id_metadata_documents: bool = Field(
        default=True,
        description="Let OAuth clients identify themselves with a Client ID "
        "Metadata Document: an https URL as the client ID, serving the client's "
        "name and redirect URIs, which Claude, ChatGPT and Claude Code use when a "
        "server offers it. Such clients are public, must use PKCE and get only "
        "the MCP server's permissions; the consent page shows the URL's host. "
        "Turned off, no client ID is read as a document, and those clients "
        "can't sign in.",
    )

    oauth_verified_client_hosts: List[str] = Field(
        default=["claude.ai", "chatgpt.com"],
        description="Hosts whose Client ID Metadata Documents the consent page "
        "marks as verified, as a JSON list. Listing a host vouches for every "
        "subdomain of it too, and its clients get no unreviewed-app warning. Any "
        "other client is marked as one AutoGPT hasn't reviewed. A new client on "
        "a listed host counts only against the signed-in user's limit on new "
        "clients, not the shared one.",
    )

    oauth_verified_client_ids: List[str] = Field(
        default=[
            "https://antigravity.google/oauth/client-metadata.json",
            "https://muse.ai/oauth/client.json",
        ],
        description="Exact Client ID Metadata Document URLs the consent page "
        "marks as verified, as a JSON list, for clients whose whole host "
        "shouldn't be vouched for. They count against limits as a verified "
        "host's clients do.",
    )

    oauth_verified_callback_clients: Dict[str, List[str]] = Field(
        default={
            "Google Antigravity": ["https://antigravity.google.com/oauth/callback"]
        },
        description="Verified clients that register themselves, as a JSON map "
        "from the name the consent page shows to their exact callbacks. A "
        "registration whose redirect URIs are all one entry's is marked "
        "verified under that name and counts against limits of its own.",
    )

    oauth_blocked_client_hosts: List[str] = Field(
        default=[],
        description="Hosts an OAuth client may not send users to, each with its "
        "subdomains, and desktop apps' link schemes (com.example.app), as a JSON "
        "list. A registration that redirects to one is refused, and an app that "
        "does can't start a sign-in or get a token, which cuts off an abusive "
        "client quickly.",
    )

    # Documented in docs/platform/client-ip.md: update it with any change here.
    trusted_proxies: str = Field(
        default="",
        description="The proxies in front of the backend, as comma-separated IP "
        "addresses or CIDR ranges, the same list the frontend reads. The client "
        "is the first X-Forwarded-For address from the right that is not listed, "
        "read only from a listed peer, for uvicorn (request.client) and the "
        "External API's per-address limits alike. When set, TRUSTED_PROXY_COUNT "
        "and FORWARDED_ALLOW_IPS are ignored.",
    )

    # Documented in docs/platform/client-ip.md: update it with any change here.
    trusted_proxy_count: int = Field(
        # Prod is Cloudflare -> Google LB -> pod, so the client is 3rd from the
        # right; 1 keys every anonymous caller on the LB's address, one bucket.
        default=3,
        ge=0,
        description="Deprecated: set TRUSTED_PROXIES, which replaces it. Read "
        "only while TRUSTED_PROXIES is empty: how many X-Forwarded-For entries "
        "our own proxies append, so the External API's client IP is that many "
        "entries from the right. The default is the hosted platform: Cloudflare "
        "appends the client, Google's load balancer appends Cloudflare's address "
        "and its own. 0 ignores the header and uses the socket peer.",
    )

    e2b_egress_proxy_address: str = Field(
        default="",
        description="host:port of the SOCKS5 credential swap proxy every E2B box "
        "egresses through (see backend.util.e2b_network). Empty leaves egress "
        "direct. Do not set it before the proxy exists: E2B fails closed, so a "
        "box pointed at nothing has no egress at all.",
    )
    e2b_egress_proxy_per_user: bool = Field(
        default=False,
        description="With e2b_egress_proxy_address set: False pins every box "
        "to the proxy; True pins only the boxes of users the "
        "e2b-egress-proxy feature flag is on for, so a deployment can switch "
        "the proxy on user by user. A box follows its user's flag at its next "
        "create or reconnect.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    e2b_deployment_sandbox_limit: int = Field(
        default=0,
        ge=0,
        description="Most E2B boxes this deployment (its APP_ENV) may have running "
        "at once on the platform's E2B key; a start past it is refused. 0 sets no "
        "ceiling of its own.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    e2b_account_sandbox_limit: int = Field(
        # Twice the running-turn cap, so a user at that cap can still open
        # desktops and run sandboxed blocks beside it.
        default=10,
        ge=0,
        description="Most E2B boxes one account may have running at once in this "
        "deployment on the platform's E2B key; a start past it is refused. 0 turns "
        "the cap off.",
    )

    e2b_egress_proxy_ca_cert: str = Field(
        default="",
        description="PEM certificate of the swap proxy's signing CA (the "
        "certificate only, never the key), installed in every box pinned to "
        "the proxy (see backend.util.e2b_proxy_trust). Set it together with "
        "e2b_egress_proxy_address: boxes are pinned without it, but TLS to "
        "bound hosts then fails inside them, and every pin logs that. Several "
        "certificates are trusted together, which is how a rotation is "
        "rolled out.",
    )

    frontend_base_url: str = Field(
        default="",
        description="Can be used to explicitly set the base URL for the frontend. "
        "This value is then used to generate redirect URLs for OAuth flows.",
    )

    microsoft_browser_sign_in: bool = Field(
        default=False,
        description="Offer browser sign-in for Microsoft connections. Turn it on "
        "once the Entra app in MICROSOFT_CLIENT_ID has a secret, the Web redirect "
        "{frontend_base_url}/auth/integrations/oauth_callback, access token "
        "version 2 and personal accounts in its audience. Until then Microsoft "
        "connects with sign-in codes.",
    )

    trusted_frontend_origins: List[str] = Field(
        default=[],
        description="Extra frontend origins (in addition to frontend_base_url) "
        "that transactional auth-email action links may point at. Entries are "
        'full origins ("https://host[:port]") or "regex:"-prefixed patterns, '
        "same format as backend_cors_allow_origins. Self-hosting needs nothing "
        "here (frontend_base_url is trusted implicitly); cloud sets a tight "
        "preview pattern instead of a blanket wildcard.",
    )

    platform_link_base_url: str = Field(
        default="https://platform.agpt.co/link",
        description="Base URL the bot service prepends to one-time linking "
        "tokens when it posts them to users ({base}/{token}?platform=...). "
        "Should point at the frontend /link page.",
    )

    media_gcs_bucket_name: str = Field(
        default="",
        description="Legacy single GCS bucket for public media and private user "
        "data. Split deployments should configure public_site_media_bucket and "
        "private_user_data_bucket.",
    )

    media_storage_dir: str = Field(
        default="",
        description="Local media directory used when GCS is not configured",
    )

    public_site_media_bucket: str = Field(
        default="",
        description="GCS bucket for approved marketplace media and OAuth app logos",
    )

    private_user_data_bucket: str = Field(
        default="",
        description="Private GCS bucket for user media, workspaces, transcripts, "
        "and temporary uploads",
    )

    @property
    def resolved_public_site_media_bucket(self) -> str:
        return self.public_site_media_bucket or self.media_gcs_bucket_name

    @property
    def resolved_private_user_data_bucket(self) -> str:
        return self.private_user_data_bucket or self.media_gcs_bucket_name

    @model_validator(mode="after")
    def validate_cloud_storage_bucket_separation(self) -> Self:
        split_configured = bool(
            self.public_site_media_bucket or self.private_user_data_bucket
        )
        if not split_configured:
            if self.media_gcs_bucket_name:
                _warn_single_bucket()
            return self
        if self.behave_as != BehaveAs.CLOUD:
            return self
        if not self.public_site_media_bucket or not self.private_user_data_bucket:
            raise ValueError(
                "Cloud deployments must configure both PUBLIC_SITE_MEDIA_BUCKET "
                "and PRIVATE_USER_DATA_BUCKET"
            )
        if self.public_site_media_bucket == self.private_user_data_bucket:
            raise ValueError(
                "PUBLIC_SITE_MEDIA_BUCKET and PRIVATE_USER_DATA_BUCKET must be different"
            )
        if self.public_site_media_bucket == self.media_gcs_bucket_name:
            raise ValueError(
                "PUBLIC_SITE_MEDIA_BUCKET must not be the legacy "
                "MEDIA_GCS_BUCKET_NAME bucket, which holds private user data"
            )
        if (
            self.media_gcs_bucket_name
            and self.private_user_data_bucket != self.media_gcs_bucket_name
        ):
            raise ValueError(
                "PRIVATE_USER_DATA_BUCKET must remain the legacy "
                "MEDIA_GCS_BUCKET_NAME bucket until stored bucket-qualified "
                "paths are migrated; clear MEDIA_GCS_BUCKET_NAME after migration"
            )
        return self

    workspace_storage_dir: str = Field(
        default="",
        description="Local directory for workspace file storage when GCS is not configured. "
        "If empty, defaults to {app_data}/workspaces. Used for self-hosted deployments.",
    )

    reddit_user_agent: str = Field(
        default="web:AutoGPT:v0.6.0 (by /u/autogpt)",
        description="The user agent for the Reddit API",
    )

    scheduler_db_pool_size: int = Field(
        default=3,
        description="The pool size for the scheduler database connection pool",
    )

    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_schedules_per_user: int = Field(
        default=200,
        ge=1,
        description="How many schedules one user may hold on the scheduler.",
    )

    max_schedule_payload_bytes: int = Field(
        default=1024 * 1024,
        ge=1024,
        description="The most one schedule may store, its inputs or message "
        "included, as compact JSON.",
    )

    max_schedule_payload_values: int = Field(
        default=10_000,
        ge=100,
        description="The most JSON values (list items, object fields and plain "
        "values) one schedule may store.",
    )

    max_schedule_storage_bytes: int = Field(
        default=64 * 1024 * 1024,
        ge=1024 * 1024,
        description="The most one account's and its organization's schedules may "
        "store together, measured as Python holds the data.",
    )

    schedule_read_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        description=(
            "How long a page read (library agents, Home) waits for the scheduler "
            "before rendering without schedule badges. Healthy reads take well "
            "under a second; the Vercel proxy gives up at 30s."
        ),
    )

    schedule_list_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        description=(
            "How long a schedule list someone is waiting on (schedule pages, admin "
            "diagnostics) waits for the scheduler before answering 503."
        ),
    )

    # Prefer the cluster env var so the new image can co-exist with old-image
    # pods still reading the unsuffixed RABBITMQ_HOST during a rollout.
    rabbitmq_host: str = Field(
        default="localhost",
        description="The host for the RabbitMQ server",
        validation_alias=AliasChoices("RABBITMQ_CLUSTER_HOST", "RABBITMQ_HOST"),
    )

    rabbitmq_port: int = Field(
        default=5672,
        description="The port for the RabbitMQ server",
        validation_alias=AliasChoices("RABBITMQ_CLUSTER_PORT", "RABBITMQ_PORT"),
    )

    rabbitmq_vhost: str = Field(
        default="/",
        description="The vhost for the RabbitMQ server",
    )

    # Same rollover pattern as rabbitmq_host; REDIS_CLUSTER_HOST must win so
    # cache.py's RedisCluster client reaches the sharded cluster, not the
    # pre-migration standalone Redis.
    redis_host: str = Field(
        default="localhost",
        description="The host for the Redis server",
        validation_alias=AliasChoices("REDIS_CLUSTER_HOST", "REDIS_HOST"),
    )

    redis_port: int = Field(
        default=6379,
        description="The port for the Redis server",
        validation_alias=AliasChoices("REDIS_CLUSTER_PORT", "REDIS_PORT"),
    )

    redis_password: str = Field(
        default="",
        description="The password for the Redis server (empty string if no password)",
    )

    postmark_sender_email: str = Field(
        default="invalid@invalid.com",
        description="The email address to use for sending emails",
    )

    # Auth mail (verify email, reset password, change email) is not gated by
    # this: it always sends, so sign-in keeps working with notifications off.
    enable_user_notifications: bool = Field(
        default=True,
        description=(
            "Send notification emails to users: Briefings, Alerts, Verdicts, "
            "subscription and trial mail. When false they are dropped, not "
            "deferred. Auth emails and internal ops mail are unaffected."
        ),
    )
    user_notifications_audience: UserNotificationsAudience = Field(
        default=UserNotificationsAudience.SUBSCRIBERS,
        description=(
            "Who gets Briefings, Alerts and Verdicts: subscribers (a plan or "
            "trial, or one that ended in the last 7 days) or everyone. "
            "Subscription and trial mail is sent either way."
        ),
    )
    user_notifications_allowlist: str = Field(
        default="",
        description=(
            "Comma-separated email addresses. When set, only these addresses "
            "get Briefings, Alerts and Verdicts, whatever the audience: for a "
            "canary run with team inboxes."
        ),
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    owner_email_daily_limit: int = Field(
        default=20,
        description=(
            "Most emails a user's own runs may send to that user's account "
            "address in a UTC day, through SendEmailToMeBlock."
        ),
    )
    # Otto's task email (SECRT-3922), for accounts with tasks on: one email
    # when tasks need the person or have a result, never for progress.
    task_email_check_interval_secs: int = Field(
        default=5 * 60,
        # A test stack looks every few seconds, so a journey waits seconds.
        ge=5,
        description="How often the scheduler looks for task states to email.",
    )
    task_email_quiet_secs: int = Field(
        default=10 * 60,
        ge=0,
        description=(
            "An account's task email waits until its newest task state was "
            "entered this long ago, so tasks due minutes apart share one email."
        ),
    )
    task_email_max_wait_secs: int = Field(
        default=30 * 60,
        ge=0,
        description=(
            "Longest a task state waits past its quiet period for the "
            "account's other tasks to settle; then the email goes out anyway."
        ),
    )
    task_email_active_secs: int = Field(
        default=10 * 60,
        ge=0,
        description=(
            "No task email goes out while the person wrote in one of their "
            "chats within this many seconds: they are here."
        ),
    )
    task_email_lookback_hours: int = Field(
        default=48,
        ge=1,
        description=(
            "A task state entered longer ago than this is never emailed; it "
            "stays on Home."
        ),
    )
    task_email_max_tasks: int = Field(
        default=5,
        ge=1,
        description="Tasks listed in one email; the rest are counted.",
    )

    # Separated so each kind carries its own reputation. Marketing mail goes
    # from MailerLite as hello@news.agpt.co and has no sender here.
    billing_sender_email: str = Field(
        default="AutoGPT <billing@agpt.co>",
        description="Sender for subscription and account service messages",
    )
    product_sender_email: str = Field(
        default="AutoGPT <notify@agpt.co>",
        description="Sender for the Briefing, Alert and Verdict families",
    )
    billing_reply_to_email: str = Field(
        default="contact@agpt.co",
        description="Shared inbox for replies to billing and account service messages",
    )
    product_reply_to_email: str = Field(
        default="hello@agpt.co",
        description="Reply-to address for Briefing, Alert and Verdict notifications",
    )
    ops_sender_email: str = Field(
        default="AutoGPT Platform <platform@agpt.co>",
        description="Sender for internal ops mail to the refunds team",
    )
    # Operator configuration only: read from the environment, never from a
    # request. The journeys stack points it at its fake Postmark
    # (docker-compose.journeys.yml); hosted leaves it unset.
    postmark_api_url: str = Field(
        default=POSTMARK_DEFAULT_API_URL,
        description=(
            "Where Postmark API requests go: Postmark's own, or a relay or a "
            "test stack's fake Postmark. A scheme, host and optional port, "
            "https unless the host is loopback or a single-label name; blank "
            "is Postmark's own, the only one hosted production accepts."
        ),
    )

    @field_validator("postmark_api_url")
    @classmethod
    def validate_postmark_api_url(cls, v: str) -> str:
        """An http(s) origin exactly as written, ending in a slash. postmarker
        joins its endpoints onto it and `/email` replaces any path, and URL
        parsers disagree on a host with a backslash, an `@` or a character no
        host name has, so such a URL would be logged as one host and sent to
        another. Anything but a plain host, an optional port and an optional
        `/` is refused at startup, and so is plain http to anything but
        loopback or a single-label name such as the journeys stack's
        `scripted_model`."""
        url = v.strip()
        if not url:
            return POSTMARK_DEFAULT_API_URL
        root = _POSTMARK_ROOT.fullmatch(url)
        if not root or not _is_plain_host(root["host"]) or not _is_port(root["port"]):
            raise ValueError(
                "POSTMARK_API_URL must be an http(s) origin: a host name or a "
                "bracketed IPv6 address, an optional port and nothing else, "
                "e.g. https://api.postmarkapp.com/"
            )
        scheme, host = root["scheme"].lower(), root["host"].lower()
        if scheme == "http" and not _may_use_plain_http(host):
            raise ValueError(
                "POSTMARK_API_URL must use https unless it names this machine "
                "(localhost, a loopback address) or a single-label host name "
                "such as a compose service; a number such as 134744072 is an "
                "IP address, not a name"
            )
        port = f":{root['port']}" if root["port"] else ""
        return f"{scheme}://{host}{port}/"

    postmark_transactional_stream: str = Field(
        default="outbound",
        description=(
            "Postmark message stream for Alerts, Briefings and account mail. "
            "Must be a transactional stream, separate from marketing mail."
        ),
    )
    # Off until the privacy policy names email tracking. Auth mail is never
    # tracked: its links carry sign-in tokens.
    postmark_track_opens_and_clicks: bool = Field(
        default=False,
        description=(
            "Ask Postmark to track opens (a tracking pixel) and clicks (links "
            "rewritten through Postmark) in notification emails. Postmark "
            "reports them to the webhook, which sends email_opened and "
            "email_clicked to PostHog. Overrides the stream's own setting."
        ),
    )
    email_asset_base_url: str = Field(
        default="https://platform.agpt.co/email",
        description=(
            "Base URL the email hero art and logo are served from. Outlook "
            "does not render inline SVG and Gmail does not display data-URI "
            "images, so these must be hosted files."
        ),
    )
    docs_base_url: str = Field(
        default="https://docs.agpt.co",
        description="Documentation site linked from emails",
    )
    discord_invite_url: str = Field(
        default="https://discord.gg/autogpt",
        description="Discord invite linked from email footers",
    )
    admin_panel_base_url: str = Field(
        default="https://admin.agpt.co",
        description="Admin panel base URL, deep-linked from internal ops mail",
    )

    # MailerLite owns the onboarding tour and the monthly changelog. The
    # backend's only job is managing who is in each audience.
    mailerlite_onboarding_group_id: str = Field(
        default="",
        description=(
            "MailerLite group whose membership triggers the six-email "
            "'Subscription Onboarding — White Glove Tour' automation"
        ),
    )
    mailerlite_changelog_group_id: str = Field(
        default="",
        description="MailerLite group that receives the monthly changelog campaign",
    )
    mailerlite_trial_group_id: str = Field(
        default="",
        description=(
            "MailerLite group holding customers in a card-required trial. "
            "Blank leaves trial customers out of MailerLite."
        ),
    )
    mailerlite_checkout_group_id: str = Field(
        default="",
        description=(
            "MailerLite group holding everyone who opened Stripe checkout, "
            "which GTM segments for outreach. Blank leaves checkout openers "
            "out of MailerLite."
        ),
    )
    mailerlite_api_url: str = Field(
        default="https://connect.mailerlite.com/api",
        description=(
            "MailerLite API base URL. Only a test stack changes it, to point "
            "at a stub."
        ),
    )

    expert_avatar_model: str = Field(
        default="gemini-nano-banana-3",
        description=(
            "Image model for brand-constrained Expert avatar candidates. A "
            "gemini-* model runs on the Gemini API (GEMINI_API_KEY); any other "
            "name is an OpenAI image-edit model (OPENAI_API_KEY). Either must "
            "take several reference images and return an opaque PNG"
        ),
    )

    use_agent_image_generation_v2: bool = Field(
        default=True,
        description="Whether to use the new agent image generation service",
    )
    marketplace_require_canonical_category: bool = Field(
        default=False,
        description="Hide listings without a canonical category from the marketplace's default view. Turn on only once the category backfill has run, or real listings disappear.",
    )
    enable_agent_input_subtype_blocks: bool = Field(
        default=True,
        description="Whether to enable the agent input subtype blocks",
    )
    platform_alert_discord_channel: str = Field(
        default="local-alerts",
        description="The Discord channel for the platform",
    )
    product_alert_discord_channel: str = Field(
        default="product-alerts",
        description="The Discord channel for product alerts (low balance, zero balance, etc.)",
    )
    security_alert_discord_channel: str = Field(
        default="",
        description="The Discord channel for security alerts; empty sends them to "
        "the platform channel",
    )

    clamav_service_host: str = Field(
        default="localhost",
        description="The host for the ClamAV daemon",
    )
    clamav_service_port: int = Field(
        default=3310,
        description="The port for the ClamAV daemon",
    )
    clamav_service_timeout: int | None = Field(
        default=None,
        gt=0,
        description="Seconds to wait for the ClamAV daemon; unset, a scan's "
        "deadline grows with the file (60 s plus 1 s per MiB)",
    )
    clamav_service_enabled: bool = Field(
        default=True,
        description="Whether virus scanning is enabled or not",
    )
    clamav_max_concurrency: int = Field(
        default=10,
        description="The maximum number of concurrent scans to perform",
    )
    clamav_mark_failed_scans_as_clean: bool = Field(
        default=False,
        description="Whether to mark failed scans as clean or not",
    )

    enable_example_blocks: bool = Field(
        default=False,
        description="Whether to enable example blocks in production",
    )

    cloud_storage_cleanup_interval_hours: int = Field(
        default=6,
        ge=1,
        le=24,
        description="Hours between cloud storage cleanup runs (1-24 hours)",
    )

    oauth_token_cleanup_interval_hours: int = Field(
        default=6,
        ge=1,
        le=24,
        description="Hours between OAuth token cleanup runs (1-24 hours)",
    )

    push_subscription_cleanup_interval_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Hours between failed push subscription cleanup runs (1-168 hours)",
    )

    platform_link_token_cleanup_interval_hours: int = Field(
        default=6,
        ge=1,
        le=24,
        description="Hours between platform link token cleanup runs (1-24 hours)",
    )

    auth_ip_event_retention_days: int = Field(
        default=90,
        ge=1,
        le=3650,
        description=(
            "Days the sign-up and sign-in IP of an account is kept for the admin "
            "users page before the daily retention job deletes it (1-3650 days)"
        ),
    )

    dream_pass_retention_days: int = Field(
        default=90,
        ge=1,
        le=3650,
        description=(
            "Days a finished dream pass's record is kept before the weekly "
            "retention job deletes it (1-3650 days)"
        ),
    )

    dream_demotion_protect_days: int = Field(
        default=30,
        ge=0,
        le=3650,
        description=(
            "The dream pass's deterministic recall guard: days after a fact "
            "was last recalled during which its demotion writes, and the "
            "ratification sweep's supersession of an unratified proposal, "
            "leave it alone, unless the demotion is a contradiction or the "
            "user's own retraction. 0 turns this guard off; it does not change the "
            "sanitize prompt's own, stricter rule against demoting recalled "
            "facts for staleness. The default of 30 is a floor, not a tuned "
            "value: long enough that a few weeks away never makes a relied-on "
            "memory look unused, to be tuned from the eval driver's "
            "demotion-damage data (0-3650 days)"
        ),
    )

    stripe_api_base: str = Field(
        default="",
        description=(
            "Where the Stripe SDK sends API requests, e.g. a fake Stripe in a "
            "test stack. Blank keeps Stripe's own (https://api.stripe.com)."
        ),
    )

    stripe_tier_reconcile_interval_hours: int = Field(
        default=6,
        ge=1,
        le=168,
        description=(
            "Hours between periodic Stripe subscription-tier reconciliation "
            "sweeps (1-168 hours)"
        ),
    )

    stripe_top_up_reconcile_interval_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description=(
            "Minutes between runs of the job that finishes paid top-ups whose "
            "credits were never activated (1-1440 minutes)"
        ),
    )

    scheduler_startup_embedding_backfill: bool = Field(
        default=True,
        description=(
            "Run the first search embedding coverage backfill in the background "
            "when the scheduler starts instead of waiting six hours"
        ),
    )

    upload_file_size_limit_mb: int = Field(
        default=256,
        ge=1,
        le=1024,
        description="Maximum file size in MB for file uploads (1-1024 MB)",
    )

    max_file_size_mb: int = Field(
        default=100,
        ge=1,
        le=1024,
        description="Maximum file size in MB for workspace files (1-1024 MB)",
    )

    max_total_file_size_mb: int = Field(
        default=500,
        ge=1,
        le=10240,
        description="Maximum combined size in MB of the files a block run loads (1-10240 MB)",
    )

    max_request_body_mb: int = Field(
        default=10,
        ge=1,
        le=1024,
        description=(
            "Maximum request body in MiB the platform API accepts, file uploads"
            " and routes with their own limit excepted"
        ),
    )

    # AutoMod configuration
    automod_enabled: bool = Field(
        default=False,
        description="Whether AutoMod content moderation is enabled",
    )
    automod_api_url: str = Field(
        default="",
        description="AutoMod API base URL - Make sure it ends in /api",
    )
    automod_timeout: int = Field(
        default=30,
        description="Timeout in seconds for AutoMod API requests",
    )
    automod_retry_attempts: int = Field(
        default=3,
        description="Number of retry attempts for AutoMod API requests",
    )
    automod_retry_delay: float = Field(
        default=1.0,
        description="Delay between retries for AutoMod API requests in seconds",
    )
    automod_fail_open: bool = Field(
        default=False,
        description="If True, allow execution to continue if AutoMod fails or "
        "times out; if False, the execution fails",
    )

    @field_validator("oauth_verified_client_ids")
    @classmethod
    def validate_verified_client_ids(cls, v: List[str]) -> List[str]:
        """Each is compared with a client ID for plain equality, so one a
        client could never send is refused at startup."""
        for url in v:
            if problem := exact_https_url_problem(url):
                raise ValueError(f"oauth_verified_client_ids entry {url!r} {problem}")
        return v

    @field_validator("oauth_verified_callback_clients")
    @classmethod
    def validate_verified_callback_clients(
        cls, v: Dict[str, List[str]]
    ) -> Dict[str, List[str]]:
        """A redirect URI counts only when it equals a callback, so each must
        be written as a client sends it, and belongs to one named client."""
        seen: Set[str] = set()
        for name, callbacks in v.items():
            # The name is shown as the app's on the consent page; 100 is
            # oauth_registration.MAX_CLIENT_NAME_LENGTH, which can't be imported
            # here.
            if not name or name != name.strip() or len(name) > 100 or not callbacks:
                raise ValueError(
                    "Each oauth_verified_callback_clients entry needs a name of at "
                    "most 100 characters, without surrounding spaces, and at least "
                    "one callback"
                )
            for url in callbacks:
                if problem := exact_https_url_problem(url):
                    raise ValueError(
                        f"oauth_verified_callback_clients callback {url!r} {problem}"
                    )
                if url in seen:
                    raise ValueError(
                        f"oauth_verified_callback_clients lists {url!r} twice"
                    )
                seen.add(url)
        return v

    @field_validator("platform_base_url", "frontend_base_url", "mcp_base_url")
    @classmethod
    def validate_platform_base_url(cls, v: str, info: ValidationInfo) -> str:
        if not v:
            return v
        if not v.startswith(("http://", "https://")):
            raise ValueError(
                f"{info.field_name} must be a full URL "
                "including a http:// or https:// schema"
            )
        if v.endswith("/"):
            return v.rstrip("/")  # Remove trailing slash
        return v

    @field_validator("mcp_base_url")
    @classmethod
    def validate_mcp_base_url(cls, v: str) -> str:
        """An origin only, since the server's path on it is fixed. It's kept as
        clients name it, lowercase and without its scheme's default port, and
        its host must be in ASCII with no trailing dot, as a Host header
        carries it."""
        if not v:
            return v
        parts = urlsplit(v)
        host = parts.hostname or ""
        if (
            not host
            or "@" in parts.netloc
            or parts.path
            or parts.query
            or parts.fragment
        ):
            raise ValueError(
                "mcp_base_url must be an origin, such as https://mcp.example.com"
            )
        if not v.isascii() or host.endswith("."):
            raise ValueError(
                "mcp_base_url must name its host in ASCII (xn--… for an "
                "internationalised name) and without a trailing dot"
            )
        scheme = parts.scheme.lower()
        netloc = parts.netloc.lower().removesuffix(_DEFAULT_PORTS[scheme])
        return f"{scheme}://{netloc}"

    @field_validator("muse_challenge_tokens")
    @classmethod
    def validate_muse_challenge_tokens(cls, v: List[str]) -> List[str]:
        """Each token is one path segment, answered as written, so anything a
        URL would need to escape, or that could reach another path, is refused
        at startup."""
        for token in v:
            if not _MUSE_CHALLENGE_TOKEN.fullmatch(token):
                raise ValueError(
                    "Each muse_challenge_tokens entry must be 8 to 200 letters, "
                    f"digits, '.', '_', '~' or '-', not {token!r}"
                )
        return v

    @model_validator(mode="after")
    def validate_mcp_host_is_its_own(self) -> Self:
        """The MCP server's host serves nothing else, so the API or the
        frontend on that host would answer 404 to everything. Hosts are
        compared as `MCPHostMiddleware` compares them, so a default port
        written out doesn't make the same host another."""
        if not self.mcp_base_url:
            return self
        taken = {
            url_authority(url)
            for url in (self.platform_base_url, self.frontend_base_url)
            if url
        }
        if url_authority(self.mcp_base_url) in taken:
            raise ValueError(
                "mcp_base_url must be a host of its own, not the platform's "
                "or the frontend's"
            )
        return self

    app_env: AppEnvironment = Field(
        default=AppEnvironment.LOCAL,
        description="The name of the app environment: local or dev or prod",
    )

    @field_validator("user_notifications_audience", mode="before")
    @classmethod
    def _default_unknown_notifications_audience(cls, v):
        """A typo falls back to the narrower audience rather than stopping
        the process from booting."""
        if not isinstance(v, str):
            return v
        try:
            return UserNotificationsAudience(v.strip().lower())
        except ValueError:
            logger.warning(
                f"Unknown USER_NOTIFICATIONS_AUDIENCE {v!r}, falling back to "
                f"{UserNotificationsAudience.SUBSCRIBERS.value}"
            )
            return UserNotificationsAudience.SUBSCRIBERS

    posthog_prompts_label: str = Field(
        default="",
        description="PostHog prompt label the AutoPilot and onboarding prompts "
        "are read at. Empty reads 'production' in production and the latest "
        "version elsewhere; 'latest' reads the latest version.",
    )

    posthog_flag_definition_cache: FlagDefinitionCacheBackend = Field(
        default=FlagDefinitionCacheBackend.REDIS,
        description="Where PostHog flag definitions are shared: redis "
        "(default; one elected refresher, every other process reads its copy), "
        "memory (process-local), or none (every process polls PostHog itself).",
    )

    @field_validator("posthog_flag_definition_cache", mode="before")
    @classmethod
    def _default_unknown_definition_cache(cls, v):
        """A typo here must not stop the process from booting.

        Settings is built at import of every module that reads a flag, so a
        rejected value is a boot crash rather than a misconfigured flag read.
        """
        if not isinstance(v, str):
            return v
        try:
            return FlagDefinitionCacheBackend(v.strip().lower())
        except ValueError:
            logger.warning(
                f"Unknown POSTHOG_FLAG_DEFINITION_CACHE {v!r}, "
                f"falling back to {FlagDefinitionCacheBackend.REDIS.value}"
            )
            return FlagDefinitionCacheBackend.REDIS

    posthog_flag_definition_refresh_seconds: int = Field(
        default=30,
        ge=1,
        description="How often the elected refresher fetches PostHog flag "
        "definitions, and how often every other process re-reads the shared copy.",
    )

    posthog_flag_definition_cache_ttl_seconds: int = Field(
        default=600,
        ge=1,
        description="How long a shared copy of the PostHog flag definitions stays "
        "readable. Past it the cache is empty and the next process to poll fetches "
        "from PostHog directly.",
    )

    test_account_flags: List[str] = Field(
        default=[],
        description=(
            "Test stacks only: flags a test account may turn on for itself, as "
            "a JSON list, e.g. '[\"expert-tasks\"]'. A listed flag is on for an "
            "account whose stored '<flag>-test' experiment arm is 'on'. Read "
            "only while POSTHOG_API_KEY is empty, so it never acts where "
            "PostHog serves the flags. The journeys stack lists the flags its "
            "journeys turn on for their own accounts."
        ),
    )

    behave_as: BehaveAs = Field(
        default=BehaveAs.LOCAL,
        description="What environment to behave as: local or cloud",
    )

    sentry_release: str = Field(
        default="",
        description="Git sha of the deployed build, reported to Sentry as the "
        "release. Blank reports no release.",
    )

    sentry_environment: str = Field(
        default="",
        description="Environment name Sentry events are tagged with, replacing "
        "the one computed from app_env and behave_as (a PR preview names itself "
        "pr-<n>). Blank keeps the computed one.",
    )

    autopilot_bot_teams_allow_unverified: bool = Field(
        default=False,
        description="Local dev only: accept Teams activities that carry no Bot "
        "Connector token, so the Microsoft 365 Agents Playground can drive the "
        "bot without a Teams tenant. Ignored unless app_env is 'local' — it "
        "disables inbound authentication and must never take effect on a "
        "deployed environment.",
    )

    execution_event_bus_name: str = Field(
        default="execution_event",
        description="Name of the event bus",
    )

    notification_event_bus_name: str = Field(
        default="notification_event",
        description="Name of the websocket notification event bus",
    )

    trust_endpoints_for_requests: List[str] = Field(
        default_factory=list,
        description="A whitelist of trusted internal endpoints for the backend to make requests to.",
    )

    max_message_size_limit: int = Field(
        default=16 * 1024 * 1024,  # 16 MB
        description="Maximum message size limit for communication with the message bus",
    )

    backend_cors_allow_origins: List[str] = Field(
        default=["http://localhost:3000"],
        description="Allowed Origins for CORS. Supports exact URLs (http/https) or entries prefixed with "
        '"regex:" to match via regular expression.',
    )

    external_oauth_callback_origins: List[str] = Field(
        default=["http://localhost:3000"],
        description="Allowed callback URL origins for external OAuth flows. "
        "External apps must have their callback URLs start with one of these origins.",
    )

    @field_validator("trusted_proxies")
    @classmethod
    def validate_trusted_proxies(cls, v: str) -> str:
        """Refuse to start on an entry no reader could match, rather than walk
        past nothing and put every caller behind the proxy in one bucket.
        A value listing no proxy (only commas or spaces) is unset, as the
        frontend and the container read it. Kept as written: readers parse it
        with parse_trusted_proxies."""
        return v if parse_trusted_proxies(v) else ""

    @field_validator("oauth_blocked_client_hosts")
    @classmethod
    def validate_oauth_blocked_client_hosts(cls, v: List[str]) -> List[str]:
        """Refuse an entry written as a URL or with a port at startup: it would
        never match a host or a link scheme, so the block would silently do
        nothing. An IP address keeps its colons, and is kept as a browser
        writes it, which is the only way a redirect's host can be written."""
        entries = []
        for raw_entry in v:
            entry = raw_entry.strip()
            if "/" in entry or (":" in entry and not _is_ip_address(entry)):
                raise ValueError(
                    "OAUTH_BLOCKED_CLIENT_HOSTS takes hosts (evil.example) and "
                    f"desktop apps' link schemes (com.evil.app), not {raw_entry!r}"
                )
            if _is_ip_address(entry):
                entry = str(ipaddress.ip_address(entry))
            entries.append(entry)
        return entries

    @field_validator("trusted_frontend_origins")
    @classmethod
    def validate_trusted_frontend_origins(cls, v: List[str]) -> List[str]:
        """Reject unusable entries at startup rather than at send time.

        These patterns are compiled per request in the auth-email route, so a
        malformed one would otherwise boot fine and then 500 every password
        reset and verification email.
        """
        for raw_origin in v:
            origin = raw_origin.strip()
            if not origin.startswith("regex:"):
                continue
            pattern = origin[len("regex:") :]
            if not pattern:
                raise ValueError("Invalid regex pattern: pattern cannot be empty")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern '{pattern}': {exc}") from exc
        return v

    @field_validator("backend_cors_allow_origins")
    @classmethod
    def validate_cors_allow_origins(cls, v: List[str]) -> List[str]:
        validated: List[str] = []
        localhost_ports: set[str] = set()
        ip127_ports: set[str] = set()

        for raw_origin in v:
            origin = raw_origin.strip()
            if origin.startswith("regex:"):
                pattern = origin[len("regex:") :]
                if not pattern:
                    raise ValueError("Invalid regex pattern: pattern cannot be empty")
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex pattern '{pattern}': {exc}"
                    ) from exc
                validated.append(origin)
                continue

            if origin.startswith(("http://", "https://")):
                if "localhost" in origin:
                    try:
                        port = origin.split(":")[2]
                        localhost_ports.add(port)
                    except IndexError as exc:
                        raise ValueError(
                            "localhost origins must include an explicit port, e.g. http://localhost:3000"
                        ) from exc
                if "127.0.0.1" in origin:
                    try:
                        port = origin.split(":")[2]
                        ip127_ports.add(port)
                    except IndexError as exc:
                        raise ValueError(
                            "127.0.0.1 origins must include an explicit port, e.g. http://127.0.0.1:3000"
                        ) from exc
                validated.append(origin)
                continue

            raise ValueError(f"Invalid URL or regex origin: {origin}")

        for port in ip127_ports - localhost_ports:
            validated.append(f"http://localhost:{port}")
        for port in localhost_ports - ip127_ports:
            validated.append(f"http://127.0.0.1:{port}")

        return validated

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        return (
            env_settings,
            file_secret_settings,
            dotenv_settings,
            JsonConfigSettingsSource(settings_cls),
            init_settings,
        )


class Secrets(UpdateTrackingModel["Secrets"], BaseSettings):
    """Secrets for the server."""

    encryption_key: str = Field(default="", description="Encryption key")

    internal_api_key: str = Field(
        default="",
        description="Key every internal service sends on its RPC calls and "
        "requires on the methods it exposes; every backend service of one "
        "deployment must have the same value. Setup generates it along with "
        "the other secrets. Blank derives one from ENCRYPTION_KEY, so an "
        "install set up before it existed keeps working.",
    )

    rabbitmq_default_user: str = Field(default="", description="RabbitMQ default user")
    rabbitmq_default_pass: str = Field(
        default="", description="RabbitMQ default password"
    )

    postmark_server_api_token: str = Field(
        default="", description="Postmark server API token used for sending emails"
    )

    postmark_webhook_token: str = Field(
        default="",
        description="The token to use for the Postmark webhook",
    )

    mailerlite_api_token: str = Field(
        default="",
        description="MailerLite API token used to manage tour and changelog audiences",
    )
    mailerlite_webhook_secret: str = Field(
        default="",
        description=(
            "Signing secret of the MailerLite webhook that reports unsubscribes. "
            "Blank refuses every call to that webhook."
        ),
    )

    unsubscribe_secret_key: str = Field(
        default="",
        description="The secret key to use for the unsubscribe user by token",
    )

    ban_record_hash_key: str = Field(
        default="",
        description="Key of the hash that ban records (account erasure) keep "
        "of a banned address. Never rotate it: the records kept under the old "
        "one stop matching. Blank keeps no ban record, so erasing a banned "
        "account fails, and sign-up matches none.",
    )

    vapid_private_key: str = Field(
        default="", description="VAPID private key for Web Push"
    )
    vapid_public_key: str = Field(
        default="", description="VAPID public key for Web Push (base64url)"
    )
    vapid_claim_email: str = Field(
        default="mailto:push@agpt.co", description="VAPID contact email"
    )
    expo_push_access_token: str = Field(
        default="",
        description="Access token for Expo's push service; blank sends no "
        "mobile push",
    )
    apns_auth_key: str = Field(
        default="",
        description="Contents of the APNs auth key (.p8) that signs Live "
        "Activity pushes; blank sends none",
    )
    apns_key_id: str = Field(default="", description="Key ID of the APNs auth key")
    apns_team_id: str = Field(
        default="", description="Apple developer team ID that owns the APNs key"
    )

    # OAuth server credentials for integrations
    github_client_id: str = Field(default="", description="GitHub OAuth client ID")
    github_client_secret: str = Field(
        default="", description="GitHub OAuth client secret"
    )
    google_client_id: str = Field(default="", description="Google OAuth client ID")
    google_client_secret: str = Field(
        default="", description="Google OAuth client secret"
    )
    notion_client_id: str = Field(default="", description="Notion OAuth client ID")
    notion_client_secret: str = Field(
        default="", description="Notion OAuth client secret"
    )
    twitter_client_id: str = Field(default="", description="Twitter/X OAuth client ID")
    twitter_client_secret: str = Field(
        default="", description="Twitter/X OAuth client secret"
    )
    discord_client_id: str = Field(default="", description="Discord OAuth client ID")
    discord_client_secret: str = Field(
        default="", description="Discord OAuth client secret"
    )

    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_internal_api_key: str = Field(
        default="", description="OpenAI Internal API key"
    )
    store_embedding_api_key: str = Field(
        default="",
        description="API key for STORE_EMBEDDING_BASE_URL (any placeholder works "
        "for servers that do not check it)",
    )
    aiml_api_key: str = Field(default="", description="'AI/ML API' key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")
    groq_api_key: str = Field(default="", description="Groq API key")
    open_router_api_key: str = Field(default="", description="Open Router API Key")
    typesafe_jev_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("TYPESAFE_API_KEY", "TYPESAFE_JEV_API_KEY"),
        description="TypeSafe Jev key: the first stage of the action supervisor and the content judge",
    )
    llama_api_key: str = Field(default="", description="Llama API Key")
    v0_api_key: str = Field(default="", description="v0 by Vercel API key")
    webshare_proxy_username: str = Field(
        default="", description="Webshare Proxy Username"
    )
    webshare_proxy_password: str = Field(
        default="", description="Webshare Proxy Password"
    )

    reddit_client_id: str = Field(default="", description="Reddit client ID")
    reddit_client_secret: str = Field(default="", description="Reddit client secret")

    openweathermap_api_key: str = Field(
        default="", description="OpenWeatherMap API key"
    )

    medium_api_key: str = Field(default="", description="Medium API key")
    medium_author_id: str = Field(default="", description="Medium author ID")
    did_api_key: str = Field(default="", description="D-ID API Key")
    discord_bot_token: str = Field(default="", description="Discord bot token")
    autopilot_bot_discord_token: str = Field(
        default="",
        description="Discord bot token for the CoPilot chat bridge. When set, "
        "the bridge enables its Discord adapter.",
    )
    autopilot_bot_discord_client_id: str = Field(
        default="",
        description="Discord application client ID for the CoPilot bot. Used "
        "to build the 'Add to server' invite URL on the Bots settings page; "
        "the bot itself doesn't need it.",
    )
    autopilot_bot_discord_permissions: str = Field(
        default="",
        description="Discord permissions bitfield for the 'Add to server' "
        "invite URL. Overrides the built-in default when non-empty.",
    )
    autopilot_bot_slack_token: str = Field(
        default="",
        description="Slack bot (xoxb-) token for the CoPilot chat bridge. When "
        "set together with the signing secret, the bridge mounts its Slack "
        "webhook adapter (Events API) on the main backend API.",
    )
    autopilot_bot_slack_signing_secret: str = Field(
        default="",
        description="Slack app signing secret — verifies inbound Slack request "
        "signatures (HMAC-SHA256). Required alongside the token to enable the "
        "Slack adapter.",
    )
    autopilot_bot_slack_client_id: str = Field(
        default="",
        description="Slack app OAuth client ID. Set together with the client "
        "secret to enable the multi-workspace 'Add to Slack' install flow; each "
        "workspace's bot token is then obtained via OAuth and stored per team.",
    )
    autopilot_bot_slack_client_secret: str = Field(
        default="",
        description="Slack app OAuth client secret — exchanged with the auth "
        "code on the install callback for a per-workspace bot token.",
    )
    autopilot_bot_telegram_token: str = Field(
        default="",
        description="Telegram bot token (from @BotFather). Set together with "
        "the webhook secret to mount the Telegram adapter on the main API.",
    )
    autopilot_bot_telegram_webhook_secret: str = Field(
        default="",
        description="Secret registered with Telegram's setWebhook; Telegram "
        "echoes it in the X-Telegram-Bot-Api-Secret-Token header and inbound "
        "updates are rejected unless it matches.",
    )
    autopilot_bot_telegram_username: str = Field(
        default="",
        description="The bot's public @username (without the @) — used to "
        "build the t.me add-to-group link on the Bots settings page.",
    )
    microsoft_client_id: str = Field(
        default="",
        description="Entra application (client) ID, shared by Microsoft "
        "integrations. Microsoft 365 Copilot device auth falls back to "
        "AutoGPT's public client ID when this is empty; set it together with "
        "the server-only client secret and tenant ID to mount the Teams bot "
        "adapter.",
    )
    microsoft_client_secret: str = Field(
        default="",
        description="Entra client secret for the shared Microsoft app, used "
        "by the Teams bot to mint outbound Bot Connector tokens.",
    )
    microsoft_tenant_id: str = Field(
        default="",
        description="Tenant the Entra app belongs to. Required for the Teams "
        "bot: single-tenant bots mint tokens against their own tenant "
        "authority, and new registrations can no longer be multi-tenant.",
    )

    smtp_server: str = Field(default="", description="SMTP server IP")
    smtp_port: str = Field(default="", description="SMTP server port")
    smtp_username: str = Field(default="", description="SMTP username")
    smtp_password: str = Field(default="", description="SMTP password")

    sentry_dsn: str = Field(default="", description="Sentry DSN")

    google_maps_api_key: str = Field(default="", description="Google Maps API Key")

    replicate_api_key: str = Field(default="", description="Replicate API Key")
    unreal_speech_api_key: str = Field(default="", description="Unreal Speech API Key")
    jina_api_key: str = Field(default="", description="Jina API Key")

    fal_api_key: str = Field(default="", description="FAL API key")
    exa_api_key: str = Field(default="", description="Exa API key")
    e2b_api_key: str = Field(default="", description="E2B API key")
    nvidia_api_key: str = Field(default="", description="Nvidia API key")
    mem0_api_key: str = Field(default="", description="Mem0 API key")
    elevenlabs_api_key: str = Field(default="", description="ElevenLabs API key")

    gemini_api_key: str = Field(
        default="",
        description="Gemini Developer API key for the onboarding voice interview "
        "(the live call and its scope classifier) and for Expert avatar "
        "generation (EXPERT_AVATAR_MODEL)",
    )
    livekit_api_key: str = Field(
        default="",
        description="LiveKit Cloud API key, which signs the onboarding voice "
        "interview's room tokens",
    )
    livekit_api_secret: str = Field(
        default="",
        description="LiveKit Cloud API secret paired with LIVEKIT_API_KEY",
    )
    voice_relay_signing_key: str = Field(
        default="",
        description="HMAC key for the onboarding voice interview's start tokens "
        "and resume tickets: the same value on rest and voice-relay, at least 32 "
        "characters. Blank turns voice interviews off.",
    )

    copilot_linear_api_key: str = Field(
        default="", description="Linear API key for system-level operations"
    )
    linear_feature_request_project_id: str = Field(
        default="",
        description="Linear project ID where feature requests are tracked",
    )
    linear_feature_request_team_id: str = Field(
        default="",
        description="Linear team ID used when creating feature request issues",
    )
    hubspot_client_id: str = Field(
        default="", description="Client ID of the HubSpot app used for OAuth sign-in"
    )
    hubspot_client_secret: str = Field(
        default="", description="Client secret of the HubSpot OAuth sign-in app"
    )

    linear_client_id: str = Field(default="", description="Linear client ID")
    linear_client_secret: str = Field(default="", description="Linear client secret")

    slack_mcp_client_id: str = Field(
        default="",
        description="Client ID of the Slack app used to sign in to Slack's MCP "
        "server (mcp.slack.com). Slack does not support dynamic client "
        "registration, so MCP sign-in to Slack is unavailable until this is set.",
    )
    slack_mcp_client_secret: str = Field(
        default="", description="Client secret of the Slack MCP sign-in app"
    )
    hubspot_mcp_client_id: str = Field(
        default="",
        description="Client ID of the HubSpot MCP auth app used to sign in to "
        "HubSpot's MCP server (mcp.hubspot.com). HubSpot does not support "
        "dynamic client registration, so MCP sign-in to HubSpot is unavailable "
        "until this is set.",
    )
    hubspot_mcp_client_secret: str = Field(
        default="", description="Client secret of the HubSpot MCP auth app"
    )

    todoist_client_id: str = Field(default="", description="Todoist client ID")
    todoist_client_secret: str = Field(default="", description="Todoist client secret")

    quickbooks_client_id: str = Field(
        default="", description="Intuit app client ID for QuickBooks Online"
    )
    quickbooks_client_secret: str = Field(
        default="", description="Intuit app client secret for QuickBooks Online"
    )

    stripe_api_key: str = Field(default="", description="Stripe API Key")
    stripe_webhook_secret: str = Field(default="", description="Stripe Webhook Secret")

    screenshotone_api_key: str = Field(default="", description="ScreenshotOne API Key")

    tally_api_key: str = Field(
        default="",
        description="Tally API key for form submission lookup on signup",
    )
    tally_form_id: str = Field(
        default="npGe0q",
        description="Tally form ID for signup business understanding form",
    )

    apollo_api_key: str = Field(default="", description="Apollo API Key")
    smartlead_api_key: str = Field(default="", description="SmartLead API Key")
    zerobounce_api_key: str = Field(default="", description="ZeroBounce API Key")
    enrichlayer_api_key: str = Field(default="", description="Enrichlayer API Key")

    # AutoMod API credentials
    automod_api_key: str = Field(default="", description="AutoMod API key")

    agentmail_api_key: str = Field(default="", description="AgentMail API Key")

    ayrshare_api_key: str = Field(default="", description="Ayrshare API Key")
    ayrshare_jwt_key: str = Field(default="", description="Ayrshare private Key")

    # PostHog analytics
    posthog_api_key: str = Field(default="", description="PostHog API key")
    posthog_host: str = Field(
        default="https://eu.i.posthog.com", description="PostHog host URL"
    )
    posthog_secret_key: str = Field(
        default="",
        description="PostHog Feature Flags Secure API Key (project settings > "
        "Feature Flags), for local flag evaluation; without it flag reads fall back "
        "to a remote /flags call. A personal API key also works, but PostHog is "
        "deprecating that use.",
    )
    # PostHog Prompts (backend/util/posthog_prompts.py)
    posthog_prompts_api_key: str = Field(
        default="",
        description="PostHog personal API key (phx_...) with only the "
        "llm_prompt:read scope, for reading the AutoPilot and onboarding prompts; "
        "best created on a dedicated service member. Without it the prompts in "
        "code are used.",
    )
    posthog_prompts_project_api_key: str = Field(
        default="",
        description="Project API key (phc_...) of the PostHog project the prompts "
        "are read from. Defaults to POSTHOG_API_KEY; set it to read another "
        "project's prompts, e.g. prod's from dev.",
    )
    posthog_prompts_host: str = Field(
        default="https://eu.posthog.com",
        description="PostHog app host the prompts are read from (not the "
        "ingestion host)",
    )
    # Account deletion removes the PostHog person through the private API,
    # which the project key above cannot call.
    posthog_personal_api_key: str = Field(
        default="",
        description="PostHog personal API key with the person:write scope, used "
        "only to delete a deleted account's person. Blank stops the erasure "
        "at that step, with the request left open, unless 'posthog' is in "
        "ACCOUNT_ERASURE_UNUSED_SERVICES.",
    )
    posthog_project_id: str = Field(
        default="", description="PostHog project ID the persons live in"
    )
    posthog_app_host: str = Field(
        default="https://eu.posthog.com",
        description="PostHog private API host (not the i. ingestion host)",
    )

    # Add more secret fields as needed
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
    )


class Settings(BaseModel):
    config: Config = Config()
    secrets: Secrets = Secrets()

    def save(self) -> None:
        # Save updated config to JSON file
        if self.config.updated_fields:
            config_to_save = self.config.get_updates()
            config_path = os.path.join(get_data_path(), "config.json")
            if os.path.exists(config_path):
                with open(config_path, "r+") as f:
                    existing_config: Dict[str, Any] = json.load(f)
                    existing_config.update(config_to_save)
                    f.seek(0)
                    json.dump(existing_config, f, indent=2)
                    f.truncate()
            else:
                with open(config_path, "w") as f:
                    json.dump(config_to_save, f, indent=2)
            self.config.clear_updates()
