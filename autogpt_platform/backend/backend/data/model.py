from __future__ import annotations

import base64
import enum
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from json import JSONDecodeError
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    ClassVar,
    Generic,
    Literal,
    Optional,
    TypeVar,
    cast,
    get_args,
)
from uuid import uuid4
from zoneinfo import ZoneInfo

from prisma.enums import BriefingFrequency, CreditTransactionType, SubscriptionTier
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    SecretStr,
    TypeAdapter,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core import (
    CoreSchema,
    PydanticUndefined,
    PydanticUndefinedType,
    ValidationError,
    core_schema,
)

from backend.data.credential_scope import ServerTarget, scope_rule
from backend.data.onboarding_steps import OnboardingStep
from backend.data.onboarding_wizard import OnboardingWizardProgress
from backend.integrations.providers import ProviderName, canonical_provider
from backend.util.exceptions import CredentialsExpiredError, ExecutionFailureReason
from backend.util.json import loads as json_loads
from backend.util.request import parse_url
from backend.util.settings import Secrets

# Type alias for any provider name (including custom ones)
AnyProviderName = str  # Will be validated as ProviderName at runtime
USER_TIMEZONE_NOT_SET = "not-set"


class User(BaseModel):
    """Application-layer User model with snake_case convention."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
    )

    id: str = Field(..., description="User ID")
    email: str = Field(..., description="User email address")
    email_verified: bool = Field(default=True, description="Whether email is verified")
    name: Optional[str] = Field(None, description="User display name")
    created_at: datetime = Field(..., description="When user was created")
    updated_at: datetime = Field(..., description="When user was last updated")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="User metadata as dict"
    )
    integrations: str = Field(default="", description="Encrypted integrations data")
    stripe_customer_id: Optional[str] = Field(None, description="Stripe customer ID")
    top_up_config: Optional["AutoTopUpConfig"] = Field(
        None, description="Top up configuration"
    )
    subscription_tier: SubscriptionTier = Field(
        default=SubscriptionTier.NO_TIER, description="User subscription tier"
    )

    # Notification preferences: the volume knob, not a checkbox list.
    max_emails_per_day: int = Field(default=3, description="Maximum emails per day")
    briefing_frequency: BriefingFrequency = Field(
        default=BriefingFrequency.WEEKLY,
        description="How often the Briefing digest is delivered (OFF = alerts only)",
    )
    alerts_enabled: bool = Field(
        default=True, description="Send Alerts when something is blocked on the user"
    )
    notify_on_store_verdict: bool = Field(
        default=True, description="Notify when a store submission is reviewed"
    )

    # User timezone for scheduling and time display
    timezone: str = Field(
        default=USER_TIMEZONE_NOT_SET,
        description="User timezone (IANA timezone identifier or 'not-set')",
    )

    # Consent captured at signup (see record_signup_consent).
    terms_accepted_at: Optional[datetime] = Field(
        None, description="When the user accepted the terms and privacy policy"
    )
    terms_version: Optional[str] = Field(
        None, description="Version of the terms and privacy policy accepted"
    )
    marketing_opt_out_at: Optional[datetime] = Field(
        None, description="When the user opted out of marketing email"
    )
    marketing_opt_out_source: Optional[str] = Field(
        None, description="Where the marketing opt-out came from"
    )

    # Default Otto connection for chats nobody routed explicitly. Kept as
    # plain strings here: the data layer stores the choice, the copilot layer
    # decides what a given value means (and treats one it doesn't recognise as
    # "automatic", so a value written by a newer server can't break an older one).
    default_chat_auth_provider: Optional[str] = Field(
        None, description="Saved default chat transport, or None for automatic"
    )
    default_chat_credential_id: Optional[str] = Field(
        None, description="Credential backing the saved default chat transport"
    )

    @classmethod
    def from_db(cls, prisma_user: "PrismaUser") -> "User":
        """Convert a database User object to application User model."""
        # Handle metadata field - convert from JSON string or dict to dict
        metadata = {}
        if prisma_user.metadata:
            if isinstance(prisma_user.metadata, str):
                try:
                    metadata = json_loads(prisma_user.metadata)
                except (JSONDecodeError, TypeError):
                    metadata = {}
            elif isinstance(prisma_user.metadata, dict):
                metadata = prisma_user.metadata

        # Handle topUpConfig field
        top_up_config = None
        if prisma_user.topUpConfig:
            if isinstance(prisma_user.topUpConfig, str):
                try:
                    config_dict = json_loads(prisma_user.topUpConfig)
                    top_up_config = AutoTopUpConfig.model_validate(config_dict)
                except (JSONDecodeError, TypeError, ValueError):
                    top_up_config = None
            elif isinstance(prisma_user.topUpConfig, dict):
                try:
                    top_up_config = AutoTopUpConfig.model_validate(
                        prisma_user.topUpConfig
                    )
                except ValueError:
                    top_up_config = None

        return cls(
            id=prisma_user.id,
            email=prisma_user.email,
            email_verified=prisma_user.emailVerified or True,
            name=prisma_user.name,
            created_at=prisma_user.createdAt,
            updated_at=prisma_user.updatedAt,
            metadata=metadata,
            integrations=prisma_user.integrations or "",
            stripe_customer_id=prisma_user.stripeCustomerId,
            top_up_config=top_up_config,
            subscription_tier=prisma_user.subscriptionTier or SubscriptionTier.NO_TIER,
            max_emails_per_day=prisma_user.maxEmailsPerDay,
            briefing_frequency=BriefingFrequency(prisma_user.briefingFrequency),
            alerts_enabled=prisma_user.alertsEnabled,
            notify_on_store_verdict=prisma_user.notifyOnStoreVerdict,
            timezone=prisma_user.timezone or USER_TIMEZONE_NOT_SET,
            terms_accepted_at=prisma_user.termsAcceptedAt,
            terms_version=prisma_user.termsVersion,
            marketing_opt_out_at=prisma_user.marketingOptOutAt,
            marketing_opt_out_source=prisma_user.marketingOptOutSource,
            default_chat_auth_provider=prisma_user.defaultChatAuthProvider,
            default_chat_credential_id=prisma_user.defaultChatCredentialId,
        )


if TYPE_CHECKING:
    from prisma.models import User as PrismaUser


T = TypeVar("T")
logger = logging.getLogger(__name__)


GraphInput = dict[str, Any]


class BlockSecret:
    def __init__(self, key: Optional[str] = None, value: Optional[str] = None):
        if value is not None:
            trimmed_value = value.strip()
            if value != trimmed_value:
                logger.debug(BlockSecret.TRIMMING_VALUE_MSG)
            self._value = trimmed_value
            return

        self._value = self.__get_secret(key)
        if self._value is None:
            raise ValueError(f"Secret {key} not found.")
        trimmed_value = self._value.strip()
        if self._value != trimmed_value:
            logger.debug(BlockSecret.TRIMMING_VALUE_MSG)
        self._value = trimmed_value

    TRIMMING_VALUE_MSG: ClassVar[str] = "Provided secret value got trimmed."
    STR: ClassVar[str] = "<secret>"
    SECRETS: ClassVar[Secrets] = Secrets()

    def __repr__(self):
        return BlockSecret.STR

    def __str__(self):
        return BlockSecret.STR

    @staticmethod
    def __get_secret(key: str | None):
        if not key or not hasattr(BlockSecret.SECRETS, key):
            return None
        return getattr(BlockSecret.SECRETS, key)

    def get_secret_value(self):
        trimmed_value = str(self._value).strip()
        if self._value != trimmed_value:
            logger.info(BlockSecret.TRIMMING_VALUE_MSG)
        return trimmed_value

    @classmethod
    def parse_value(cls, value: Any) -> BlockSecret:
        if isinstance(value, BlockSecret):
            return value
        return BlockSecret(value=value)

    @classmethod
    def __get_pydantic_json_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> dict[str, Any]:
        return {
            "type": "string",
        }

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        validate_fun = core_schema.no_info_plain_validator_function(cls.parse_value)
        return core_schema.json_or_python_schema(
            json_schema=validate_fun,
            python_schema=validate_fun,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda val: BlockSecret.STR
            ),
        )


def SecretField(
    value: Optional[str] = None,
    key: Optional[str] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    placeholder: Optional[str] = None,
    **kwargs,
) -> BlockSecret:
    return SchemaField(
        BlockSecret(key=key, value=value),
        title=title,
        description=description,
        placeholder=placeholder,
        secret=True,
        **kwargs,
    )


def SchemaField(
    default: T | PydanticUndefinedType = PydanticUndefined,
    *args,
    default_factory: Optional[Callable[[], T]] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    placeholder: Optional[str] = None,
    advanced: Optional[bool] = None,
    secret: bool = False,
    exclude: bool = False,
    hidden: Optional[bool] = None,
    depends_on: Optional[list[str]] = None,
    ge: Optional[float] = None,
    le: Optional[float] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    discriminator: Optional[str] = None,
    format: Optional[str] = None,
    json_schema_extra: Optional[dict[str, Any]] = None,
) -> T:
    if default is PydanticUndefined and default_factory is None:
        advanced = False
    elif advanced is None:
        advanced = True

    json_schema_extra = {
        k: v
        for k, v in {
            "placeholder": placeholder,
            "secret": secret,
            "advanced": advanced,
            "hidden": hidden,
            "depends_on": depends_on,
            "format": format,
            **(json_schema_extra or {}),
        }.items()
        if v is not None
    }

    return Field(
        default,
        *args,
        default_factory=default_factory,
        title=title,
        description=description,
        exclude=exclude,
        ge=ge,
        le=le,
        min_length=min_length,
        max_length=max_length,
        discriminator=discriminator,
        json_schema_extra=json_schema_extra,
    )  # type: ignore


# SDK default credentials use IDs like "{provider}-default" (set in sdk/builder.py).
# They must never be exposed to users via the API.
SDK_DEFAULT_SUFFIX = "-default"


def is_sdk_default(cred_id: str) -> bool:
    return cred_id.endswith(SDK_DEFAULT_SUFFIX)


# An SDK default credential holds the operator's own key. Blocks may run on one
# only for the providers listed here: stateless, metered APIs where the key keeps
# no objects that belong to a user. Graph save, graph validation and credential
# lookup refuse every other "{provider}-default".
RUNNABLE_SDK_DEFAULT_PROVIDERS: frozenset[str] = frozenset(
    {
        "anysearch",
        "bannerbear",
        "dataforb2b",
        "dataforseo",
        "firecrawl",
        "parallel",
        "stagehand",
        "tavily",
        "wolfram",
    }
)


def is_refused_sdk_default(cred_id: str) -> bool:
    if not is_sdk_default(cred_id):
        return False
    return (
        cred_id.removesuffix(SDK_DEFAULT_SUFFIX) not in RUNNABLE_SDK_DEFAULT_PROVIDERS
    )


def sdk_default_refused_message(cred_id: str) -> str:
    provider = provider_label(cred_id.removesuffix(SDK_DEFAULT_SUFFIX))
    return (
        f"The platform's shared {provider} key can't be used here. "
        f"Connect your own {provider} credentials and select them instead."
    )


# A managed credential the platform pays for, such as AgentMail's per-user pod
# key, has an ID like "{provider}-managed-{uuid}". Billing reads the ID alone,
# without loading the credential or trusting its provider string (legacy rows
# can carry "ProviderName.AGENT_MAIL"), so these runs are priced like the
# platform's own keys while a key the user connected stays free. Ayrshare's managed key is
# not listed: its blocks charge per post whichever key they run on.
PLATFORM_FUNDED_MANAGED_PROVIDERS: frozenset[str] = frozenset({"agent_mail"})
_MANAGED_ID_INFIX = "-managed-"

# Set on each credentials input before cost filters are matched (see
# `backend.executor.utils`), from the credential ID, never from the input.
PLATFORM_FUNDED_COST_KEY = "platform_funded"


def platform_funded_managed_id(provider: str) -> str:
    if provider not in PLATFORM_FUNDED_MANAGED_PROVIDERS:
        raise ValueError(f"{provider} has no platform-funded managed credential")
    return f"{provider}{_MANAGED_ID_INFIX}{uuid4()}"


def is_platform_funded_managed(cred_id: str) -> bool:
    return any(
        cred_id.startswith(f"{provider}{_MANAGED_ID_INFIX}")
        for provider in PLATFORM_FUNDED_MANAGED_PROVIDERS
    )


def provider_label(provider: str) -> str:
    """The name people know a provider by, for messages about its shared key."""
    return _PROVIDER_LABELS.get(provider, provider)


_PROVIDER_LABELS: dict[str, str] = {
    "agent_mail": "AgentMail",
    "airtable": "Airtable",
    "allquiet": "All Quiet",
    "baas": "Meeting BaaS",
    "exa": "Exa",
    "linear": "Linear",
    "rmfg": "RMFG",
    "smartlead": "SmartLead",
}


class _BaseCredentials(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    provider: str
    title: Optional[str] = None
    is_managed: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Rows saved under Python 3.13 carry "ProviderName.X"; every reader sees one form.
    @field_validator("provider", mode="before")
    @classmethod
    def _canonical_provider(cls, provider: Any) -> Any:
        return canonical_provider(provider) if isinstance(provider, str) else provider

    @field_serializer("*")
    def dump_secret_strings(value: Any, _info):
        if isinstance(value, SecretStr):
            return value.get_secret_value()
        return value


OAuthRefreshStrategy = Literal["oauth_handler", "provider_runtime"]


class OAuth2Credentials(_BaseCredentials):
    type: Literal["oauth2"] = "oauth2"
    username: Optional[str] = None
    """Username of the third-party service user that these credentials belong to"""
    access_token: SecretStr
    access_token_expires_at: Optional[int] = None
    """Unix timestamp (seconds) indicating when the access token expires (if at all)"""
    refresh_token: Optional[SecretStr] = None
    refresh_token_expires_at: Optional[int] = None
    """Unix timestamp (seconds) indicating when the refresh token expires (if at all)"""
    scopes: list[str]
    refresh_strategy: OAuthRefreshStrategy = "oauth_handler"
    provider_state: Optional[SecretStr] = None
    provider_state_version: Optional[int] = None

    def auth_header(self) -> str:
        return f"Bearer {self.access_token.get_secret_value()}"


class APIKeyCredentials(_BaseCredentials):
    type: Literal["api_key"] = "api_key"
    api_key: SecretStr
    expires_at: Optional[int] = Field(
        default=None,
        description="Unix timestamp (seconds) indicating when the API key expires (if at all)",
    )
    """Unix timestamp (seconds) indicating when the API key expires (if at all)"""

    def is_expired(self, now: int | None = None) -> bool:
        """Whether ``expires_at`` is at or before *now* (default: the current time)."""
        if self.expires_at is None:
            return False
        return self.expires_at <= (int(time.time()) if now is None else now)

    def expired_error(self, user_timezone: str = "UTC") -> CredentialsExpiredError:
        """Dated in *user_timezone* (an IANA name), so its owner reads the day
        they picked; in UTC when that zone is unknown."""
        try:
            zone = ZoneInfo(user_timezone)
        # Not a zone name, not one we know, or a folder of zones.
        except (KeyError, ValueError, OSError):
            zone = ZoneInfo("UTC")
        # Clamped: a key stored with a far-past expiry still gets this message.
        expired_on = datetime.fromtimestamp(max(self.expires_at or 0, 0), zone)
        name = f" '{self.title}'" if self.title else ""
        return CredentialsExpiredError(
            f"API key{name} expired on {expired_on:%Y-%m-%d %H:%M %Z}. Add a new key."
        )

    def auth_header(self) -> str:
        # Linear API keys should not have Bearer prefix
        if self.provider == "linear":
            return self.api_key.get_secret_value()
        return f"Bearer {self.api_key.get_secret_value()}"


class UserPasswordCredentials(_BaseCredentials):
    type: Literal["user_password"] = "user_password"
    username: SecretStr
    password: SecretStr
    scope: str | None = Field(
        default=None,
        description="What this login may be used for, as a URI whose meaning "
        "depends on the provider: smtp://host[:port] for SMTP, or the engine's "
        "scheme (postgresql://, mysql://, mssql://) and host[:port] for a "
        "database. None for a login saved before scopes existed.",
    )

    def auth_header(self) -> str:
        # Converting the string to bytes using encode()
        # Base64 encoding it with base64.b64encode()
        # Converting the resulting bytes back to a string with decode()
        return f"Basic {base64.b64encode(f'{self.username.get_secret_value()}:{self.password.get_secret_value()}'.encode()).decode()}"

    def matches_scope(self, target: ServerTarget) -> bool:
        """Whether this login may be sent to `target`, the exact server a block
        is about to connect to, by the rule of the login's provider. A login with
        no scope, or for a provider with no scope rule, matches nothing."""
        rule = scope_rule(self.provider)
        if self.scope is None or rule is None:
            return False
        return rule.matches(self.scope, target)


class HostScopedCredentials(_BaseCredentials):
    type: Literal["host_scoped"] = "host_scoped"
    host: str = Field(description="The host/URI pattern to match against request URLs")
    headers: dict[str, SecretStr] = Field(
        description="Key-value header map to add to matching requests",
        default_factory=dict,
    )

    def _extract_headers(self, headers: dict[str, SecretStr]) -> dict[str, str]:
        """Helper to extract secret values from headers."""
        return {key: value.get_secret_value() for key, value in headers.items()}

    @field_serializer("headers")
    def serialize_headers(self, headers: dict[str, SecretStr]) -> dict[str, str]:
        """Serialize headers by extracting secret values."""
        return self._extract_headers(headers)

    def get_headers_dict(self) -> dict[str, str]:
        """Get headers with secret values extracted.

        A caller sending them also passes their names to
        ``Requests(sensitive_headers=...)``, so a cross-origin redirect drops them.
        """
        return self._extract_headers(self.headers)

    def auth_header(self) -> str:
        """Get authorization header for backward compatibility."""
        auth_headers = self.get_headers_dict()
        if "Authorization" in auth_headers:
            return auth_headers["Authorization"]
        return ""

    def matches_url(self, url: str) -> bool:
        """Check if this credential should be applied to the given URL."""

        request_host, request_port = _extract_host_from_url(url)
        cred_scope_host, cred_scope_port = _extract_host_from_url(self.host)
        if not request_host:
            return False

        # If a port is specified in credential host, the request host port must match
        if cred_scope_port is not None and request_port != cred_scope_port:
            return False
        # Non-standard ports are only allowed if explicitly specified in credential host
        elif cred_scope_port is None and request_port not in (80, 443, None):
            return False

        # Simple host matching
        if cred_scope_host == request_host:
            return True

        # Support wildcard matching (e.g., "*.example.com" matches "api.example.com")
        if cred_scope_host.startswith("*."):
            domain = cred_scope_host[2:]  # Remove "*."
            return request_host.endswith(f".{domain}") or request_host == domain

        return False


Credentials = Annotated[
    OAuth2Credentials
    | APIKeyCredentials
    | UserPasswordCredentials
    | HostScopedCredentials,
    Field(discriminator="type"),
]

# For validating a bare Credentials union outside a parent model (e.g.
# decrypted IntegrationCredential row payloads).
CREDENTIALS_ADAPTER: TypeAdapter[Credentials] = TypeAdapter(Credentials)


def bare_token(credentials: Credentials) -> str | None:
    """The one token *credentials* authenticate with, None for a kind that has none.
    What puts a token into a sandbox's requests and what removes it from the answers
    both ask here, so a kind added for the one counts for the other."""
    if isinstance(credentials, OAuth2Credentials):
        return credentials.access_token.get_secret_value()
    if isinstance(credentials, APIKeyCredentials):
        return credentials.api_key.get_secret_value()
    return None


CredentialsType = Literal[
    "api_key", "oauth2", "user_password", "host_scoped", "device_code"
]


class OAuthState(BaseModel):
    organization_id: str | None = None
    token: str
    provider: str
    expires_at: int
    code_verifier: Optional[str] = None
    """Unix timestamp (seconds) indicating when this OAuth state expires"""
    scopes: list[str]
    credential_id: Optional[str] = None
    """If set, this OAuth flow upgrades an existing credential's scopes."""
    # Fields for external API OAuth flows
    callback_url: Optional[str] = None
    """External app's callback URL for OAuth redirect"""
    state_metadata: dict[str, Any] = Field(default_factory=dict)
    """Metadata to echo back to external app on completion"""
    initiated_by_api_key_id: Optional[str] = None
    """ID of the API key that initiated this OAuth flow"""
    server: Optional[str] = None
    """The account's server, for a provider whose sign-in lives on it (see
    backend.integrations.oauth.server_scoped); checked before it was stored."""


class UserMetadata(BaseModel):
    integration_credentials: list[Credentials] = Field(default_factory=list)
    """⚠️ Deprecated; use `UserIntegrations.credentials` instead"""
    integration_oauth_states: list[OAuthState] = Field(default_factory=list)
    """⚠️ Deprecated; use `UserIntegrations.oauth_states` instead"""


class UserIntegrations(BaseModel):
    class ManagedCredentials(BaseModel):
        """Integration credentials managed by us, rather than by the user"""

        ayrshare_profile_key: Optional[SecretStr] = None

        @field_serializer("*")
        def dump_secret_strings(value: Any, _info):
            if isinstance(value, SecretStr):
                return value.get_secret_value()
            return value

    managed_credentials: ManagedCredentials = Field(default_factory=ManagedCredentials)
    credentials: list[Credentials] = Field(default_factory=list)
    oauth_states: list[OAuthState] = Field(default_factory=list)


CP = TypeVar("CP", bound=ProviderName)
CT = TypeVar("CT", bound=CredentialsType)

# A combined workflow credential field is named after its providers, and saved
# presets and triggers hold their credentials under that name. When a block's
# choices gain a provider, the old name goes here so the field keeps it.
_AI_BLOCK_PROVIDERS = "aiml_api-anthropic-groq-llama_api-ollama-open_router-openai-v0"
_KEPT_FIELD_NAMES = {f"{_AI_BLOCK_PROVIDERS}-xai": _AI_BLOCK_PROVIDERS}


def is_credentials_field_name(field_name: str) -> bool:
    return field_name == "credentials" or field_name.endswith("_credentials")


class CredentialsMetaInput(BaseModel, Generic[CP, CT]):
    id: str
    title: Optional[str] = None
    provider: CP
    type: CT

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_provider(cls, data: Any) -> Any:
        """Fix ``ProviderName.X`` format from Python 3.13 ``str(Enum)`` bug.

        Python 3.13 changed ``str(StrEnum)`` to return ``"ClassName.MEMBER"``
        instead of the plain value.  Old stored credential references may have
        ``provider: "ProviderName.MCP"`` instead of ``"mcp"``.
        """
        if isinstance(data, dict):
            prov = data.get("provider", "")
            if isinstance(prov, str) and prov.startswith("ProviderName."):
                data = {**data, "provider": canonical_provider(prov)}
        return data

    @classmethod
    def allowed_providers(cls) -> tuple[ProviderName, ...] | None:
        return get_args(cls.model_fields["provider"].annotation)

    @classmethod
    def allowed_cred_types(cls) -> tuple[CredentialsType, ...]:
        return get_args(cls.model_fields["type"].annotation)

    @staticmethod
    def validate_credentials_field_schema(
        field_schema: dict[str, Any], field_name: str
    ):
        """Validates the schema of a credentials input field"""
        try:
            field_info = CredentialsFieldInfo[CP, CT].model_validate(field_schema)
        except ValidationError as e:
            if "Field required [type=missing" not in str(e):
                raise

            raise TypeError(
                "Field 'credentials' JSON schema lacks required extra items: "
                f"{field_schema}"
            ) from e

        providers = field_info.provider
        if (
            providers is not None
            and len(providers) > 1
            and not field_info.discriminator
        ):
            raise TypeError(
                f"Multi-provider CredentialsField '{field_name}' "
                "requires discriminator!"
            )

    @staticmethod
    def _add_json_schema_extra(schema: dict, model_class: type):
        # Use model_class for allowed_providers/cred_types
        if hasattr(model_class, "allowed_providers") and hasattr(
            model_class, "allowed_cred_types"
        ):
            allowed_providers = model_class.allowed_providers()
            # If no specific providers (None), allow any string
            if allowed_providers is None:
                schema["credentials_provider"] = ["string"]  # Allow any string provider
            else:
                schema["credentials_provider"] = allowed_providers
            schema["credentials_types"] = model_class.allowed_cred_types()
        # Do not return anything, just mutate schema in place

    model_config = ConfigDict(
        json_schema_extra=_add_json_schema_extra,  # type: ignore
    )


def _extract_host_from_url(url: str) -> tuple[str, int | None]:
    """Extract host and port from URL for grouping host-scoped credentials."""
    try:
        parsed = parse_url(url)
        return parsed.hostname or url, parsed.port
    except Exception:
        return "", None


class CredentialsFieldInfo(BaseModel, Generic[CP, CT]):
    # TODO: move discrimination mechanism out of CredentialsField (frontend + backend)
    provider: frozenset[CP] = Field(..., alias="credentials_provider")
    supported_types: frozenset[CT] = Field(..., alias="credentials_types")
    required_scopes: Optional[frozenset[str]] = Field(None, alias="credentials_scopes")
    discriminator: Optional[str] = None
    discriminator_mapping: Optional[dict[str, CP]] = None
    discriminator_type_mapping: Optional[dict[str, frozenset[CT]]] = None
    discriminator_values: set[Any] = Field(default_factory=set)
    credential_free_discriminator_values: set[Any] = Field(default_factory=set)
    is_auto_credential: bool = False
    credential_reference_only: bool = False
    input_field_name: Optional[str] = None

    @classmethod
    def combine(
        cls, *fields: tuple[CredentialsFieldInfo[CP, CT], T]
    ) -> dict[str, tuple[CredentialsFieldInfo[CP, CT], set[T]]]:
        """
        Combines multiple CredentialsFieldInfo objects into as few as possible.

        Rules:
        - Items can only be combined if they have the same supported credentials types
          and the same supported providers.
        - When combining items, the `required_scopes` of the result is a join
          of the `required_scopes` of the original items.

        Params:
            *fields: (CredentialsFieldInfo, key) objects to group and combine

        Returns:
            A sequence of tuples containing combined CredentialsFieldInfo objects and
            the set of keys of the respective original items that were grouped together.
        """
        if not fields:
            return {}

        # Group fields by their provider and supported_types
        # For HTTP host-scoped credentials, also group by host
        grouped_fields: defaultdict[
            tuple[frozenset[CP], frozenset[CT]],
            list[tuple[T, CredentialsFieldInfo[CP, CT]]],
        ] = defaultdict(list)

        for field, key in fields:
            if (
                field.discriminator
                and not field.discriminator_mapping
                and field.discriminator_values
            ):
                # URL-based discrimination (e.g. HTTP host-scoped, MCP server URL):
                # Each unique host gets its own credential entry.
                provider_prefix = next(iter(field.provider))
                # Use .value for enum types to get the plain string (e.g. "mcp" not "ProviderName.MCP")
                prefix_str = getattr(provider_prefix, "value", str(provider_prefix))
                providers = frozenset(
                    [cast(CP, prefix_str)]
                    + [
                        cast(CP, parse_url(str(value)).netloc)
                        for value in field.discriminator_values
                    ]
                )
            else:
                providers = frozenset(field.provider)

            group_key = (providers, frozenset(field.supported_types))
            grouped_fields[group_key].append((key, field))

        # Combine fields within each group
        result: dict[str, tuple[CredentialsFieldInfo[CP, CT], set[T]]] = {}

        for key, group in grouped_fields.items():
            # Start with the first field in the group
            _, combined = group[0]

            # Track the keys that were combined
            combined_keys = {key for key, _ in group}

            # Combine required_scopes from all fields in the group
            all_scopes = set()
            for _, field in group:
                if field.required_scopes:
                    all_scopes.update(field.required_scopes)

            all_discriminator_values = set()
            for _, field in group:
                all_discriminator_values.update(field.discriminator_values)

            all_credential_free_values = set()
            for _, field in group:
                all_credential_free_values.update(
                    field.credential_free_discriminator_values
                )

            # Generate the key for the combined result
            providers_key, supported_types_key = key
            providers_name = "-".join(sorted(providers_key))
            group_key = (
                _KEPT_FIELD_NAMES.get(providers_name, providers_name)
                + "_"
                + "-".join(sorted(supported_types_key))
                + "_credentials"
            )

            # Propagate is_auto_credential from the combined field.
            # All fields in a group should share the same is_auto_credential
            # value since auto and regular credentials serve different purposes.
            result[group_key] = (
                CredentialsFieldInfo[CP, CT](
                    credentials_provider=combined.provider,
                    credentials_types=combined.supported_types,
                    credentials_scopes=frozenset(all_scopes) or None,
                    discriminator=combined.discriminator,
                    discriminator_mapping=combined.discriminator_mapping,
                    discriminator_type_mapping=combined.discriminator_type_mapping,
                    discriminator_values=all_discriminator_values,
                    credential_free_discriminator_values=all_credential_free_values,
                    is_auto_credential=combined.is_auto_credential,
                    credential_reference_only=all(
                        field.credential_reference_only for _, field in group
                    ),
                    input_field_name=combined.input_field_name,
                ),
                combined_keys,
            )

        return result

    def requires_credentials(self, discriminator_value: Any) -> bool:
        """Whether this selection needs a credential at all.

        Credential-free choices are explicit so an unknown or retired
        discriminator value is not silently treated as unauthenticated.

        Callers must consult this before resolving, discriminating, or
        enforcing entitlement on a field: `discriminate()` raises on an
        unsupported value, and resolving a credential for an explicitly free
        selection can fail a run that was not going to touch that provider.
        """
        if not (self.discriminator and self.discriminator_mapping):
            return True
        if discriminator_value is None:
            return True
        return discriminator_value not in self.credential_free_discriminator_values

    def discriminate(self, discriminator_value: Any) -> CredentialsFieldInfo:
        if not (self.discriminator and self.discriminator_mapping):
            return self

        try:
            provider = self.discriminator_mapping[discriminator_value]
        except KeyError:
            raise ValueError(
                f"Model '{discriminator_value}' is not supported. "
                "It may have been deprecated. Please update your workflow configuration."
            )

        supported_types = self.supported_types
        if self.discriminator_type_mapping is not None:
            try:
                supported_types = self.discriminator_type_mapping[discriminator_value]
            except KeyError:
                raise ValueError(
                    f"Credential types for '{discriminator_value}' are not configured."
                ) from None

        return CredentialsFieldInfo(
            credentials_provider=frozenset([provider]),
            credentials_types=supported_types,
            credentials_scopes=self.required_scopes,
            discriminator=self.discriminator,
            discriminator_mapping=self.discriminator_mapping,
            discriminator_type_mapping=self.discriminator_type_mapping,
            discriminator_values=set(self.discriminator_values),
            credential_free_discriminator_values=set(
                self.credential_free_discriminator_values
            ),
            is_auto_credential=self.is_auto_credential,
            credential_reference_only=self.credential_reference_only,
            input_field_name=self.input_field_name,
        )


def CredentialsField(
    required_scopes: set[str] = set(),
    *,
    discriminator: Optional[str] = None,
    discriminator_mapping: Optional[dict[str, Any]] = None,
    discriminator_type_mapping: Optional[dict[str, Any]] = None,
    discriminator_values: Optional[set[Any]] = None,
    credential_free_discriminator_values: Optional[set[Any]] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    **kwargs,
) -> CredentialsMetaInput:
    """
    `CredentialsField` must and can only be used on fields named `credentials`.
    This is enforced by the `BlockSchema` base class.
    """

    field_schema_extra = {
        k: v
        for k, v in {
            "credentials_scopes": list(required_scopes) or None,
            "discriminator": discriminator,
            "discriminator_mapping": discriminator_mapping,
            "discriminator_type_mapping": discriminator_type_mapping,
            "discriminator_values": discriminator_values,
            "credential_free_discriminator_values": credential_free_discriminator_values,
            "credential_reference_only": kwargs.pop("credential_reference_only", None),
        }.items()
        if v is not None
    }

    # Merge any json_schema_extra passed in kwargs
    if "json_schema_extra" in kwargs:
        extra_schema = kwargs.pop("json_schema_extra")
        field_schema_extra.update(extra_schema)

    return Field(
        title=title,
        description=description,
        json_schema_extra=field_schema_extra,  # validated on BlockSchema init
        **kwargs,
    )


class ContributorDetails(BaseModel):
    name: str = Field(title="Name", description="The name of the contributor.")


class TopUpType(enum.Enum):
    AUTO = "AUTO"
    MANUAL = "MANUAL"
    UNCATEGORIZED = "UNCATEGORIZED"


class AutoTopUpConfig(BaseModel):
    amount: int
    """Amount of credits to top up."""
    threshold: int
    """Threshold to trigger auto top up."""


class UserCreditTransaction(BaseModel):
    transaction_key: str = ""
    transaction_time: datetime = datetime.min.replace(tzinfo=timezone.utc)
    transaction_type: CreditTransactionType = CreditTransactionType.USAGE
    amount: int = 0
    description: str | None = None
    usage_graph_id: str | None = None
    usage_execution_id: str | None = None
    usage_node_count: int = 0
    usage_start_time: datetime = datetime.max.replace(tzinfo=timezone.utc)
    user_id: str


class UserCreditTransactionAdminView(UserCreditTransaction):
    running_balance: int = 0
    current_balance: int = 0
    user_email: str | None = None
    reason: str | None = None
    admin_email: str | None = None
    extra_data: str | None = None


class CreditHistoryCharge(BaseModel):
    id: str
    posted_at: datetime
    amount: int
    charge_type: Literal["usage", "execution_fee", "adjustment", "transaction"]
    block_name: str | None = None
    node_execution_id: str | None = None


class CreditHistoryRelatedExecution(BaseModel):
    execution_id: str
    agent_name: str | None = None
    library_agent_id: str | None = None
    execution_available: bool = False
    amount: int | None = None


class CreditTransactionItem(UserCreditTransaction):
    id: str = ""
    usage_chat_session_id: str | None = Field(
        default=None, description="The AutoPilot chat the usage came from"
    )
    activity_type: Literal["agent_run", "copilot_tools", "block_usage", "other"] = (
        "other"
    )
    library_agent_id: str | None = None
    agent_name: str | None = None
    execution_started_at: datetime | None = None
    execution_status: str | None = None
    execution_graph_version: int | None = None
    execution_available: bool = False
    conversation_id: str | None = None
    conversation_title: str | None = None
    parent_execution_id: str | None = None
    parent_agent_name: str | None = None
    parent_library_agent_id: str | None = None
    related_executions: list[CreditHistoryRelatedExecution] = Field(
        default_factory=list
    )
    related_executions_has_more: bool = False
    usage_charge_amount: int = 0
    usage_fee_amount: int = 0
    usage_adjustment_amount: int = 0
    charges: list[CreditHistoryCharge] = Field(default_factory=list)
    charges_total_count: int = 0
    charges_truncated: bool = False
    initiated_by_user_id: str | None = Field(
        default=None, description="Whose work an organization's charge was for"
    )
    initiated_by_name: str | None = None
    initiated_by_you: bool = False
    team_id: str | None = Field(
        default=None,
        description="The team the charged work was in; none at the organization's home",
    )
    team_name: str | None = None
    team_is_private: bool = Field(
        default=False,
        description="Whether that team is private. Its name is null for a reader who "
        "can't see it.",
    )
    details_hidden: bool = Field(
        default=False,
        description="Whether what the charge was for is withheld from this reader",
    )


# Which of an organization's charges a person sees (`backend.data.spend_view`):
# their own, their teams' too, every charge, or every charge's money only.
SpendViewKind = Literal["own", "teams", "org", "billing"]


class TransactionHistory(BaseModel):
    transactions: list[CreditTransactionItem]
    next_transaction_time: datetime | None
    next_cursor: str | None = None
    snapshot_at: datetime | None = None
    view: SpendViewKind | None = Field(
        default=None,
        description="Which charges an organization's history holds for its reader",
    )


class RefundRequest(BaseModel):
    id: str
    user_id: str
    transaction_key: str
    amount: int
    reason: str
    result: str | None = None
    status: str
    created_at: datetime
    updated_at: datetime


ProviderCostType = Literal[
    "cost_usd",  # Actual USD cost reported by the provider
    "tokens",  # LLM token counts (sum of input + output)
    "characters",  # Per-character billing (TTS providers)
    "sandbox_seconds",  # Per-second compute billing (e.g. E2B)
    "walltime_seconds",  # Per-second billing incl. queue/polling
    "per_run",  # Per-API-call billing with fixed cost
    "items",  # Per-item billing (lead/organization/result count)
]


class InputBufferCheckpoint(BaseModel):
    sequence: int
    consumed: bool
    outputs_complete: bool = False


class NodeExecutionStats(BaseModel):
    """Execution statistics for a node execution."""

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
    )

    error: Optional[BaseException | str] = None
    input_buffer: InputBufferCheckpoint | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    walltime: float = 0
    cputime: float = 0
    input_size: int = 0
    output_size: int = 0
    llm_call_count: int = 0
    llm_retry_count: int = 0
    input_token_count: int = 0
    output_token_count: int = 0
    cache_read_token_count: int = 0
    cache_creation_token_count: int = 0
    # Estimated input tokens of LLM requests that reached the provider and
    # were cancelled before a reply reported their usage. Billed only when a
    # stop request ended the run (see billing.bills_stop_estimate).
    abandoned_input_token_count: int = 0
    cost: int = 0
    # Post-flight adjustment to the pre-flight ``cost`` estimate. Three writers:
    # 1. charge_reconciled_usage — dynamic cost delta (TOKENS/SECOND/ITEMS/
    #    COST_USD); can be negative when a TOKENS floor over-estimated.
    # 2. OrchestratorBlock — sub-block cost roll-up for run_block tool calls
    #    (debit already happened on the child; this is reporting-only).
    # 3. AgentExecutorBlock — sub-graph total roll-up.
    # Readers aggregating into graph_stats.cost should add this to cost.
    reconciled_cost_delta: int = 0
    extra_steps: int = 0

    provider_cost: float | None = None
    # Type of the provider-reported cost/usage captured above. When set
    # by a block, resolve_tracking honors this directly instead of
    # guessing from provider name.
    provider_cost_type: Optional[ProviderCostType] = None
    billing_mode: Optional[str] = None
    auth_provider: Optional[str] = None
    execution_path: Optional[str] = None
    # The model the run ran. An LLM block records the model it resolved when
    # the run started (Block._execute: a switched-off model's fallback from
    # its shutdown date), and billing and the cost log price and name that
    # model, whatever the date when they read it. Codex records the model its
    # provider reports. A merge keeps the first one (__iadd__).
    resolved_model: Optional[str] = None
    # Moderation fields
    cleared_inputs: Optional[dict[str, list[str]]] = None
    cleared_outputs: Optional[dict[str, list[str]]] = None

    def __iadd__(self, other: "NodeExecutionStats") -> "NodeExecutionStats":
        """Mutate this instance by adding another NodeExecutionStats.

        Avoids calling model_dump() twice per merge (called on every
        merge_stats() from ~20+ blocks); reads via getattr/vars instead.
        """
        if not isinstance(other, NodeExecutionStats):
            return NotImplemented

        for key in type(other).model_fields:
            value = getattr(other, key)
            if value is None:
                # Never overwrite an existing value with None
                continue
            current = getattr(self, key, None)
            if current is None:
                # Field doesn't exist yet or is None, just set it
                setattr(self, key, value)
            elif key == "resolved_model":
                # The run is billed for the model it started on: merging in
                # stats that name another model can't change it.
                continue
            elif isinstance(value, dict) and isinstance(current, dict):
                current.update(value)
            elif isinstance(value, (int, float)) and isinstance(current, (int, float)):
                setattr(self, key, current + value)
            elif isinstance(value, list) and isinstance(current, list):
                current.extend(value)
            else:
                setattr(self, key, value)

        return self


class GraphExecutionStats(BaseModel):
    """Execution statistics for a graph execution."""

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
    )

    error: Optional[Exception | str] = None
    failure_reason: Optional[ExecutionFailureReason] = Field(
        default=None,
        description="Structured reason for a terminal execution failure",
    )
    walltime: float = Field(
        default=0, description="Time between start and end of run (seconds)"
    )
    cputime: float = 0
    nodes_walltime: float = Field(
        default=0, description="Total node execution time (seconds)"
    )
    nodes_cputime: float = 0
    node_count: int = Field(default=0, description="Total number of node executions")
    node_error_count: int = Field(
        default=0, description="Total number of errors generated"
    )
    cost: int = Field(default=0, description="Total execution cost (cents)")
    activity_status: Optional[str] = Field(
        default=None, description="AI-generated summary of what the agent did"
    )
    correctness_score: Optional[float] = Field(
        default=None,
        description="AI-generated score (0.0-1.0) indicating how well the execution achieved its intended purpose",
    )
    is_dry_run: bool = Field(
        default=False,
        description="Whether this execution was a dry-run simulation",
    )


class UserOnboarding(BaseModel):
    userId: str
    wizardProgress: OnboardingWizardProgress | None = None
    wizardRevision: int = 0
    # Steps are typed as ``OnboardingStep`` so the API exposes a typed enum to
    # the frontend (the DB stores plain strings). The rename migration keeps
    # existing rows within the enum, and writes are validated on the completion
    # endpoint via the ``FrontendOnboardingStep`` Literal.
    completedSteps: list[OnboardingStep]
    walletShown: bool
    notified: list[OnboardingStep]
    rewardedFor: list[OnboardingStep]
    usageReason: Optional[str]
    integrations: list[str]
    otherIntegrations: Optional[str]
    selectedStoreListingVersionId: Optional[str]
    agentInput: Optional[dict[str, Any]]
    onboardingAgentExecutionId: Optional[str]
    agentRuns: int
    lastRunAt: Optional[datetime]
    consecutiveRunDays: int
