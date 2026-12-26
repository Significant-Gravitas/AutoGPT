import asyncio
import base64
import hashlib
import logging
import secrets
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from copy import copy
from datetime import datetime, timedelta, timezone
from typing import Optional

from autogpt_libs.utils.synchronize import AsyncRedisKeyedMutex
from pydantic import SecretStr

from backend.data.db import prisma
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    OAuth2Credentials,
    OAuthState,
    UserIntegrations,
    UserPasswordCredentials,
    is_platform_funded_managed,
    is_refused_sdk_default,
    is_sdk_default,
)
from backend.data.redis_client import get_redis_async
from backend.integrations.credential_scope import (
    PersonalConnectionsClosedError,
    acting_team_expert,
    credential_organization_id,
)
from backend.integrations.providers import canonical_provider
from backend.util.cache import thread_cached
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import InvalidInputError, UnreadableIntegrationsError
from backend.util.settings import Settings

settings = Settings()
logger = logging.getLogger(__name__)

# Per-account limits for stored credentials and pending sign-ins, set here
# because every route reaches the store. A real credential is a few KiB.
MAX_STORED_ITEM_BYTES = 64 * 1024
MAX_CREDENTIALS_PER_USER = 100
MAX_PENDING_OAUTH_STATES_PER_USER = 100
# The web callback page sends a sign-in whose state carries this prefix back to
# the mobile app. `token_urlsafe` never emits ".", so the prefix can't collide.
NATIVE_STATE_PREFIX = "native."


def provider_matches(stored: str, expected: str) -> bool:
    """Compare provider strings, handling Python 3.13 ``str(StrEnum)`` bug.

    OAuth states persisted with the buggy format need to match when
    ``expected`` is the canonical value (e.g. ``"mcp"``).
    """
    return stored == expected or canonical_provider(stored) == expected


# This is an overrride since ollama doesn't actually require an API key, but the creddential system enforces one be attached
ollama_credentials = APIKeyCredentials(
    id="744fdc56-071a-4761-b5a5-0af0ce10a2b5",
    provider="ollama",
    api_key=SecretStr("FAKE_API_KEY"),
    title="Use Credits for Ollama",
    expires_at=None,
)

replicate_credentials = APIKeyCredentials(
    id="6b9fc200-4726-4973-86c9-cd526f5ce5db",
    provider="replicate",
    api_key=SecretStr(settings.secrets.replicate_api_key),
    title="Use Credits for Replicate",
    expires_at=None,
)
openai_credentials = APIKeyCredentials(
    id="53c25cb8-e3ee-465c-a4d1-e75a4c899c2a",
    provider="openai",
    api_key=SecretStr(settings.secrets.openai_api_key),
    title="Use Credits for OpenAI",
    expires_at=None,
)
aiml_api_credentials = APIKeyCredentials(
    id="aad82a89-9794-4ebb-977f-d736aa5260a3",
    provider="aiml_api",
    api_key=SecretStr(settings.secrets.aiml_api_key),
    title="Use Credits for AI/ML API",
    expires_at=None,
)
anthropic_credentials = APIKeyCredentials(
    id="24e5d942-d9e3-4798-8151-90143ee55629",
    provider="anthropic",
    api_key=SecretStr(settings.secrets.anthropic_api_key),
    title="Use Credits for Anthropic",
    expires_at=None,
)
groq_credentials = APIKeyCredentials(
    id="4ec22295-8f97-4dd1-b42b-2c6957a02545",
    provider="groq",
    api_key=SecretStr(settings.secrets.groq_api_key),
    title="Use Credits for Groq",
    expires_at=None,
)
did_credentials = APIKeyCredentials(
    id="7f7b0654-c36b-4565-8fa7-9a52575dfae2",
    provider="d_id",
    api_key=SecretStr(settings.secrets.did_api_key),
    title="Use Credits for D-ID",
    expires_at=None,
)
jina_credentials = APIKeyCredentials(
    id="7f26de70-ba0d-494e-ba76-238e65e7b45f",
    provider="jina",
    api_key=SecretStr(settings.secrets.jina_api_key),
    title="Use Credits for Jina",
    expires_at=None,
)
unreal_credentials = APIKeyCredentials(
    id="66f20754-1b81-48e4-91d0-f4f0dd82145f",
    provider="unreal_speech",
    api_key=SecretStr(settings.secrets.unreal_speech_api_key),
    title="Use Credits for Unreal Speech",
    expires_at=None,
)
open_router_credentials = APIKeyCredentials(
    id="b5a0e27d-0c98-4df3-a4b9-10193e1f3c40",
    provider="open_router",
    api_key=SecretStr(settings.secrets.open_router_api_key),
    title="Use Credits for Open Router",
    expires_at=None,
)
fal_credentials = APIKeyCredentials(
    id="6c0f5bd0-9008-4638-9d79-4b40b631803e",
    provider="fal",
    api_key=SecretStr(settings.secrets.fal_api_key),
    title="Use Credits for FAL",
    expires_at=None,
)
exa_credentials = APIKeyCredentials(
    id="96153e04-9c6c-4486-895f-5bb683b1ecec",
    provider="exa",
    api_key=SecretStr(settings.secrets.exa_api_key),
    title="Use Credits for Exa search",
    expires_at=None,
)
e2b_credentials = APIKeyCredentials(
    id="78d19fd7-4d59-4a16-8277-3ce310acf2b7",
    provider="e2b",
    api_key=SecretStr(settings.secrets.e2b_api_key),
    title="Use Credits for E2B",
    expires_at=None,
)
nvidia_credentials = APIKeyCredentials(
    id="96b83908-2789-4dec-9968-18f0ece4ceb3",
    provider="nvidia",
    api_key=SecretStr(settings.secrets.nvidia_api_key),
    title="Use Credits for Nvidia",
    expires_at=None,
)
screenshotone_credentials = APIKeyCredentials(
    id="3b1bdd16-8818-4bc2-8cbb-b23f9a3439ed",
    provider="screenshotone",
    api_key=SecretStr(settings.secrets.screenshotone_api_key),
    title="Use Credits for ScreenshotOne",
    expires_at=None,
)
mem0_credentials = APIKeyCredentials(
    id="ed55ac19-356e-4243-a6cb-bc599e9b716f",
    provider="mem0",
    api_key=SecretStr(settings.secrets.mem0_api_key),
    title="Use Credits for Mem0",
    expires_at=None,
)

apollo_credentials = APIKeyCredentials(
    id="544c62b5-1d0f-4156-8fb4-9525f11656eb",
    provider="apollo",
    api_key=SecretStr(settings.secrets.apollo_api_key),
    title="Use Credits for Apollo",
    expires_at=None,
)

smartlead_credentials = APIKeyCredentials(
    id="3bcdbda3-84a3-46af-8fdb-bfd2472298b8",
    provider="smartlead",
    api_key=SecretStr(settings.secrets.smartlead_api_key),
    title="Use Credits for SmartLead",
    expires_at=None,
)

google_maps_credentials = APIKeyCredentials(
    id="9aa1bde0-4947-4a70-a20c-84daa3850d52",
    provider="google_maps",
    api_key=SecretStr(settings.secrets.google_maps_api_key),
    title="Use Credits for Google Maps",
    expires_at=None,
)

zerobounce_credentials = APIKeyCredentials(
    id="63a6e279-2dc2-448e-bf57-85776f7176dc",
    provider="zerobounce",
    api_key=SecretStr(settings.secrets.zerobounce_api_key),
    title="Use Credits for ZeroBounce",
    expires_at=None,
)

enrichlayer_credentials = APIKeyCredentials(
    id="d9fce73a-6c1d-4e8b-ba2e-12a456789def",
    provider="enrichlayer",
    api_key=SecretStr(settings.secrets.enrichlayer_api_key),
    title="Use Credits for Enrichlayer",
    expires_at=None,
)


llama_api_credentials = APIKeyCredentials(
    id="d44045af-1c33-4833-9e19-752313214de2",
    provider="llama_api",
    api_key=SecretStr(settings.secrets.llama_api_key),
    title="Use Credits for Llama API",
    expires_at=None,
)

v0_credentials = APIKeyCredentials(
    id="c4e6d1a0-3b5f-4789-a8e2-9b123456789f",
    provider="v0",
    api_key=SecretStr(settings.secrets.v0_api_key),
    title="Use Credits for v0 by Vercel",
    expires_at=None,
)

webshare_proxy_credentials = UserPasswordCredentials(
    id="a5b3c7d9-2e4f-4a6b-8c1d-9e0f1a2b3c4d",
    provider="webshare_proxy",
    username=SecretStr(settings.secrets.webshare_proxy_username),
    password=SecretStr(settings.secrets.webshare_proxy_password),
    title="Use Credits for Webshare Proxy",
)

openweathermap_credentials = APIKeyCredentials(
    id="8b3d4e5f-6a7b-8c9d-0e1f-2a3b4c5d6e7f",
    provider="openweathermap",
    api_key=SecretStr(settings.secrets.openweathermap_api_key),
    title="Use Credits for OpenWeatherMap",
    expires_at=None,
)

elevenlabs_credentials = APIKeyCredentials(
    id="f4a8b6c2-3d1e-4f5a-9b8c-7d6e5f4a3b2c",
    provider="elevenlabs",
    api_key=SecretStr(settings.secrets.elevenlabs_api_key),
    title="Use Credits for ElevenLabs",
    expires_at=None,
)

DEFAULT_CREDENTIALS = [
    ollama_credentials,
    replicate_credentials,
    openai_credentials,
    aiml_api_credentials,
    anthropic_credentials,
    groq_credentials,
    did_credentials,
    jina_credentials,
    unreal_credentials,
    open_router_credentials,
    enrichlayer_credentials,
    fal_credentials,
    exa_credentials,
    e2b_credentials,
    mem0_credentials,
    nvidia_credentials,
    screenshotone_credentials,
    apollo_credentials,
    smartlead_credentials,
    zerobounce_credentials,
    google_maps_credentials,
    llama_api_credentials,
    v0_credentials,
    webshare_proxy_credentials,
    openweathermap_credentials,
    elevenlabs_credentials,
]


# The platform's own keys come from two places. The list above predates the
# block SDK; providers built with the SDK register theirs through
# ``ProviderBuilder.with_api_key`` as ``"{provider}-default"`` (see
# ``backend.sdk.registry``). Both are the platform's key, billed in credits, and
# must behave the same everywhere: ask "is this ours?" with
# ``is_system_credential`` / ``is_system_provider``, never with these sets.
SYSTEM_CREDENTIAL_IDS = {cred.id for cred in DEFAULT_CREDENTIALS}

# Set of providers that have built-in system credentials available
SYSTEM_PROVIDERS = {cred.provider for cred in DEFAULT_CREDENTIALS}

# The platform's own keys that it no longer supplies, with what to do instead.
# Saved nodes can still name one, and a run says this rather than "unknown
# credentials".
RETIRED_SYSTEM_CREDENTIALS: dict[str, str] = {
    # Ideogram: users bring their own key; images on credits run on Replicate.
    "760f84fc-b270-42de-91f6-08efe1b512d0": (
        "Ideogram can no longer run on credits. Connect your own Ideogram API "
        "key, or use the AI Image Generator block to create images with credits."
    ),
}


def retired_system_credential_message(credential_id: str) -> str | None:
    """What to tell the user whose saved node names a retired platform key."""
    return RETIRED_SYSTEM_CREDENTIALS.get(credential_id)


def is_system_credential(credential_id: str) -> bool:
    """Whether this is one of the platform's own keys rather than a user's.

    True for the built-in system credentials and for the SDK default key of a
    provider whose shared key may run (Firecrawl, DataForSEO, Tavily and the
    rest of ``RUNNABLE_SDK_DEFAULT_PROVIDERS``). An SDK default for any other
    provider is refused wherever it is used, so it is not one of ours to offer.
    """
    return credential_id in SYSTEM_CREDENTIAL_IDS or (
        is_sdk_default(credential_id) and not is_refused_sdk_default(credential_id)
    )


def system_providers() -> set[str]:
    """Providers the platform supplies a usable key for."""
    from backend.sdk.registry import AutoRegistry

    return SYSTEM_PROVIDERS | {
        str(getattr(cred.provider, "value", cred.provider))
        for cred in AutoRegistry.get_all_credentials()
        if is_system_credential(cred.id)
    }


def is_system_provider(provider: str) -> bool:
    """Check if a provider has system-managed credentials available."""
    return provider in system_providers()


class IntegrationCredentialsStore:
    def __init__(self):
        self._organization_id: str | None = None
        self._scope_bound = False

    @property
    def organization_id(self) -> str | None:
        return (
            self._organization_id if self._scope_bound else credential_organization_id()
        )

    def scoped(self, organization_id: str | None) -> "IntegrationCredentialsStore":
        store = copy(self)
        store._organization_id = organization_id
        store._scope_bound = True
        return store

    @thread_cached
    async def locks(self) -> AsyncRedisKeyedMutex:
        # Per-thread: copilot executor runs worker threads with separate event
        # loops; AsyncRedisKeyedMutex's internal asyncio.Lock is bound to the
        # loop it was created on.
        return AsyncRedisKeyedMutex(await get_redis_async())

    @property
    def db_manager(self):
        """Every read and write of somebody's own connections goes through
        here, so none is made for a team's expert.

        Raises:
            PersonalConnectionsClosedError: the work is a team's expert's.
        """
        if acting_team_expert() is not None:
            raise PersonalConnectionsClosedError()
        if prisma.is_connected():
            from backend.data import user

            return user
        else:
            from backend.util.clients import get_database_manager_async_client

            return get_database_manager_async_client()

    # =============== USER-MANAGED CREDENTIALS =============== #

    async def _get_persisted_user_creds_unlocked(
        self, user_id: str
    ) -> list[Credentials]:
        """Return only the persisted (user-stored) credentials — no side effects.

        Reads the IntegrationCredential table (source of truth since the
        blob→table migration; the UserIntegrations blob is retained only
        as a rollback artifact).

        Reads may call this without the lock. A writer must call it under
        ``locked_user_integrations(user_id)``, so the list it writes back
        can't drop a concurrent write.
        """
        return list(
            await self.db_manager.get_user_credentials(
                user_id=user_id, organization_id=self.organization_id
            )
        )

    async def add_creds(self, user_id: str, credentials: Credentials) -> None:
        check_storable_size(credentials)
        if credentials.is_managed:
            # Managed credentials are written only by `add_managed_credential`.
            raise InvalidInputError("Only user-owned credentials can be added")
        if is_platform_funded_managed(credentials.id):
            raise InvalidInputError("Cannot create credentials with a reserved ID")
        async with await self.locked_user_integrations(user_id):
            # Check system/managed IDs without triggering provisioning
            if is_system_credential(credentials.id):
                raise ValueError(
                    f"Can not re-create existing credentials #{credentials.id} "
                    f"for user #{user_id}"
                )
            persisted = await self._get_persisted_user_creds_unlocked(user_id)
            if any(c.id == credentials.id for c in persisted):
                raise ValueError(
                    f"Can not re-create existing credentials #{credentials.id} "
                    f"for user #{user_id}"
                )
            _check_credential_count(persisted)
            await self._set_user_integration_creds(user_id, [*persisted, credentials])

    async def get_all_creds(self, user_id: str) -> list[Credentials]:
        """Return all credentials for *user_id*, without taking the lock.

        A full-list replace commits in one transaction, so a read sees the
        list from before it or after it, never a mix of the two. Taking
        the lock here would queue a page load's concurrent reads behind each
        other and behind every write or token refresh for the user.
        """
        all_credentials = await self._get_persisted_user_creds_unlocked(user_id)

        # These will always be added
        all_credentials.append(ollama_credentials)

        # These will only be added if the API key is set
        if settings.secrets.groq_api_key:
            all_credentials.append(groq_credentials)
        if settings.secrets.replicate_api_key:
            all_credentials.append(replicate_credentials)
        if settings.secrets.openai_api_key:
            all_credentials.append(openai_credentials)
        if settings.secrets.aiml_api_key:
            all_credentials.append(aiml_api_credentials)
        if settings.secrets.anthropic_api_key:
            all_credentials.append(anthropic_credentials)
        if settings.secrets.did_api_key:
            all_credentials.append(did_credentials)
        if settings.secrets.jina_api_key:
            all_credentials.append(jina_credentials)
        if settings.secrets.unreal_speech_api_key:
            all_credentials.append(unreal_credentials)
        if settings.secrets.open_router_api_key:
            all_credentials.append(open_router_credentials)
        if settings.secrets.enrichlayer_api_key:
            all_credentials.append(enrichlayer_credentials)
        if settings.secrets.fal_api_key:
            all_credentials.append(fal_credentials)
        if settings.secrets.exa_api_key:
            all_credentials.append(exa_credentials)
        if settings.secrets.e2b_api_key:
            all_credentials.append(e2b_credentials)
        if settings.secrets.nvidia_api_key:
            all_credentials.append(nvidia_credentials)
        if settings.secrets.screenshotone_api_key:
            all_credentials.append(screenshotone_credentials)
        if settings.secrets.mem0_api_key:
            all_credentials.append(mem0_credentials)
        if settings.secrets.apollo_api_key:
            all_credentials.append(apollo_credentials)
        if settings.secrets.smartlead_api_key:
            all_credentials.append(smartlead_credentials)
        if settings.secrets.zerobounce_api_key:
            all_credentials.append(zerobounce_credentials)
        if settings.secrets.google_maps_api_key:
            all_credentials.append(google_maps_credentials)
        if settings.secrets.llama_api_key:
            all_credentials.append(llama_api_credentials)
        if settings.secrets.v0_api_key:
            all_credentials.append(v0_credentials)
        if (
            settings.secrets.webshare_proxy_username
            and settings.secrets.webshare_proxy_password
        ):
            all_credentials.append(webshare_proxy_credentials)
        if settings.secrets.openweathermap_api_key:
            all_credentials.append(openweathermap_credentials)
        if settings.secrets.elevenlabs_api_key:
            all_credentials.append(elevenlabs_credentials)
        return all_credentials

    async def get_creds_by_id(
        self, user_id: str, credentials_id: str
    ) -> Credentials | None:
        all_credentials = await self.get_all_creds(user_id)
        return next((c for c in all_credentials if c.id == credentials_id), None)

    async def get_creds_by_provider(
        self, user_id: str, provider: str
    ) -> list[Credentials]:
        credentials = await self.get_all_creds(user_id)
        return [c for c in credentials if provider_matches(c.provider, provider)]

    async def update_creds(self, user_id: str, updated: Credentials) -> None:
        if is_system_credential(updated.id):
            raise ValueError(
                f"System credential #{updated.id} cannot be updated directly"
            )
        async with await self.locked_user_integrations(user_id):
            persisted, current = await self._persisted_with(user_id, updated.id)
            if not current:
                raise ValueError(
                    f"Credentials with ID {updated.id} "
                    f"for user with ID {user_id} not found"
                )
            if current.is_managed:
                raise ValueError(
                    f"AutoGPT-managed credential #{updated.id} cannot be updated"
                )
            # Measured against what is already stored, so a token refresh of
            # an item saved before this bound existed still goes through as
            # long as it does not grow.
            check_storable_size(updated, allowance=stored_size(current))
            if type(current) is not type(updated):
                raise TypeError(
                    f"Can not update credentials with ID {updated.id} "
                    f"from type {type(current)} "
                    f"to type {type(updated)}"
                )

            # Ensure no scopes are removed when updating credentials
            if (
                isinstance(updated, OAuth2Credentials)
                and isinstance(current, OAuth2Credentials)
                and not set(updated.scopes).issuperset(current.scopes)
            ):
                raise ValueError(
                    f"Can not update credentials with ID {updated.id} "
                    f"and scopes {current.scopes} "
                    f"to more restrictive set of scopes {updated.scopes}"
                )

            await self._store_updated_creds(user_id, persisted, updated)

    async def _persisted_with(
        self, user_id: str, credentials_id: str
    ) -> tuple[list[Credentials], Credentials | None]:
        """The persisted list `_store_updated_creds` writes back, read under
        the caller's lock, and the item *credentials_id* in it.
        `SharedCredentialsStore` reads only that item, as it writes only that
        row. The two go together: an override returning less than the whole
        list must override `_store_updated_creds` too, or the base one writes
        that partial list back as the whole."""
        persisted = await self._get_persisted_user_creds_unlocked(user_id)
        return persisted, next((c for c in persisted if c.id == credentials_id), None)

    async def _store_updated_creds(
        self, user_id: str, persisted: list[Credentials], updated: Credentials
    ) -> None:
        """Write *updated*, already checked against the stored copy, back.
        A person's list is replaced whole; `SharedCredentialsStore` writes the
        one row."""
        # Update only persisted credentials — no side-effectful provisioning
        updated_credentials_list = [
            updated if c.id == updated.id else c for c in persisted
        ]
        await self._set_user_integration_creds(user_id, updated_credentials_list)

    async def upsert_single_provider_creds(
        self,
        user_id: str,
        credentials: Credentials,
    ) -> Credentials:
        check_storable_size(credentials)
        if (
            is_system_credential(credentials.id)
            or credentials.is_managed
            or is_platform_funded_managed(credentials.id)
        ):
            raise ValueError("Single-provider upsert requires user-owned credentials")

        async with await self.locked_user_integrations(user_id):
            persisted = await self._get_persisted_user_creds_unlocked(user_id)
            matching = [
                credential
                for credential in persisted
                if provider_matches(credential.provider, credentials.provider)
            ]
            if any(credential.is_managed for credential in matching):
                raise ValueError("Cannot replace a managed credential")
            if not matching:
                _check_credential_count(persisted)

            replacement = credentials
            compatible = next(
                (
                    credential
                    for credential in matching
                    if type(credential) is type(credentials)
                ),
                None,
            )
            if compatible is not None:
                replacement = credentials.model_copy(
                    update={
                        "id": compatible.id,
                        "title": compatible.title or credentials.title,
                    }
                )
                # The kept stored title can grow the item past the check above.
                check_storable_size(replacement, allowance=stored_size(compatible))

            kept = [
                credential
                for credential in persisted
                if not provider_matches(credential.provider, credentials.provider)
            ]
            await self._set_user_integration_creds(
                user_id,
                [*kept, replacement],
            )
            return replacement

    async def delete_creds_by_id(self, user_id: str, credentials_id: str) -> None:
        if is_system_credential(credentials_id):
            raise ValueError(f"System credential #{credentials_id} cannot be deleted")
        async with await self.locked_user_integrations(user_id):
            persisted = await self._get_persisted_user_creds_unlocked(user_id)
            target = next((c for c in persisted if c.id == credentials_id), None)
            if target and target.is_managed:
                raise ValueError(
                    f"AutoGPT-managed credential #{credentials_id} cannot be deleted"
                )
            filtered_credentials = [c for c in persisted if c.id != credentials_id]
            await self._set_user_integration_creds(user_id, filtered_credentials)

    # ============== SYSTEM-MANAGED CREDENTIALS ============== #

    async def has_managed_credential(self, user_id: str, provider: str) -> bool:
        """Check if a managed credential exists for *provider*."""
        persisted = await self._get_persisted_user_creds_unlocked(user_id)
        return any(c.provider == provider and c.is_managed for c in persisted)

    async def add_managed_credential(
        self, user_id: str, credential: Credentials
    ) -> None:
        """Upsert a managed credential.

        Removes any existing managed credential for the same provider,
        then appends the new one. The credential MUST have is_managed=True.
        """
        if not credential.is_managed:
            raise ValueError("credential.is_managed must be True")
        async with await self.locked_user_integrations(user_id):
            persisted = await self._get_persisted_user_creds_unlocked(user_id)
            kept = [
                c
                for c in persisted
                if not (c.provider == credential.provider and c.is_managed)
            ]
            await self._set_user_integration_creds(user_id, [*kept, credential])

    # ===================== OAUTH STATES ===================== #

    async def store_state_token(
        self,
        user_id: str,
        provider: str,
        scopes: list[str],
        use_pkce: bool = False,
        expires_in_seconds: int = 600,
        # New parameters for external API OAuth flows
        callback_url: Optional[str] = None,
        state_metadata: Optional[dict] = None,
        initiated_by_api_key_id: Optional[str] = None,
        credential_id: Optional[str] = None,
        native: bool = False,
        server: Optional[str] = None,
    ) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        if native:
            token = NATIVE_STATE_PREFIX + token
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds)

        (code_challenge, code_verifier) = self._generate_code_challenge()

        state = OAuthState(
            token=token,
            provider=provider,
            code_verifier=code_verifier,
            expires_at=int(expires_at.timestamp()),
            scopes=scopes,
            credential_id=credential_id,
            organization_id=self.organization_id,
            # External API OAuth flow fields
            callback_url=callback_url,
            state_metadata=state_metadata or {},
            initiated_by_api_key_id=initiated_by_api_key_id,
            server=server,
        )
        check_storable_size(state)

        try:
            async with self.edit_user_integrations(user_id) as user_integrations:
                # The single writer of `oauth_states`, so expired ones go here.
                now = datetime.now(timezone.utc).timestamp()
                pending = [
                    s for s in user_integrations.oauth_states if s.expires_at > now
                ]
                if len(pending) >= MAX_PENDING_OAUTH_STATES_PER_USER:
                    raise _too_many_pending()
                user_integrations.oauth_states = [*pending, state]
        except UnreadableIntegrationsError as e:
            logger.error(f"{e}, so a sign-in started without it")
            kept = await (await get_redis_async()).eval(
                _KEEP_STATE_SCRIPT,
                2,
                *_state_keys(user_id, token),
                int(datetime.now(timezone.utc).timestamp()),
                MAX_PENDING_OAUTH_STATES_PER_USER,
                state.expires_at,
                expires_in_seconds,
                JSONCryptor().encrypt(state.model_dump()),
            )
            if not kept:
                raise _too_many_pending()

        return token, code_challenge

    async def _state_beside_the_record(
        self, user_id: str, token: str, provider: str, *, take: bool
    ) -> OAuthState | None:
        """The sign-in *token* started while the person's record couldn't be read.
        With *take* only one caller gets it."""
        redis = await get_redis_async()
        pending, key = _state_keys(user_id, token)
        stored = await redis.get(key)
        # The client decodes responses, which its stubs can't know.
        sealed = stored.decode() if isinstance(stored, bytes) else stored
        data = JSONCryptor().decrypt(sealed) if sealed else None
        if not data:
            return None
        state = OAuthState.model_validate(data)
        if not provider_matches(state.provider, provider):
            return None
        if not take:
            return state
        if not await redis.delete(key):
            return None
        await redis.zrem(pending, key)
        return state

    def _generate_code_challenge(self) -> tuple[str, str]:
        """
        Generate code challenge using SHA256 from the code verifier.
        Currently only SHA256 is supported.(In future if we want to support more methods we can add them here)
        """
        code_verifier = secrets.token_urlsafe(96)
        sha256_hash = hashlib.sha256(code_verifier.encode("utf-8")).digest()
        code_challenge = base64.urlsafe_b64encode(sha256_hash).decode("utf-8")
        return code_challenge.replace("=", ""), code_verifier

    async def verify_state_token(
        self, user_id: str, token: str, provider: str
    ) -> Optional[OAuthState]:
        async with await self.locked_user_integrations(user_id):
            try:
                user_integrations = await self._get_user_integrations(user_id)
            except UnreadableIntegrationsError:
                return await self._state_beside_the_record(
                    user_id, token, provider, take=True
                )
            oauth_states = user_integrations.oauth_states

            now = datetime.now(timezone.utc)
            valid_state = next(
                (
                    state
                    for state in oauth_states
                    if secrets.compare_digest(state.token, token)
                    and provider_matches(state.provider, provider)
                    and state.expires_at > now.timestamp()
                ),
                None,
            )

            if valid_state:
                # Remove the used state
                oauth_states.remove(valid_state)
                user_integrations.oauth_states = oauth_states
                await self.db_manager.update_user_integrations(
                    user_id, user_integrations
                )
                return valid_state

        return None

    async def peek_state_token(
        self, user_id: str, token: str, provider: str
    ) -> Optional[OAuthState]:
        """Validate a state token WITHOUT consuming it.

        Used by the device-auth polling loop: the state must survive many
        poll attempts and is only consumed once auth reaches a terminal
        state (approved / denied / expired).

        Deliberately lock-free. A poll loop calls this every ~5s for up to ten
        minutes, and taking the per-user write lock on a pure read serialized
        the user's other credential operations behind ~120 acquisitions per
        flow. Racing a concurrent `consume` can only mean seeing the state or
        not seeing it, which are both valid poll outcomes; single-use
        consumption is still enforced under the lock in `consume_state_token`.
        """
        try:
            user_integrations = await self._get_user_integrations(user_id)
        except UnreadableIntegrationsError:
            return await self._state_beside_the_record(
                user_id, token, provider, take=False
            )

        now = datetime.now(timezone.utc)
        return next(
            (
                state
                for state in user_integrations.oauth_states
                if secrets.compare_digest(state.token, token)
                and provider_matches(state.provider, provider)
                and state.expires_at > now.timestamp()
            ),
            None,
        )

    async def consume_state_token(
        self, user_id: str, token: str, provider: str
    ) -> Optional[OAuthState]:
        """Validate and remove a state token (one-time consumption).

        Used when the device-auth flow reaches a terminal state so the
        token cannot be reused.
        """
        async with await self.locked_user_integrations(user_id):
            try:
                user_integrations = await self._get_user_integrations(user_id)
            except UnreadableIntegrationsError:
                return await self._state_beside_the_record(
                    user_id, token, provider, take=True
                )
            oauth_states = user_integrations.oauth_states

            now = datetime.now(timezone.utc)
            valid_state = next(
                (
                    state
                    for state in oauth_states
                    if secrets.compare_digest(state.token, token)
                    and provider_matches(state.provider, provider)
                    and state.expires_at > now.timestamp()
                ),
                None,
            )

            if valid_state:
                oauth_states.remove(valid_state)
                user_integrations.oauth_states = oauth_states
                await self.db_manager.update_user_integrations(
                    user_id, user_integrations
                )
                return valid_state

        return None

    # =================== GET/SET HELPERS =================== #

    @asynccontextmanager
    async def edit_user_integrations(self, user_id: str):
        async with await self.locked_user_integrations(user_id):
            user_integrations = await self._get_user_integrations(user_id)
            yield user_integrations  # yield to allow edits
            await self.db_manager.update_user_integrations(
                user_id=user_id, data=user_integrations
            )

    async def _set_user_integration_creds(
        self, user_id: str, credentials: list[Credentials]
    ) -> None:
        # Remove default credentials from the list
        credentials = [c for c in credentials if c not in DEFAULT_CREDENTIALS]
        await self.db_manager.set_user_credentials(
            user_id, credentials, organization_id=self.organization_id
        )

    async def _get_user_integrations(self, user_id: str) -> UserIntegrations:
        return await self.db_manager.get_user_integrations(user_id=user_id)

    async def get_user_integrations(self, user_id: str) -> UserIntegrations:
        """Public read-only accessor for the caller's ``UserIntegrations`` row.

        Use for read-only access — the write back mechanism lives in
        :meth:`edit_user_integrations`, which always persists on exit.
        Consumers (e.g. managed-credential providers reading legacy side
        channels) should reach for this method instead of the private
        ``_get_user_integrations`` or the edit-as-read trick, which would
        otherwise trigger a spurious DB write + Redis lock round-trip.
        """
        integrations = await self._get_user_integrations(user_id)
        if not await self.is_personal_scope(user_id):
            integrations = integrations.model_copy(deep=True)
            integrations.credentials = []
            integrations.managed_credentials.ayrshare_profile_key = None
        return integrations

    async def is_personal_scope(self, user_id: str) -> bool:
        if self.organization_id is None:
            return True
        personal_org_id = await self.db_manager.get_user_personal_organization_id(
            user_id=user_id
        )
        return self.organization_id == personal_org_id

    async def locked_user_integrations(self, user_id: str):
        key = (f"user:{user_id}", "integrations")
        locks = await self.locks()
        return locks.locked(key)


# Keep a sign-in beside a record that can't be read, unless the account has the most
# it may: counted and kept in one step. The first key lists the account's pending ones
# by when they expire, and lasts as long as the last of them.
_KEEP_STATE_SCRIPT = (
    'redis.call("zremrangebyscore", KEYS[1], "-inf", ARGV[1]) '
    'if redis.call("zcard", KEYS[1]) >= tonumber(ARGV[2]) then return 0 end '
    'redis.call("zadd", KEYS[1], ARGV[3], KEYS[2]) '
    'if redis.call("ttl", KEYS[1]) < tonumber(ARGV[4]) then '
    'redis.call("expire", KEYS[1], ARGV[4]) end '
    'redis.call("set", KEYS[2], ARGV[5], "EX", ARGV[4]) '
    "return 1"
)


def _state_keys(user_id: str, token: str) -> tuple[str, str]:
    """The list of *user_id*'s pending sign-ins kept beside their record, and the one
    of *token*. The braces put both in one slot, as one script writes them."""
    pending = f"integrations:oauth-states:{{{user_id}}}"
    return pending, f"{pending}:{hashlib.sha256(token.encode()).hexdigest()}"


def _too_many_pending() -> InvalidInputError:
    return InvalidInputError(
        f"An account holds at most {MAX_PENDING_OAUTH_STATES_PER_USER} pending "
        "sign-ins; finish or abandon one before starting another"
    )


class CredentialsSnapshot:
    """One user's credentials, loaded on the first lookup and shared by every
    later or concurrent lookup; a failed load is shared the same way."""

    def __init__(self, load: Callable[[], Awaitable[list[Credentials]]]):
        self._load = load
        self._loaded: asyncio.Task[dict[str, Credentials]] | None = None

    async def get(self, credentials_id: str) -> Credentials | None:
        if self._loaded is None:
            self._loaded = asyncio.ensure_future(self._by_id())
        return (await asyncio.shield(self._loaded)).get(credentials_id)

    @property
    def failed(self) -> bool:
        """Whether a lookup loaded the credentials and the load raised: the
        store, or the call to it, couldn't be read."""
        loaded = self._loaded
        return (
            loaded is not None
            and loaded.done()
            and not loaded.cancelled()
            and loaded.exception() is not None
        )

    async def _by_id(self) -> dict[str, Credentials]:
        by_id: dict[str, Credentials] = {}
        for credentials in await self._load():
            # First match wins, as in IntegrationCredentialsStore.get_creds_by_id.
            by_id.setdefault(credentials.id, credentials)
        return by_id


def check_storable_size(item: Credentials | OAuthState, *, allowance: int = 0) -> None:
    """Refuse an item larger than `MAX_STORED_ITEM_BYTES`.

    `allowance` is the size the item being replaced already occupies: a
    rewrite that does not grow an item stored before this bound existed is not
    what the bound is for, and refusing it would strand a token refresh.
    """
    limit = max(MAX_STORED_ITEM_BYTES, allowance)
    item_bytes = stored_size(item)
    if item_bytes > limit:
        raise InvalidInputError(
            f"{type(item).__name__} is too large: at most "
            f"{limit} bytes are allowed, got {item_bytes}"
        )


def _check_credential_count(persisted: list[Credentials]) -> None:
    owned = sum(1 for credential in persisted if not credential.is_managed)
    if owned >= MAX_CREDENTIALS_PER_USER:
        raise InvalidInputError(
            f"An account holds at most {MAX_CREDENTIALS_PER_USER} "
            "credentials; delete one before connecting another"
        )


def stored_size(item: Credentials | OAuthState) -> int:
    """How many bytes this item takes in the user's stored integrations."""
    return len(item.model_dump_json().encode())
