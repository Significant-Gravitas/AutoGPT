import logging
import secrets
from abc import ABC, abstractmethod
from typing import ClassVar, Generic, Optional, TypeVar
from uuid import uuid4

from fastapi import Request
from strenum import StrEnum

import backend.data.integrations as integrations
from backend.data.model import Credentials
from backend.integrations.providers import ProviderName
from backend.util.exceptions import MissingConfigError, WebhookRegistrationError
from backend.util.settings import Config
from backend.util.url_redaction import mask_credential

from .utils import webhook_ingress_url

logger = logging.getLogger(__name__)
app_config = Config()

WT = TypeVar("WT", bound=StrEnum)


class BaseWebhooksManager(ABC, Generic[WT]):
    PROVIDER_NAME: ClassVar[ProviderName]

    WebhookType: WT

    # Whether finding or making a webhook can change one already live with its
    # provider, as Telegram updates a bot's one webhook in place. A triggered
    # preset sets up such a webhook inside its write's check, so a write the
    # check refuses changes nothing with the provider
    # (`backend.api.features.library.triggers`); any other registers first,
    # holding none of the scope's locks while the provider answers.
    CHANGES_LIVE_WEBHOOK_IN_PLACE: ClassVar[bool] = False

    async def get_suitable_auto_webhook(
        self,
        user_id: str,
        credentials: Credentials,
        webhook_type: WT,
        resource: str,
        events: list[str],
        organization_id: str | None = None,
        team_id: str | None = None,
    ) -> integrations.Webhook:
        if not app_config.platform_base_url:
            raise MissingConfigError(
                "PLATFORM_BASE_URL must be set to use Webhook functionality"
            )

        if webhook := await integrations.find_webhook_by_credentials_and_props(
            user_id=user_id,
            credentials_id=credentials.id,
            webhook_type=webhook_type,
            resource=resource,
            organization_id=organization_id,
            team_id=team_id,
            events=events,
        ):
            if self._matches_tenancy(webhook, organization_id, team_id):
                return webhook

        # A legacy row predating tenancy stamping carries NULL org/team and
        # is invisible to the tenancy-filtered lookup above. Only an unattached
        # row can be adopted: moving an attached row would silently change the
        # tenant used when its existing graph or preset fires.
        legacy = await integrations.find_webhook_by_credentials_and_props_any_tenant(
            user_id=user_id,
            credentials_id=credentials.id,
            webhook_type=webhook_type,
            resource=resource,
        )
        if (
            legacy is not None
            and legacy.organization_id is None
            and legacy.team_id is None
            # Adoption must be event-compatible: the tenancy-scoped lookup
            # above enforces has_every on events, so mirror it here — a
            # legacy row subscribed to a different set must not be claimed
            # (its provider registration wouldn't fire the requested events).
            and set(events).issubset(set(legacy.events))
        ):
            if organization_id is None:
                # A team never exists outside an organization, so an unscoped
                # request reuses the legacy row and a team without one adopts
                # nothing.
                if team_id is None:
                    return legacy
            else:
                adopted = await integrations.adopt_dangling_legacy_webhook(
                    legacy.id,
                    user_id=user_id,
                    organization_id=organization_id,
                    team_id=team_id,
                )
                if adopted is not None:
                    return adopted

        return await self._create_webhook(
            user_id=user_id,
            webhook_type=webhook_type,
            events=events,
            resource=resource,
            credentials=credentials,
            organization_id=organization_id,
            team_id=team_id,
        )

    async def get_manual_webhook(
        self,
        user_id: str,
        webhook_type: WT,
        events: list[str],
        graph_id: Optional[str] = None,
        preset_id: Optional[str] = None,
        organization_id: str | None = None,
        team_id: str | None = None,
    ) -> integrations.Webhook:
        """
        Tries to find an existing webhook tied to `graph_id`/`preset_id`,
        or creates a new webhook if none exists.

        Existing webhooks are matched by `user_id`, `webhook_type`,
        and `graph_id`/`preset_id`.

        If an existing webhook is found, we check if the events match and update them
        if necessary. We do this rather than creating a new webhook
        to avoid changing the webhook URL for existing manual webhooks.

        The lookup is tenancy-tolerant on purpose: the webhook's org/team must
        follow the graph/preset it triggers, so when the parent's tenancy moved
        (e.g. an expert preset rehomed to the owner's personal org) the row is
        rehomed to `organization_id`/`team_id` in place. Minting a replacement
        instead would change the ingress URL and silently break the external
        system that keeps POSTing to the old one.
        """
        if (graph_id or preset_id) and (
            current_webhook := await integrations.find_webhook_by_graph_and_props(
                user_id=user_id,
                provider=self.PROVIDER_NAME.value,
                webhook_type=webhook_type,
                graph_id=graph_id,
                preset_id=preset_id,
            )
        ):
            if not self._matches_tenancy(current_webhook, organization_id, team_id):
                current_webhook = await integrations.set_webhook_tenancy(
                    current_webhook.id,
                    organization_id=organization_id,
                    team_id=team_id,
                )
            if set(current_webhook.events) != set(events):
                current_webhook = await integrations.update_webhook(
                    current_webhook.id, events=events
                )
            return current_webhook

        return await self._create_webhook(
            user_id=user_id,
            webhook_type=webhook_type,
            events=events,
            register=False,
            organization_id=organization_id,
            team_id=team_id,
        )

    @staticmethod
    def _matches_tenancy(
        webhook: integrations.Webhook,
        organization_id: str | None,
        team_id: str | None,
    ) -> bool:
        return webhook.organization_id == organization_id and webhook.team_id == team_id

    async def prune_webhook_if_dangling(
        self, user_id: str, webhook_id: str, credentials: Optional[Credentials]
    ) -> bool:
        webhook = await integrations.get_webhook(webhook_id)
        if await integrations.webhooks_have_triggers([webhook_id]):
            # Don't prune webhook if in use
            logger.info(
                f"Webhook #{mask_credential(webhook_id)} kept as it has triggers in other graphs"
            )
            return False

        if credentials:
            await self._deregister_webhook(webhook, credentials)
        await integrations.delete_webhook(user_id, webhook.id)
        logger.info(
            f"Webhook #{mask_credential(webhook_id)} deleted as it had no remaining triggers"
        )
        return True

    @classmethod
    def signature_needs_triggers(cls, webhook: integrations.Webhook) -> bool:
        """Whether `verify_signature` reads its secret from the triggers attached
        to `webhook`, so ingress must load them before calling it."""
        return False

    @classmethod
    async def verify_signature(
        cls,
        webhook: integrations.Webhook,
        request: Request,
    ) -> None:
        """
        Verify the authenticity of an incoming webhook request.

        Default is a no-op: not every provider's webhook protocol supports
        signing, so unsigned providers (e.g. Compass) don't override
        this. Providers whose protocol does sign deliveries (GitHub, Telegram,
        Exa, Airtable) override and raise `fastapi.HTTPException(403)` on
        missing or invalid signatures, using `hmac.compare_digest` for any
        secret comparison.

        Params:
            webhook: Configured webhook including stored `secret` / config. It is
                an `integrations.WebhookWithRelations`, with its triggers loaded,
                only where `signature_needs_triggers` returns True.
            request: Incoming FastAPI `Request`. Read with `await request.body()`
                for HMAC computation; Starlette caches the body so a second
                read inside `validate_payload` is safe.
        """

    @classmethod
    @abstractmethod
    async def validate_payload(
        cls,
        webhook: integrations.Webhook,
        request: Request,
        credentials: Credentials | None,
    ) -> tuple[dict, str]:
        """
        Validates an incoming webhook request and returns its payload and type.

        Params:
            webhook: Object representing the configured webhook and its properties in our system.
            request: Incoming FastAPI `Request`

        Returns:
            dict: The validated payload
            str: The event type associated with the payload
        """

    async def trigger_ping(
        self, webhook: integrations.Webhook, credentials: Credentials | None
    ) -> None:
        """
        Triggers a ping to the given webhook.

        Raises:
            NotImplementedError: if the provider doesn't support pinging
        """
        raise NotImplementedError(f"{self.__class__.__name__} doesn't support pinging")

    @abstractmethod
    async def _register_webhook(
        self,
        credentials: Credentials,
        webhook_type: WT,
        resource: str,
        events: list[str],
        ingress_url: str,
        secret: str,
    ) -> tuple[str, dict]:
        """
        Registers a new webhook with the provider.

        Params:
            credentials: The credentials with which to create the webhook
            webhook_type: The provider-specific webhook type to create
            resource: The resource to receive events for
            events: The events to subscribe to
            ingress_url: The ingress URL for webhook payloads
            secret: Secret used to verify webhook payloads

        Returns:
            str: Webhook ID assigned by the provider
            config: Provider-specific configuration for the webhook
        """
        ...

    @abstractmethod
    async def _deregister_webhook(
        self, webhook: integrations.Webhook, credentials: Credentials
    ) -> None: ...

    async def _create_webhook(
        self,
        user_id: str,
        webhook_type: WT,
        events: list[str],
        resource: str = "",
        credentials: Optional[Credentials] = None,
        register: bool = True,
        organization_id: str | None = None,
        team_id: str | None = None,
    ) -> integrations.Webhook:
        if not app_config.platform_base_url:
            raise MissingConfigError(
                "PLATFORM_BASE_URL must be set to use Webhook functionality"
            )

        id = str(uuid4())
        secret = secrets.token_hex(32)
        provider_name: ProviderName = self.PROVIDER_NAME
        ingress_url = webhook_ingress_url(provider_name=provider_name, webhook_id=id)
        if register:
            if not credentials:
                raise TypeError("credentials are required if register = True")
            try:
                provider_webhook_id, config = await self._register_webhook(
                    credentials, webhook_type, resource, events, ingress_url, secret
                )
            except Exception as e:
                if isinstance(e, WebhookRegistrationError):
                    raise
                raise WebhookRegistrationError(
                    f"Failed to register webhook: {e}"
                ) from e
        else:
            provider_webhook_id, config = "", {}

        webhook = integrations.Webhook(
            id=id,
            user_id=user_id,
            provider=provider_name,
            credentials_id=credentials.id if credentials else "",
            webhook_type=webhook_type,
            resource=resource,
            events=events,
            provider_webhook_id=provider_webhook_id,
            config=config,
            secret=secret,
            organization_id=organization_id,
            team_id=team_id,
        )
        try:
            return await integrations.create_webhook(webhook)
        except Exception:
            if register and credentials:
                try:
                    await self._deregister_webhook(webhook, credentials)
                except Exception:
                    logger.error(
                        "Failed to compensate provider webhook registration for %s",
                        id,
                        exc_info=True,
                    )
            raise
