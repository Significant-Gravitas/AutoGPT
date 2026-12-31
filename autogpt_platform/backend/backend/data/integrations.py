import logging
from collections.abc import AsyncIterator, Iterable
from typing import Literal, Optional, overload

from prisma.models import AgentNode, AgentPreset, IntegrationWebhook
from prisma.types import (
    AgentNodeWhereInput,
    AgentPresetWhereInput,
    IntegrationWebhookCreateInput,
    IntegrationWebhookUpdateInput,
    IntegrationWebhookWhereInput,
    Serializable,
)
from pydantic import Field, computed_field

from backend.data.event_bus import AsyncRedisEventBus
from backend.data.includes import (
    AGENT_NODE_INCLUDE,
    AGENT_PRESET_INCLUDE,
    INTEGRATION_WEBHOOK_INCLUDE,
    MAX_INTEGRATION_WEBHOOKS_FETCH,
)
from backend.data.tenancy import tenancy_for_new_row
from backend.integrations.providers import ProviderName
from backend.integrations.webhooks.utils import loggable_event_type, webhook_ingress_url
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson
from backend.util.url_redaction import mask_credential

from .db import BaseDbModel, query_raw_with_schema, transaction
from .graph import NodeModel

logger = logging.getLogger(__name__)


class Webhook(BaseDbModel):
    user_id: str
    provider: ProviderName
    credentials_id: str
    webhook_type: str
    resource: str
    events: list[str]
    config: dict = Field(default_factory=dict)
    secret: str
    # Tenant of the graph/preset this webhook triggers — inherited from the
    # parent resource at creation, not from the caller's active org.
    organization_id: str | None = None
    team_id: str | None = None

    provider_webhook_id: str

    @computed_field
    @property
    def url(self) -> str:
        return webhook_ingress_url(self.provider, self.id)

    @classmethod
    def from_db(cls, webhook: IntegrationWebhook):
        return cls(
            id=webhook.id,
            user_id=webhook.userId,
            provider=ProviderName(webhook.provider),
            credentials_id=webhook.credentialsId,
            webhook_type=webhook.webhookType,
            resource=webhook.resource,
            events=webhook.events,
            config=dict(webhook.config),
            secret=webhook.secret,
            provider_webhook_id=webhook.providerWebhookId,
            organization_id=webhook.organizationId,
            team_id=webhook.teamId,
        )


class WebhookWithoutSecrets(Webhook):
    """
    Webhook variant that excludes the signing secret and the provider's webhook
    id from serialization (GHSA-4m2w-qfr5-9f3v).

    Used where a webhook leaves the backend: API responses and the
    database-manager RPC. The defaults let the payload validate back on the
    other side, so a preset survives the trip instead of arriving as a dict.
    """

    secret: str = Field(default="", exclude=True)
    provider_webhook_id: str = Field(default="", exclude=True)


# LibraryAgentPreset import must be after the webhook models to avoid a
# circular import: integrations.py → library/model.py → integrations.py
from backend.api.features.library.model import LibraryAgentPreset  # noqa: E402

# Resolve forward refs
LibraryAgentPreset.model_rebuild()


class WebhookWithRelations(Webhook):
    triggered_nodes: list[NodeModel]
    triggered_presets: list[LibraryAgentPreset]

    @classmethod
    def from_db(cls, webhook: IntegrationWebhook):
        if webhook.AgentNodes is None or webhook.AgentPresets is None:
            raise ValueError(
                "AgentNodes and AgentPresets must be included in "
                "IntegrationWebhook query with relations"
            )

        return cls(
            **Webhook.from_db(webhook).model_dump(),
            triggered_nodes=[NodeModel.from_db(node) for node in webhook.AgentNodes],
            triggered_presets=[
                LibraryAgentPreset.from_db(preset) for preset in webhook.AgentPresets
            ],
        )


# --------------------- CRUD functions --------------------- #


async def create_webhook(webhook: Webhook) -> Webhook:
    organization_id, team_id = await tenancy_for_new_row(
        webhook.user_id, webhook.organization_id, webhook.team_id
    )
    create_input = IntegrationWebhookCreateInput(
        id=webhook.id,
        userId=webhook.user_id,
        provider=webhook.provider.value,
        credentialsId=webhook.credentials_id,
        webhookType=webhook.webhook_type,
        resource=webhook.resource,
        events=webhook.events,
        config=SafeJson(webhook.config),
        secret=webhook.secret,
        providerWebhookId=webhook.provider_webhook_id,
        organizationId=organization_id,
    )
    if team_id:
        create_input["teamId"] = team_id
    created_webhook = await IntegrationWebhook.prisma().create(data=create_input)
    return Webhook.from_db(created_webhook)


@overload
async def get_webhook(
    webhook_id: str, *, include_relations: Literal[True]
) -> WebhookWithRelations: ...
@overload
async def get_webhook(
    webhook_id: str, *, include_relations: Literal[False] = False
) -> Webhook: ...


async def get_webhook(
    webhook_id: str, *, include_relations: bool = False
) -> Webhook | WebhookWithRelations:
    """
    ⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints.

    Raises:
        NotFoundError: if no record with the given ID exists
    """
    webhook = await IntegrationWebhook.prisma().find_unique(
        where={"id": webhook_id},
        include=INTEGRATION_WEBHOOK_INCLUDE if include_relations else None,
    )
    if not webhook:
        raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
    return (WebhookWithRelations if include_relations else Webhook).from_db(webhook)


@overload
async def get_all_webhooks_by_creds(
    user_id: str,
    credentials_id: str,
    *,
    limit: int = MAX_INTEGRATION_WEBHOOKS_FETCH,
    include_relations: Literal[True],
) -> list[WebhookWithRelations]: ...
@overload
async def get_all_webhooks_by_creds(
    user_id: str,
    credentials_id: str,
    *,
    limit: int = MAX_INTEGRATION_WEBHOOKS_FETCH,
    include_relations: Literal[False] = False,
) -> list[Webhook]: ...


async def get_all_webhooks_by_creds(
    user_id: str,
    credentials_id: str,
    *,
    limit: int = MAX_INTEGRATION_WEBHOOKS_FETCH,
    include_relations: bool = False,
) -> list[Webhook] | list[WebhookWithRelations]:
    if not credentials_id:
        raise ValueError("credentials_id must not be empty")
    webhooks = await IntegrationWebhook.prisma().find_many(
        where={"userId": user_id, "credentialsId": credentials_id},
        include=INTEGRATION_WEBHOOK_INCLUDE if include_relations else None,
        order={"createdAt": "desc"},
        take=limit,
    )
    if include_relations:
        return [WebhookWithRelations.from_db(webhook) for webhook in webhooks]
    return [Webhook.from_db(webhook) for webhook in webhooks]


async def webhooks_have_triggers(webhook_ids: Iterable[str]) -> bool:
    """Whether any node or preset is attached to one of `webhook_ids`."""
    ids = list(webhook_ids)
    return bool(
        await AgentPreset.prisma().count(where={"webhookId": {"in": ids}})
        or await AgentNode.prisma().count(where={"webhookId": {"in": ids}})
    )


async def get_webhook_triggered_nodes(webhook_id: str) -> list[NodeModel]:
    # Legacy: nothing attaches a node to a webhook any more, only presets.
    nodes = await AgentNode.prisma().find_many(
        where={"webhookId": webhook_id}, include=AGENT_NODE_INCLUDE
    )
    return [NodeModel.from_db(node) for node in nodes]


async def iter_webhook_triggered_presets(
    webhook_id: str, page_size: int
) -> AsyncIterator[list[LibraryAgentPreset]]:
    """The presets attached to `webhook_id`, with their inputs, `page_size` at a time."""
    after: str | None = None
    while True:
        where: AgentPresetWhereInput = {"webhookId": webhook_id}
        if after:
            where["id"] = {"gt": after}
        page = await AgentPreset.prisma().find_many(
            where=where,
            include=AGENT_PRESET_INCLUDE,
            order={"id": "asc"},
            take=page_size,
        )
        if page:
            yield [LibraryAgentPreset.from_db(preset) for preset in page]
        if len(page) < page_size:
            return
        after = page[-1].id


async def find_webhook_by_credentials_and_props(
    user_id: str,
    credentials_id: str,
    webhook_type: str,
    resource: str,
    organization_id: str | None,
    team_id: str | None,
    events: list[str] | None = None,
) -> Webhook | None:
    where: IntegrationWebhookWhereInput = {
        "userId": user_id,
        "credentialsId": credentials_id,
        "webhookType": webhook_type,
        "resource": resource,
        "organizationId": organization_id,
        "teamId": team_id,
    }
    if events is not None:
        where["events"] = {"has_every": events}
    webhook = await IntegrationWebhook.prisma().find_first(where=where)
    return Webhook.from_db(webhook) if webhook else None


async def find_webhook_by_credentials_and_props_any_tenant(
    user_id: str,
    credentials_id: str,
    webhook_type: str,
    resource: str,
) -> Webhook | None:
    webhook = await IntegrationWebhook.prisma().find_first(
        where={
            "userId": user_id,
            "credentialsId": credentials_id,
            "webhookType": webhook_type,
            "resource": resource,
        }
    )
    return Webhook.from_db(webhook) if webhook else None


async def find_webhook_by_graph_and_props(
    user_id: str,
    provider: str,
    webhook_type: str,
    graph_id: Optional[str] = None,
    preset_id: Optional[str] = None,
) -> Webhook | None:
    """Either `graph_id` or `preset_id` must be provided.

    Deliberately does NOT filter by tenancy: the only caller
    (`get_manual_webhook`) must find a manual webhook whose org/team lag the
    graph/preset's current tenancy (e.g. after an expert rehome) so it can
    move the row along instead of minting a new ingress URL.
    """
    where_clause: IntegrationWebhookWhereInput = {
        "userId": user_id,
        "provider": provider,
        "webhookType": webhook_type,
    }

    if preset_id:
        where_clause["AgentPresets"] = {"some": {"id": preset_id}}
    elif graph_id:
        where_clause["AgentNodes"] = {"some": {"agentGraphId": graph_id}}
    else:
        raise ValueError("Either graph_id or preset_id must be provided")

    webhook = await IntegrationWebhook.prisma().find_first(
        where=where_clause,
    )
    return Webhook.from_db(webhook) if webhook else None


async def set_webhook_tenancy(
    webhook_id: str,
    *,
    organization_id: str,
    team_id: str | None,
) -> Webhook:
    """Move a webhook to the tenant of the graph/preset it triggers.

    ⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints.
    Both fields are always overwritten (resource-follows-parent), so a
    ``team_id`` of ``None`` puts the webhook at the org's home.
    """
    updated_webhook = await IntegrationWebhook.prisma().update(
        where={"id": webhook_id},
        data={"organizationId": organization_id, "teamId": team_id},
    )
    if updated_webhook is None:
        raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
    return Webhook.from_db(updated_webhook)


async def update_webhook(
    webhook_id: str,
    config: Optional[dict[str, Serializable]] = None,
    events: Optional[list[str]] = None,
) -> Webhook:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints."""
    data: IntegrationWebhookUpdateInput = {}
    if config is not None:
        data["config"] = SafeJson(config)
    if events is not None:
        data["events"] = events
    if not data:
        raise ValueError("Empty update query")

    _updated_webhook = await IntegrationWebhook.prisma().update(
        where={"id": webhook_id},
        data=data,
    )
    if _updated_webhook is None:
        raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
    return Webhook.from_db(_updated_webhook)


async def find_webhooks_by_graph_id(
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> list[Webhook]:
    """
    Find all webhooks that trigger nodes OR presets in a specific graph for a user.

    Args:
        graph_id: The ID of the graph
        user_id: The ID of the user

    Returns:
        list[Webhook]: List of webhooks associated with the graph
    """
    where_clause: IntegrationWebhookWhereInput = {
        "userId": user_id,
        "OR": [
            # Webhooks that trigger nodes in this graph
            {"AgentNodes": {"some": {"agentGraphId": graph_id}}},
            # Webhooks that trigger presets for this graph
            {"AgentPresets": {"some": {"agentGraphId": graph_id}}},
        ],
    }
    if enforce_scope:
        where_clause["organizationId"] = organization_id
        where_clause["teamId"] = team_id
        where_clause["OR"] = [
            {
                "AgentNodes": {
                    "some": {
                        "agentGraphId": graph_id,
                        "AgentGraph": {
                            "is": {
                                "organizationId": organization_id,
                                "teamId": team_id,
                            }
                        },
                    }
                }
            },
            {
                "AgentPresets": {
                    "some": {
                        "agentGraphId": graph_id,
                        "organizationId": organization_id,
                        "teamId": team_id,
                    }
                }
            },
        ]
    webhooks = await IntegrationWebhook.prisma().find_many(where=where_clause)
    return [Webhook.from_db(webhook) for webhook in webhooks]


async def unlink_webhook_from_graph(
    webhook_id: str,
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> None:
    """
    Unlink a webhook from all nodes and presets in a specific graph.
    If the webhook has no remaining triggers, it will be automatically deleted
    and deregistered with the provider.

    Args:
        webhook_id: The ID of the webhook
        graph_id: The ID of the graph to unlink from
        user_id: The ID of the user (for authorization)
    """
    await unlink_webhook_triggers(
        webhook_id,
        user_id,
        graph_id=graph_id,
        organization_id=organization_id,
        team_id=team_id,
        enforce_scope=enforce_scope,
    )

    # Check if webhook needs cleanup (prune_webhook_if_dangling handles the trigger check)
    webhook = await get_webhook(webhook_id, include_relations=False)
    from backend.integrations.webhooks.utils import prune_webhook_with_credential_lease

    await prune_webhook_with_credential_lease(user_id, webhook)


async def unlink_webhook_triggers(
    webhook_id: str,
    user_id: str,
    *,
    graph_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> None:
    """Detach the nodes and presets `webhook_id` triggers; only `graph_id`'s if given.

    The webhook is *user_id*'s, or this raises. Its nodes need no owner check of
    their own: a node starts a run only if its workflow is the webhook's owner's
    (`_execute_webhook_node_trigger`), so detaching one stops nobody else's
    trigger. Nothing attaches a node to a webhook any more, only presets.
    """
    # Avoid circular imports
    from backend.api.features.library.db import set_preset_webhook
    from backend.data.graph import set_node_webhook

    webhook_where: IntegrationWebhookWhereInput = {"id": webhook_id, "userId": user_id}
    if enforce_scope:
        webhook_where["organizationId"] = organization_id
        webhook_where["teamId"] = team_id
    if not await IntegrationWebhook.prisma().find_first(where=webhook_where):
        raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")

    node_where: AgentNodeWhereInput = {"webhookId": webhook_id}
    preset_where: AgentPresetWhereInput = {"webhookId": webhook_id, "userId": user_id}
    if graph_id:
        node_where["agentGraphId"] = graph_id
        preset_where["agentGraphId"] = graph_id

    if enforce_scope:
        node_where["AgentGraph"] = {
            "is": {"organizationId": organization_id, "teamId": team_id}
        }
        preset_where["organizationId"] = organization_id
        preset_where["teamId"] = team_id

    for node in await AgentNode.prisma().find_many(where=node_where):
        await set_node_webhook(node.id, None)
    for preset in await AgentPreset.prisma().find_many(where=preset_where):
        await set_preset_webhook(user_id, preset.id, None)


async def delete_unused_webhook(user_id: str, webhook_id: str) -> bool:
    """Recheck attachments after a provider lookup with an uncertain outcome.

    Lock the parent before the second read. A concurrent foreign key check
    either finishes first (its attachment is visible) or waits for our commit.
    No provider call runs inside this transaction.
    """
    async with transaction() as tx:
        rows = await query_raw_with_schema(
            'SELECT id FROM {schema_prefix}"IntegrationWebhook" '
            'WHERE id = $1 AND "userId" = $2 FOR UPDATE',
            webhook_id,
            user_id,
            client=tx,
        )
        if not rows:
            raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
        deleted = await tx.integrationwebhook.delete_many(
            where={
                "id": webhook_id,
                "userId": user_id,
                "AgentPresets": {"none": {}},
                "AgentNodes": {"none": {}},
            }
        )
        return deleted == 1


async def delete_webhook(user_id: str, webhook_id: str) -> None:
    deleted = await IntegrationWebhook.prisma().delete_many(
        where={"id": webhook_id, "userId": user_id}
    )
    if deleted < 1:
        raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")


# --------------------- WEBHOOK EVENTS --------------------- #


class WebhookEvent(BaseDbModel):
    provider: str
    webhook_id: str
    event_type: str
    payload: dict


class WebhookEventBus(AsyncRedisEventBus[WebhookEvent]):
    Model = WebhookEvent

    @property
    def event_bus_name(self) -> str:
        return "webhooks"

    def _loggable_key(self, channel_key: str) -> str:
        # A channel is named for its webhook, whose ID is the credential in its
        # ingress URL.
        webhook_id, _, event_type = channel_key.partition("/")
        return f"{mask_credential(webhook_id)}/{loggable_event_type(event_type, webhook_id)}"


_webhook_event_bus = WebhookEventBus()


async def publish_webhook_event(event: WebhookEvent):
    await _webhook_event_bus.publish_event(
        event, f"{event.webhook_id}/{event.event_type}"
    )


async def wait_for_webhook_event(
    webhook_id: str, event_type: str, timeout: Optional[float] = None
) -> WebhookEvent | None:
    # Concrete event_type required: sharded pub/sub has no pattern support.
    return await _webhook_event_bus.wait_for_event(
        f"{webhook_id}/{event_type}", timeout
    )
