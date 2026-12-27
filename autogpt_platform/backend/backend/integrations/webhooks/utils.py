import logging
import re
from typing import TYPE_CHECKING, Optional, cast

from pydantic import JsonValue

from backend.data.tenancy import tenancy_for_new_row
from backend.integrations.credential_lease import run_with_credential_lease_guard
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.settings import Config
from backend.util.url_redaction import mask_credential

from . import get_webhook_manager, supports_webhooks

if TYPE_CHECKING:
    from prisma.models import AgentNodeExecutionInputOutput, AgentPreset

    from backend.blocks._base import AnyBlockSchema
    from backend.data.graph import GraphModel
    from backend.data.integrations import Webhook
    from backend.data.model import Credentials
    from backend.integrations.providers import ProviderName

logger = logging.getLogger(__name__)
app_config = Config()
credentials_manager = IntegrationCredentialsManager()
# An event type as providers name them (push, order.SHIPPED,
# customer.subscription.updated), or a channel's wildcard: at most 64 word
# characters, dots, colons, slashes, dashes and stars.
_EVENT_TYPE_SHAPE = re.compile(r"[\w.:/*-]{1,64}")


def loggable_event_type(event_type: str, webhook_id: str) -> str:
    """An event type of ``webhook_id``'s as the logs show it. Most come from the
    delivery, such as a Slant3D order's status, so the webhook's own ID is shown
    in one by its prefix, as everywhere, and text not shaped like an event type
    is shown as ``[unlisted]``. The event and its trigger matching keep the type
    itself."""
    if webhook_id:
        event_type = event_type.replace(webhook_id, mask_credential(webhook_id))
    return event_type if _EVENT_TYPE_SHAPE.fullmatch(event_type) else "[unlisted]"


# TODO: add test to assert this matches the actual API route
def webhook_ingress_url(provider_name: "ProviderName", webhook_id: str) -> str:
    return (
        f"{app_config.platform_base_url}/api/integrations/{provider_name.value}"
        f"/webhooks/{webhook_id}/ingress"
    )


async def setup_webhook_for_block(
    user_id: str,
    trigger_block: "AnyBlockSchema",
    trigger_config: dict[str, JsonValue],  # = Trigger block inputs
    for_graph_id: Optional[str] = None,
    for_preset_id: Optional[str] = None,
    credentials: Optional["Credentials"] = None,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
) -> tuple["Webhook", None] | tuple[None, str]:
    """
    Utility function to create (and auto-setup if possible) a webhook for a given provider.

    ``organization_id``/``team_id`` should be the tenant of the graph/preset
    the webhook will trigger (resource-follows-parent), not the caller's
    active org. Without an org it is the user's personal org, as for the
    preset, and the webhook is looked up, registered and stored with that.

    Returns:
        Webhook: The created or found webhook object, if successful.
        str: A feedback message, if any required inputs are missing.
    """
    from backend.blocks._base import BlockWebhookConfig

    if not (trigger_base_config := trigger_block.webhook_config):
        raise ValueError(f"Block #{trigger_block.id} does not have a webhook_config")

    provider = trigger_base_config.provider
    if not supports_webhooks(provider):
        raise NotImplementedError(
            f"Block #{trigger_block.id} has webhook_config for provider {provider} "
            "for which we do not have a WebhooksManager"
        )

    # A trigger's inputs can hold a secret of the user's, so only their names,
    # and only those the block declares: a stored config can carry any key.
    logger.debug(
        "Setting up webhook for block #%s with inputs %s",
        trigger_block.id,
        sorted(trigger_block.input_schema.get_fields().intersection(trigger_config)),
    )

    # Check & parse the event filter input, if any
    events: list[str] = []
    if event_filter_input_name := trigger_base_config.event_filter_input:
        if not (event_filter := trigger_config.get(event_filter_input_name)):
            return None, (
                f"Cannot set up {provider.value} webhook without event filter input: "
                f"missing input for '{event_filter_input_name}'"
            )
        elif not (
            # Shape of the event filter is enforced in Block.__init__
            any((event_filter := cast(dict[str, bool], event_filter)).values())
        ):
            return None, (
                f"Cannot set up {provider.value} webhook without any enabled events "
                f"in event filter input '{event_filter_input_name}'"
            )

        events = [
            trigger_base_config.event_format.format(event=event)
            for event, enabled in event_filter.items()
            if enabled is True
        ]
        logger.debug(f"Webhook events to subscribe to: {', '.join(events)}")

    # Check & process prerequisites for auto-setup webhooks
    credentials_id: str | None = None
    if auto_setup_webhook := isinstance(trigger_base_config, BlockWebhookConfig):
        try:
            resource = trigger_base_config.resource_format.format(**trigger_config)
        except KeyError as missing_key:
            return None, (
                f"Cannot auto-setup {provider.value} webhook without resource: "
                f"missing input for '{missing_key}'"
            )
        # The resource is built from the trigger's inputs, which can hold
        # anything the user typed, so only its format is logged.
        logger.debug(
            "Constructed resource string from %s", trigger_base_config.resource_format
        )

        creds_field_name = next(
            # presence of this field is enforced in Block.__init__
            iter(trigger_block.input_schema.get_credentials_fields())
        )

        if not (
            credentials_meta := cast(dict, trigger_config.get(creds_field_name, None))
        ):
            return None, f"Cannot set up {provider.value} webhook without credentials"
        credentials_id = credentials_meta["id"]
    else:
        # not relevant for manual webhooks:
        resource = ""
        credentials = None

    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    webhooks_manager = get_webhook_manager(provider)

    # Find/make and attach a suitable webhook to the node
    if auto_setup_webhook:
        assert credentials_id is not None
        try:
            lease = await credentials_manager.scoped(organization_id).acquire_lease(
                user_id, credentials_id
            )
        except ValueError as error:
            raise ValueError(
                f"Cannot set up {provider.value} webhook without credentials: "
                f"credentials #{credentials_id} not found for user #{user_id}"
            ) from error
        try:
            leased_credentials = lease.credentials
            if leased_credentials.provider != provider:
                raise ValueError(
                    f"Credentials #{leased_credentials.id} do not match provider "
                    f"{provider.value}"
                )
            if credentials is not None and (
                credentials.id != leased_credentials.id
                or credentials.provider != leased_credentials.provider
            ):
                raise ValueError(
                    "Provided credentials do not match the selected credential"
                )
            webhook = await run_with_credential_lease_guard(
                webhooks_manager.get_suitable_auto_webhook(
                    user_id=user_id,
                    credentials=leased_credentials,
                    webhook_type=trigger_base_config.webhook_type,
                    resource=resource,
                    events=events,
                    organization_id=organization_id,
                    team_id=team_id,
                ),
                [lease],
            )
        finally:
            await lease.release()
    else:
        # Manual webhook -> no credentials -> don't register but do create
        webhook = await webhooks_manager.get_manual_webhook(
            user_id=user_id,
            webhook_type=trigger_base_config.webhook_type,
            events=events,
            graph_id=for_graph_id,
            preset_id=for_preset_id,
            organization_id=organization_id,
            team_id=team_id,
        )
    # A webhook's ID is the credential in its ingress URL and its secret signs
    # deliveries, so it is logged by its masked ID and kind.
    logger.debug(
        "Acquired webhook #%s (%s %s)",
        mask_credential(webhook.id),
        webhook.provider.value,
        webhook.webhook_type,
    )
    return webhook, None


async def prune_webhook_with_credential_lease(
    user_id: str,
    webhook: "Webhook",
) -> bool:
    # _base imports this module, so its helper is imported here.
    from ._base import local_record_removed

    manager = get_webhook_manager(webhook.provider)
    if not webhook.credentials_id:
        return local_record_removed(
            await manager.prune_webhook_if_dangling(user_id, webhook.id, None)
        )
    try:
        # A webhook registered earlier on a platform key must still deregister.
        lease = await credentials_manager.scoped(webhook.organization_id).acquire_lease(
            user_id,
            webhook.credentials_id,
            allow_sdk_default=True,
        )
    except ValueError:
        return False
    try:
        credentials = lease.credentials
        provider_value = getattr(webhook.provider, "value", webhook.provider)
        if credentials.provider != provider_value:
            return False
        result = await run_with_credential_lease_guard(
            manager.prune_webhook_if_dangling(
                user_id,
                webhook.id,
                credentials,
            ),
            [lease],
        )
        # This caller only needs to know if the local record was removed.
        return local_record_removed(result)
    finally:
        await lease.release()


async def migrate_legacy_triggered_graphs():
    from prisma.models import AgentGraph

    from backend.api.features.library.db import create_preset
    from backend.api.features.library.model import (
        LibraryAgentPresetCreatable,
        node_input_mask_key,
    )
    from backend.data.graph import AGENT_GRAPH_INCLUDE, GraphModel, set_node_webhook
    from backend.data.model import is_credentials_field_name

    triggered_graphs = [
        GraphModel.from_db(_graph)
        for _graph in await AgentGraph.prisma().find_many(
            where={
                "isActive": True,
                "Nodes": {"some": {"NOT": [{"webhookId": None}]}},
            },
            include=AGENT_GRAPH_INCLUDE,
        )
    ]

    n_migrated_webhooks = 0

    for graph in triggered_graphs:
        try:
            if not (
                (trigger_node := graph.webhook_input_node) and trigger_node.webhook_id
            ):
                continue
            # A team's or organization's graph has no person to own the
            # preset; it postdates the legacy node webhooks this migrates.
            if graph.user_id is None:
                continue

            # Use trigger node's inputs for the preset
            preset_credentials = {
                field_name: creds_meta
                for field_name, creds_meta in trigger_node.input_default.items()
                if is_credentials_field_name(field_name)
            }
            # The node's inputs are the trigger config, so they belong under the
            # per-node mask key, not flat: `_execute_webhook_preset_trigger`
            # forwards whatever is left at the top level as graph inputs.
            preset_inputs = {
                node_input_mask_key(trigger_node.id): {
                    field_name: value
                    for field_name, value in trigger_node.input_default.items()
                    if not is_credentials_field_name(field_name)
                }
            }

            # Create a triggered preset for the graph, attaching the graph
            # owner's existing node webhook.
            await create_preset(
                graph.user_id,
                LibraryAgentPresetCreatable(
                    graph_id=graph.id,
                    graph_version=graph.version,
                    inputs=preset_inputs,
                    credentials=preset_credentials,
                    name=graph.name,
                    description=graph.description,
                    is_active=True,
                ),
                webhook_id=trigger_node.webhook_id,
            )

            # Detach webhook from the graph node
            await set_node_webhook(trigger_node.id, None)

            n_migrated_webhooks += 1
        except Exception as e:
            logger.error(f"Failed to migrate graph #{graph.id} trigger to preset: {e}")
            continue

    logger.info(f"Migrated {n_migrated_webhooks} node triggers to triggered presets")


_BACKFILL_PAGE_SIZE = 100


async def migrate_flat_triggered_preset_inputs():
    """Nest legacy flat trigger configs under their per-node input mask key.

    Mops up what the `migrate_preset_trigger_params` SQL migration cannot: its
    trigger-block list is fixed when the migration is written, and it skips
    presets whose webhook was detached. Derives the block set from the registry
    instead, so a trigger block added after that migration needs no new one.
    """
    from prisma.models import AgentNodeExecutionInputOutput, AgentPreset
    from prisma.types import AgentPresetWhereInput

    from backend.api.features.library.model import (
        NODE_INPUT_MASK_PREFIX,
        node_input_mask_key,
    )
    from backend.blocks import get_webhook_block_ids
    from backend.data.db import transaction
    from backend.data.graph import get_graph
    from backend.data.model import is_credentials_field_name
    from backend.util.json import SafeJson

    where: AgentPresetWhereInput = {
        "isDeleted": False,
        "AgentGraph": {
            "is": {
                "Nodes": {"some": {"agentBlockId": {"in": [*get_webhook_block_ids()]}}}
            }
        },
        "InputPresets": {"none": {"name": {"startswith": NODE_INPUT_MASK_PREFIX}}},
        # Keeps run-template presets out of the scan, except one with an input
        # named like a trigger field, which is loaded and refused on every boot.
        "OR": [
            {"NOT": [{"webhookId": None}]},
            {"InputPresets": {"some": {"name": {"in": _trigger_config_field_names()}}}},
        ],
    }

    n_migrated, n_failed = 0, 0
    last_id: str | None = None
    # Paged by id so a timeout keeps every committed row and the next boot
    # resumes; converted rows leave the query, so a converged scan is one query.
    while True:
        page = await AgentPreset.prisma().find_many(
            where=(
                AgentPresetWhereInput(**where, id={"gt": last_id}) if last_id else where
            ),
            include={"InputPresets": True},
            order={"id": "asc"},
            take=_BACKFILL_PAGE_SIZE,
        )
        for preset in page:
            try:
                graph = await get_graph(
                    preset.agentGraphId,
                    version=preset.agentGraphVersion,
                    user_id=preset.userId,
                )
                if not graph or not (trigger_node := graph.webhook_input_node):
                    continue

                config_rows = [
                    row
                    for row in (preset.InputPresets or [])
                    if not is_credentials_field_name(row.name)
                ]
                if not _holds_flat_trigger_config(preset, config_rows, graph):
                    continue

                async with transaction() as tx:
                    deleted = await AgentNodeExecutionInputOutput.prisma(
                        tx
                    ).delete_many(where={"id": {"in": [row.id for row in config_rows]}})
                    # Another replica's boot converted it after our read: its
                    # delete held these rows until commit, so ours found none.
                    if deleted != len(config_rows):
                        raise _ConvertedElsewhere
                    await AgentNodeExecutionInputOutput.prisma(tx).create(
                        data={
                            "name": node_input_mask_key(trigger_node.id),
                            "data": SafeJson(
                                {row.name: row.data for row in config_rows}
                            ),
                            "agentPresetId": preset.id,
                        }
                    )

                n_migrated += 1
            except _ConvertedElsewhere:
                continue
            except Exception as e:
                n_failed += 1
                logger.error(
                    f"Failed to wrap trigger config of preset #{preset.id}: {e}"
                )
                continue

        if len(page) < _BACKFILL_PAGE_SIZE:
            break
        last_id = page[-1].id

    if n_migrated or n_failed:
        logger.info(
            f"Wrapped trigger config of {n_migrated} legacy triggered preset(s); "
            f"{n_failed} failed"
        )


def _holds_flat_trigger_config(
    preset: "AgentPreset",
    config_rows: list["AgentNodeExecutionInputOutput"],
    graph: "GraphModel",
) -> bool:
    """Whether a mask-less preset's inputs are a legacy flat trigger config.

    A run-template preset (real graph inputs, no webhook) can live on a graph
    that merely contains a trigger node, and folding its inputs into the mask
    would corrupt it. An attached preset is triggered by definition; a detached
    one is recognised by holding an input only the trigger block declares.
    """
    if preset.webhookId:
        return True

    trigger_info = graph.trigger_setup_info
    if not trigger_info:
        return False

    input_names = {row.name for row in config_rows}
    trigger_fields = set(trigger_info.config_schema.get("properties", {}))
    graph_fields = set(graph.input_schema.get("properties", {}))
    return bool(input_names & (trigger_fields - graph_fields))


def _trigger_config_field_names() -> list[str]:
    """Every non-credentials input name any trigger block in the registry declares.

    A superset of any one graph's `trigger_setup_info.config_schema`, so a preset
    holding none of these cannot hold a flat trigger config -- which is what lets
    the backfill's query skip run-template presets without loading their graph.
    """
    from backend.blocks import get_block, get_webhook_block_ids
    from backend.data.model import is_credentials_field_name

    return sorted(
        {
            name
            for block_id in get_webhook_block_ids()
            if (block := get_block(block_id))
            for name in (block.input_schema.jsonschema().get("properties") or {})
            if not is_credentials_field_name(name)
        }
    )


class _ConvertedElsewhere(Exception):
    """Rolls back a backfill transaction that another replica beat to the preset."""
