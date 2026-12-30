import asyncio
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional, cast

from backend.blocks._base import BlockSchema
from backend.blocks.autopilot import AutoPilotTransport
from backend.copilot.constants import AUTOPILOT_BLOCK_ID
from backend.data.graph import (
    files_it_comes_with,
    put_file,
    set_node_webhook,
    value_at,
)
from backend.data.integrations import get_webhook
from backend.data.user import connected_credential_ids
from backend.integrations.credential_scope import credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.picked_files import usable_sign_ins
from backend.util.exceptions import GraphActivationError, SharedCredentialsRefusedError
from backend.util.url_redaction import mask_credential

from . import get_webhook_manager, supports_webhooks
from .utils import prune_webhook_with_credential_lease

if TYPE_CHECKING:
    from backend.data.graph import GraphModel, Node, NodeModel
    from backend.data.model import Credentials

    from ._base import BaseWebhooksManager

logger = logging.getLogger(__name__)
credentials_manager = IntegrationCredentialsManager()


async def before_graph_activate(
    graph: "GraphModel",
    user_id: str,
    *,
    organization_id: str | None,
    made_from: Mapping[str, str],
) -> "GraphModel":
    """
    Pre-activation hook: validates node credentials and clears stale optional
    credential references in-memory, along with picked files whose embedded
    credentials don't belong to the user. MUST be called BEFORE the graph is
    persisted (and before it is marked active) — a failure here means nothing
    should be saved, and the returned graph carries cleanup mutations that
    need to be persisted by the caller.

    Do not use this for post-activation state changes; it has no DB writes
    and is intentionally side-effect-free outside the passed-in graph object.

    ⚠️ Assumes node entities are not re-used between graph versions. ⚠️

    Args:
        organization_id: Where the graph is saved, whose logins its steps may
            name; None is the user's personal organization. The graph can't
            say: one that isn't saved yet has none.
        made_from: See `clear_unowned_auto_credentials`.

    Raises:
        GraphActivationError: when a required node credential is missing or
            unusable.
    """
    with credential_scope(organization_id):
        await clear_unowned_auto_credentials(
            graph, user_id, organization_id=organization_id, made_from=made_from
        )
        return await _before_graph_activate(graph, user_id)


async def clear_unowned_auto_credentials(
    graph: "GraphModel",
    user_id: str,
    *,
    organization_id: str | None,
    made_from: Mapping[str, str],
) -> None:
    """
    Keep picker-selected files (e.g. from the Google Drive picker) that embed
    credentials the user may use in *organization_id*, where the graph is saved
    (None is their personal one), and clear the rest: the files they see in it
    (`picked_files`). The user's own picks must survive a save. An agent imported
    from someone else's export still embeds their `_credentials_id`, which the
    executor can't resolve for this user.

    No save loses a file its saver wasn't shown: a new version of a team's workflow
    gets it back, in the same step and input, where they left the field empty.
    *made_from*, which `reassign_ids` answers, says which step each was before; it is
    empty for what isn't a new version.

    `before_graph_activate` runs this; a save that skips activation (an inactive
    version) must call it itself.
    """
    came_with = await files_it_comes_with(graph, made_from)
    if not came_with and not graph.auto_credentials_refs():
        return
    usable_ids = await usable_sign_ins(
        user_id,
        organization_id,
        graph.picked_sign_ins().union(
            id
            for *_, file in came_with
            if isinstance(id := file["_credentials_id"], str)
        ),
    )
    for node, field_name, credentials_id in graph.clear_auto_credentials(
        keep_ids=usable_ids
    ):
        logger.warning(
            f"Node #{node.id}: cleared the file picked for '{field_name}' because "
            f"user #{user_id} may not use its credentials #{credentials_id}"
        )
    for node, place, file in came_with:
        unseen = file["_credentials_id"] not in usable_ids
        if unseen and not value_at(node, place):
            put_file(node, place, file)


async def _before_graph_activate(graph: "GraphModel", user_id: str) -> "GraphModel":
    get_credentials = credentials_manager.cached_getter(user_id)

    # Collect every (node, field) credential reference up front so we can
    # resolve them in one parallel batch — important when a graph has
    # several distinct OAuth credentials that each need a refresh round-trip.
    refs: list[tuple["Node | NodeModel", str, dict, BlockSchema]] = []
    # One batch for the graph and all its sub-graphs, so a save loads the user's
    # credentials once however many sub-graphs it carries.
    for new_node in (n for g in (graph, *graph.sub_graphs) for n in g.nodes):
        block_input_schema = cast(BlockSchema, new_node.block.input_schema)
        for creds_field_name in block_input_schema.get_credentials_fields():
            creds_meta = new_node.input_default.get(creds_field_name)
            # A meta without `id` means no credential was selected. The form
            # can emit provider/type on their own, so this shape is reachable
            # without any user action; treat it as unset instead of indexing
            # it. Required-but-unset is caught by execution-time validation,
            # which can name the block and field.
            if not creds_meta or not creds_meta.get("id"):
                continue
            refs.append((new_node, creds_field_name, creds_meta, block_input_schema))

    unique_ids = list({m["id"] for _, _, m, _ in refs})
    results = await asyncio.gather(
        *(get_credentials(cid) for cid in unique_ids),
        return_exceptions=True,
    )
    cred_by_id: dict[str, "Credentials | None | BaseException"] = dict(
        zip(unique_ids, results)
    )
    # Only for the refusal's words: an optional one is cleared either way.
    missing = [
        meta["id"]
        for node, field, meta, schema in refs
        if cred_by_id[meta["id"]] is None and not _may_be_empty(node, field, schema)
    ]
    elsewhere = await _connected_elsewhere(user_id, missing)

    for new_node, creds_field_name, creds_meta, block_input_schema in refs:
        _apply_credential_result(
            new_node,
            creds_field_name,
            creds_meta,
            block_input_schema,
            cred_by_id[creds_meta["id"]],
            in_another_organization=creds_meta["id"] in elsewhere,
        )

    return graph


async def _connected_elsewhere(user_id: str, missing: list[str]) -> set[str]:
    """Those of *missing* the user has connected in another organization. Empty
    when that can't be read: only the refusal's words depend on it."""
    if not missing:
        return set()
    try:
        return await connected_credential_ids(user_id, missing)
    except Exception:
        logger.warning("Could not read where a missing login is", exc_info=True)
        return set()


def _apply_credential_result(
    new_node: "Node | NodeModel",
    creds_field_name: str,
    creds_meta: dict,
    block_input_schema: BlockSchema,
    result: "Credentials | None | BaseException",
    *,
    in_another_organization: bool = False,
) -> None:
    """Apply the resolution outcome for one credential reference: leave
    usable ones alone, clear stale optional ones in-memory, or raise
    `GraphActivationError` for required + unusable ones.

    Treats both `None` (credential missing from DB) and an exception
    (OAuth refresh raised, infra error) as "unusable" — failures are
    logged here so the caller doesn't have to.
    """
    if isinstance(result, SharedCredentialsRefusedError):
        raise GraphActivationError(str(result))

    refresh_error: str | None = None
    unavailable = False
    if isinstance(result, BaseException):
        # Distinguish known credential-side failures (OAuth refresh rejected,
        # 401/403 from the provider) from infra failures (DB pool exhaustion,
        # Redis timeout, TypeError, …) so the latter show up at error level
        # with a stack trace instead of being silently misreported as
        # "please reconnect".
        error_str = repr(result).lower()
        is_known_credential_error = any(
            sig in error_str
            for sig in (
                "invalid_grant",
                "invalid_token",
                "unauthorized",
                "forbidden",
                " 401",
                " 403",
            )
        )
        log_message = (
            f"Node #{new_node.id}: failed to load credentials "
            f"#{creds_meta['id']} for '{creds_field_name}': {result!r}"
        )
        if is_known_credential_error:
            logger.warning(log_message)
            # The provider's refusal describes the user's own credential.
            refresh_error = str(result) or result.__class__.__name__
        else:
            logger.error(log_message, exc_info=result)
            # Ours, and can name a host or a pool: it stays in the log.
            unavailable = True
        resolved = None
    else:
        resolved = result

    if resolved:
        return

    # If the credential field is optional (has a default in the schema, or
    # node metadata marks it optional), clear the stale reference instead
    # of blocking the save. An infra failure says nothing about the
    # credential, so keep the reference and fail below instead.
    if (
        _may_be_empty(new_node, creds_field_name, block_input_schema)
        and not unavailable
    ):
        # A stored node says "not configured" by leaving the key out, as the
        # builder does; an id-less object fails the field's credentials
        # schema anywhere it isn't cleared first.
        _preserve_legacy_autopilot_transport(new_node, creds_field_name)
        new_node.input_default.pop(creds_field_name, None)
        logger.warning(
            f"Node #{new_node.id}: cleared stale optional "
            f"credentials #{creds_meta['id']} for "
            f"'{creds_field_name}'"
        )
        return

    # User-facing reference: prefer the credential's user-set title and the
    # block name over internal UUIDs, since users can't act on them. UUIDs
    # still appear in the warning/error log above for support lookups.
    credential_label = (
        f'"{creds_meta["title"]}" {creds_meta["provider"]}'
        if creds_meta.get("title")
        else creds_meta.get("provider", "unknown")
    )
    credential_ref = (
        f"The {credential_label} credential used by the " f"{new_node.block.name} node"
    )

    if refresh_error:
        raise GraphActivationError(
            f"{credential_ref} could not be loaded ({refresh_error}). "
            "It may have been revoked or its access expired — please "
            "reconnect this integration and try again."
        )
    if unavailable:
        raise GraphActivationError(
            f"{credential_ref} could not be loaded just now. Please try again."
        )
    if in_another_organization:
        raise GraphActivationError(
            f"{credential_ref} is connected in another of your organizations, not in "
            "this one. Please connect it here or pick a different credential, and "
            "try again."
        )
    raise GraphActivationError(
        f"{credential_ref} no longer exists. Please pick a different "
        "credential and try again."
    )


def _may_be_empty(
    node: "Node | NodeModel", creds_field_name: str, block_input_schema: BlockSchema
) -> bool:
    return (
        node.credentials_optional
        or creds_field_name not in block_input_schema.get_required_fields()
    )


def _preserve_legacy_autopilot_transport(
    new_node: "Node | NodeModel", creds_field_name: str
) -> None:
    """A submitted legacy AutoPilot node encodes ChatGPT billing as the
    presence of `codex_credentials` and has no `transport`. Persist that
    choice before dropping a deleted reference so `AutoPilotBlock.run`
    reports the missing connection instead of billing platform credits.
    """
    if creds_field_name != "codex_credentials":
        return
    if new_node.input_default.get("transport") is not None:
        return
    if new_node.block_id != AUTOPILOT_BLOCK_ID:
        return
    new_node.input_default["transport"] = AutoPilotTransport.CODEX_APP_SERVER.value


async def on_graph_deactivate(graph: "GraphModel", user_id: str):
    """
    Hook to be called when a graph is deactivated/deleted.

    ⚠️ Assuming node entities are not re-used between graph versions, ⚠️
    this hook calls `on_node_deactivate` on all nodes in `graph`.
    """
    # A webhook registered earlier on a platform key must still deregister.
    get_credentials = credentials_manager.scoped(graph.organization_id).cached_getter(
        user_id, allow_sdk_default=True
    )
    updated_nodes = []
    for node in graph.nodes:
        block_input_schema = cast(BlockSchema, node.block.input_schema)

        # First resolved credential wins. Assigning unconditionally per field
        # meant a block with several credential fields passed only the last
        # one, and a failed lookup on that last field discarded a credential
        # an earlier field had resolved successfully.
        node_credentials = None
        for creds_field_name in block_input_schema.get_credentials_fields():
            # Same shape guard as activation: a meta without `id` means no
            # credential was selected, and indexing it would raise KeyError.
            # Persisted graphs can carry this id-less shape, so deactivation
            # has to tolerate it.
            creds_meta = node.input_default.get(creds_field_name)
            if not creds_meta or not (creds_id := creds_meta.get("id")):
                continue
            resolved = await get_credentials(creds_id)
            if not resolved:
                logger.warning(
                    f"Node #{node.id} input '{creds_field_name}' referenced "
                    f"non-existent credentials #{creds_id}"
                )
                continue
            if node_credentials is None:
                node_credentials = resolved

        updated_node = await on_node_deactivate(
            user_id, node, credentials=node_credentials
        )
        updated_nodes.append(updated_node)

    graph.nodes = updated_nodes
    return graph


async def on_node_deactivate(
    user_id: str,
    node: "NodeModel",
    *,
    credentials: Optional["Credentials"] = None,
    webhooks_manager: Optional["BaseWebhooksManager"] = None,
) -> "NodeModel":
    """Hook to be called when node is deactivated/deleted"""

    logger.debug(f"Deactivating node #{node.id}")
    block = node.block

    if not block.webhook_config:
        return node

    provider = block.webhook_config.provider
    if not supports_webhooks(provider):
        raise ValueError(
            f"Block #{block.id} has webhook_config for provider {provider} "
            "which does not support webhooks"
        )

    webhooks_manager = get_webhook_manager(provider)

    if webhook_id := node.webhook_id:
        logger.warning(
            f"Node #{node.id} still attached to webhook #{mask_credential(webhook_id)} - "
            "did migration by `migrate_legacy_triggered_graphs` fail? "
            "Triggered nodes are deprecated since Significant-Gravitas/AutoGPT#10418."
        )
        webhook = await get_webhook(webhook_id)

        # Detach webhook from node
        logger.debug(f"Detaching webhook from node #{node.id}")
        updated_node = await set_node_webhook(node.id, None)

        # Prune and deregister the webhook if it is no longer used anywhere
        logger.debug(
            f"Pruning{' and deregistering' if credentials else ''} "
            f"webhook #{mask_credential(webhook_id)}"
        )
        if webhook.credentials_id:
            await prune_webhook_with_credential_lease(user_id, webhook)
        else:
            await webhooks_manager.prune_webhook_if_dangling(user_id, webhook_id, None)
        if (
            cast(BlockSchema, block.input_schema).get_credentials_fields()
            and not credentials
        ):
            logger.warning(
                f"Cannot deregister webhook #{mask_credential(webhook_id)}: credentials "
                f"#{webhook.credentials_id} not available "
                f"({webhook.provider.value} webhook ID: {webhook.provider_webhook_id})"
            )
        return updated_node

    logger.debug(f"Node #{node.id} has no webhook_id, returning")
    return node
