"""Setting up webhook-triggered presets for library agents.

Shared by the ``POST /presets/setup-trigger`` route and the copilot
``setup_agent_webhook_trigger`` tool, so the webhook-preset creation logic lives
in one place. Exposed as a DatabaseManager RPC endpoint (see ``db_manager.py``)
because the copilot tool runs without a connected Prisma client.
"""

import asyncio
import functools
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from backend.api.features.experts import experts_db
from backend.api.features.orgs.db import resolve_member_tenancy
from backend.data import tenancy
from backend.data.graph import get_graph
from backend.data.integrations import Webhook, get_webhook
from backend.data.keyed_writes import answering_a_resend
from backend.data.model import CredentialsMetaInput, GraphInput
from backend.data.scoped_writes import checked_writes, refuse_without_access
from backend.data.tenancy import agent_graph_attachment_barrier
from backend.executor.utils import (
    _enforce_expert_credential_scope,
    make_node_credentials_input_map,
    validate_and_construct_node_execution_input,
)
from backend.integrations.webhooks import get_webhook_manager, supports_webhooks
from backend.integrations.webhooks.utils import (
    prune_webhook_with_credential_lease,
    setup_webhook_for_block,
)
from backend.util.exceptions import (
    InvalidInputError,
    MissingConfigError,
    NotFoundError,
    WebhookRegistrationError,
)
from backend.util.url_redaction import mask_credential

from . import db
from . import model as models
from .model import (
    NODE_INPUT_MASK_PREFIX,
    is_trigger_config_entry,
    node_input_mask_key,
    split_trigger_inputs,
)

logger = logging.getLogger(__name__)


def _in_place_setup_timeout() -> float:
    """How long, in seconds, a provider that changes a live webhook in place
    may take inside a preset write's check: two thirds of the time the check's
    transaction may stay open (`tenancy.TRANSACTION_TIMEOUT`, read when the
    setup runs), so a removal waits at most this long, and the provider call
    alone never outlives the check. Without it the call would have
    `Requests()`'s own limit, aiohttp's five minutes."""
    return tenancy.TRANSACTION_TIMEOUT.total_seconds() * 2 / 3


WebhookSetup = Callable[[], Awaitable[tuple[Webhook, None] | tuple[None, str]]]


def _changes_a_live_webhook(trigger_block: Any) -> bool:
    """Whether setting up *trigger_block*'s webhook can change one already
    live with its provider (`BaseWebhooksManager.CHANGES_LIVE_WEBHOOK_IN_PLACE`):
    then it runs inside the preset write's check, so a refused write changes
    nothing with the provider."""
    config = trigger_block.webhook_config
    return (
        config is not None
        and supports_webhooks(config.provider)
        and get_webhook_manager(config.provider).CHANGES_LIVE_WEBHOOK_IN_PLACE
    )


async def _set_up(setup: WebhookSetup, *, failure: str, in_place: bool) -> Webhook:
    """The webhook *setup* finds or makes, bounded when it changes a live one
    in place (it runs under a check then); *failure* explains a setup the
    provider's inputs don't allow.

    An in-place setup that runs out of time fails for good: sent again by the
    database manager's client, it would take the scope's locks again and call
    the provider again. Telegram's change is its `setWebhook` call, then the
    webhook row's update. If the bound runs out after Telegram has applied
    the call, Telegram sends the new events while the row and the preset keep
    the old ones. The trigger then gets only what both allow, since a delivery
    is matched against the preset's config, until a setup or update asks for
    events other than the row's, which calls `setWebhook` again: trying the
    same change again does.

    Raises:
        InvalidInputError: the setup found no webhook to use.
        WebhookRegistrationError: an in-place setup took longer than its bound.
    """
    if in_place:
        try:
            async with asyncio.timeout(_in_place_setup_timeout()):
                webhook, feedback = await setup()
        except TimeoutError as e:
            raise WebhookRegistrationError(
                f"{failure}: the provider took too long to confirm the change. "
                "Try again."
            ) from e
    else:
        webhook, feedback = await setup()
    if not webhook:
        raise InvalidInputError(f"{failure}: {feedback}")
    return webhook


_UPDATE_FAILURE = "Could not update trigger configuration"

_EXPERT_WORKSPACE_UNAVAILABLE = (
    "Your expert workspace is still being set up. Try again shortly."
)


async def _resolve_private_expert_tenancy(
    user_id: str, expert_id: str, *, not_found_message: str
) -> tuple[str, str | None]:
    try:
        return await experts_db.resolve_private_expert_tenancy(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise NotFoundError(not_found_message) from e
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise MissingConfigError(_EXPERT_WORKSPACE_UNAVAILABLE) from e


async def setup_triggered_preset(
    *,
    user_id: str,
    graph_id: str,
    graph_version: int,
    name: str,
    description: str,
    trigger_config: dict[str, Any],
    agent_credentials: dict[str, CredentialsMetaInput],
    constant_inputs: dict[str, Any] | None = None,
    expert_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    preset_id: str | None = None,
) -> models.LibraryAgentPreset:
    """Set up a webhook-triggered preset (`_setup_triggered_preset`).

    *preset_id*, minted by the caller once per preset, is the new preset's
    id: a resend of this call, made when its answer was lost, finds the
    preset its first send made and answers with it, before a webhook is
    registered for it a second time."""
    if made := await db.preset_made(user_id, preset_id, graph_id):
        # Answered under the call's check, as the first send's answer was.
        async with checked_writes(user_id, organization_id, team_id, "create"):
            return made
    await refuse_without_access(user_id, organization_id, team_id, "create")
    return await _setup_triggered_preset(
        user_id=user_id,
        graph_id=graph_id,
        graph_version=graph_version,
        name=name,
        description=description,
        trigger_config=trigger_config,
        agent_credentials=agent_credentials,
        constant_inputs=constant_inputs,
        expert_id=expert_id,
        organization_id=organization_id,
        team_id=team_id,
        checked_in=(organization_id, team_id),
        preset_id=preset_id,
    )


async def _setup_triggered_preset(
    *,
    user_id: str,
    graph_id: str,
    graph_version: int,
    name: str,
    description: str,
    trigger_config: dict[str, Any],
    agent_credentials: dict[str, CredentialsMetaInput],
    constant_inputs: dict[str, Any] | None = None,
    expert_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    checked_in: tuple[str | None, str | None],
    preset_id: str | None = None,
) -> models.LibraryAgentPreset:
    """Create a webhook-triggered ``LibraryAgentPreset`` for the given graph,
    under *preset_id* when given.

    Sets up the webhook for the graph's trigger node — auto-registering it with
    the provider for auto-setup webhooks, or just minting the ingress URL for
    manual-setup webhooks — then creates a preset linked to that webhook. The
    returned preset has ``.webhook`` populated, so ``preset.webhook.url`` is the
    ingress URL to hand to the user for manual-setup webhooks.

    The preset's ``inputs`` hold the regular graph inputs (``constant_inputs``)
    plus the trigger config nested under a per-node ``_node_input_mask_{node_id}``
    key, so a graph can have both input nodes and a trigger node. The executor
    separates the two again (see ``_execute_webhook_preset_trigger``).

    Fetches the graph itself (rather than taking a ``GraphModel``) so it can run
    as an RPC endpoint without serializing the whole graph across the boundary.

    The webhook is registered with its provider before the preset's database
    writes and outside their barrier (`checked_writes`, for the scope the call
    asked for, *checked_in*). That scope can differ from the one the preset is
    written in: an expert's preset lives in its owner's private tenancy,
    resolved below, while the call is checked for the scope it named. Only
    the writes run under the scope's locks,
    and `create_preset` reads the graph again there. A webhook registered for
    a setup that then fails, refused by that barrier among others, is
    deregistered once nothing else uses it. A provider that changes a live
    webhook in place (Telegram's one webhook per bot, which another preset
    may share) is set up inside the barrier instead, bounded: a setup the
    barrier refuses never reaches it, and changes nothing there.

    Raises:
        NotFoundError: if the graph no longer exists / isn't accessible.
        MissingConfigError: if the private expert workspace is unavailable.
        InvalidInputError: if the graph has no webhook node, the given
            ``constant_inputs`` don't match the graph's input schema, or the
            webhook backend rejects the trigger config / credentials.
    """
    graph = await get_graph(
        graph_id,
        version=graph_version,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    if not graph:
        raise NotFoundError(f"Graph #{graph_id} is not accessible (anymore)")
    if not (trigger_node := graph.webhook_input_node):
        raise InvalidInputError(
            f"Graph #{graph_id} does not have a webhook trigger node"
        )

    if expert_id:
        expert_scope = await _resolve_private_expert_tenancy(
            user_id,
            expert_id,
            not_found_message=f"Expert #{expert_id} not found",
        )
        if organization_id is not None and expert_scope != (
            organization_id,
            team_id,
        ):
            raise NotFoundError(f"Expert #{expert_id} not found")
        organization_id, team_id = expert_scope
    elif organization_id is None:
        # Like a preset: the graph's org/team where the user belongs to it,
        # their own otherwise.
        organization_id, team_id = await resolve_member_tenancy(
            user_id, graph.organization_id, graph.team_id
        )

    # A Marketplace fallback returns the publisher's GraphModel. Tenant IDs
    # alone cannot identify ownership for personal resources because both the
    # publisher and consumer have a ``(None, None)`` scope. Require the exact
    # consumer library wrapper whenever the graph is not caller-owned, even
    # when those scalar scope values happen to match.
    if graph.user_id != user_id or (graph.organization_id, graph.team_id) != (
        organization_id,
        team_id,
    ):
        scoped_library_agent = await db.get_library_agent_by_graph_id(
            user_id,
            graph.id,
            graph.version,
            organization_id=organization_id,
            team_id_restriction=team_id,
            exact_scope=True,
        )
        if scoped_library_agent is None or (
            scoped_library_agent.organization_id,
            scoped_library_agent.team_id,
        ) != (organization_id, team_id):
            raise NotFoundError(f"Graph #{graph_id} is not accessible (anymore)")

    # ``expert_id`` is the calling context's authoritative scope: a session
    # expert for expert-scoped copilot sessions, ``None`` for Otto
    # sessions AND for the HTTP route (which resolves graph-match attribution
    # itself before calling in). No graph-match fallback here — re-attributing
    # an Otto session's preset to an expert would make it invisible to
    # that session's list/update/delete/run scope filters while its webhook
    # stays live. create_preset re-validates the expert under the same
    # transaction as the durable write.
    constant_inputs = constant_inputs or {}

    trigger_config_with_credentials = {
        **trigger_config,
        **(
            make_node_credentials_input_map(graph, agent_credentials).get(
                trigger_node.id
            )
            or {}
        ),
    }
    _refuse_graph_inputs_read_as_trigger_config(constant_inputs)
    preset_inputs = dict(constant_inputs)
    preset_inputs[node_input_mask_key(trigger_node.id)] = (
        trigger_config_with_credentials
    )

    # What create_preset stores, checked before any webhook is registered. `payload`
    # is not a row: delivery adds it to the trigger node's mask, counted below.
    # Setup counts the credential models themselves, because create_preset stores
    # them whole; an update counts stored_credential_inputs, the shape it writes.
    db.check_preset_text(name, description)
    db.check_preset_inputs({**preset_inputs, **agent_credentials}, user_id=user_id)
    await db.check_preset_count(user_id)

    # Validate the preset's inputs the same way the executor will — regular
    # inputs as graph inputs, trigger config as the trigger node's mask — so an
    # invalid preset is rejected before any webhook is registered. A placeholder
    # `payload` stands in for the (not-yet-received) webhook event, which the
    # trigger node requires to pass execution-input construction. It and the
    # credentials are the only inputs left unchecked. Checked in the preset's
    # own org/team, where its runs will be.
    try:
        await validate_and_construct_node_execution_input(
            graph_id=graph.id,
            user_id=user_id,
            graph_inputs=constant_inputs,
            graph_version=graph.version,
            graph_credentials_inputs=agent_credentials,
            nodes_input_masks={
                trigger_node.id: {**trigger_config_with_credentials, "payload": {}}
            },
            organization_id=organization_id,
            team_id_restriction=team_id,
            trigger_setup=True,
        )
    except ValueError as e:
        raise InvalidInputError(f"Invalid preset inputs: {e}")

    if expert_id:
        await _enforce_expert_credential_scope(user_id, expert_id, agent_credentials)

    setup: WebhookSetup = functools.partial(
        setup_webhook_for_block,
        user_id=user_id,
        trigger_block=trigger_node.block,
        trigger_config=trigger_config_with_credentials,
        organization_id=organization_id,
        team_id=team_id,
    )
    failure = "Could not set up webhook"
    new_webhook = None
    set_up_in_place: WebhookSetup | None = None
    if _changes_a_live_webhook(trigger_node.block):
        set_up_in_place = setup
    else:
        new_webhook = await _set_up(setup, failure=failure, in_place=False)

    try:
        async with checked_writes(user_id, *checked_in, "create"):
            if set_up_in_place is not None:
                new_webhook = await _set_up(
                    set_up_in_place, failure=failure, in_place=True
                )
            if new_webhook is None:
                # One branch above set it; never reached.
                raise RuntimeError("No webhook was set up for the trigger")
            created = await db.create_preset(
                user_id=user_id,
                preset=models.LibraryAgentPresetCreatable(
                    graph_id=graph.id,
                    graph_version=graph.version,
                    name=name,
                    description=description,
                    inputs=preset_inputs,
                    credentials=agent_credentials,
                    is_active=True,
                ),
                webhook_id=new_webhook.id,
                expert_id=expert_id,
                organization_id=organization_id,
                team_id=team_id,
                enforce_scope=True,
                preset_id=preset_id,
            )
    except Exception:
        # Until it is attached, a webhook registered for this setup is orphaned.
        if new_webhook is not None:
            await _prune_dangling_webhook(user_id, new_webhook.id)
        raise
    if new_webhook is not None and created.webhook_id != new_webhook.id:
        # Another send of this preset made it first, with a webhook of its
        # own: the one set up here is attached to nothing.
        await _prune_dangling_webhook(user_id, new_webhook.id)
    return created


async def update_triggered_preset(
    *,
    user_id: str,
    preset_id: str,
    inputs: GraphInput | None = None,
    credentials: dict[str, CredentialsMetaInput] | None = None,
    name: str | None = None,
    description: str | None = None,
    is_active: bool | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> models.LibraryAgentPreset:
    await refuse_without_access(user_id, organization_id, team_id, "create")
    return await _update_triggered_preset(
        user_id=user_id,
        preset_id=preset_id,
        inputs=inputs,
        credentials=credentials,
        name=name,
        description=description,
        is_active=is_active,
        organization_id=organization_id,
        team_id=team_id,
        enforce_team_scope=enforce_team_scope,
        checked_in=(organization_id, team_id),
    )


async def _update_triggered_preset(
    *,
    user_id: str,
    preset_id: str,
    inputs: GraphInput | None = None,
    credentials: dict[str, CredentialsMetaInput] | None = None,
    name: str | None = None,
    description: str | None = None,
    is_active: bool | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
    checked_in: tuple[str | None, str | None],
) -> models.LibraryAgentPreset:
    """Update a preset, re-registering its webhook if the trigger config changed.

    Shared by the ``PATCH /presets/{id}`` route and the copilot ``update_preset``
    tool. When both ``inputs`` and ``credentials`` are provided and the preset's
    graph has a webhook trigger node, the webhook is re-registered with the new
    config and the previously-attached webhook is pruned if it becomes dangling.
    Name/description/active-status changes don't touch the webhook.

    The new webhook is registered with its provider before the preset's
    database writes and outside their barrier (`checked_writes`, for the
    scope the call asked for, *checked_in*), and the old one deregistered
    after it: only the writes run under the scope's locks. A provider that
    changes a live webhook in place (Telegram) is set up inside the barrier
    instead, bounded, so an update the barrier refuses leaves the live
    webhook as it was.

    Raises:
        NotFoundError: if the preset (or, when reconfiguring, its graph) is gone.
        MissingConfigError: if the private expert workspace is unavailable.
        InvalidInputError: if the webhook backend rejects the new trigger config.
    """
    current = await db.get_preset(
        user_id,
        preset_id,
        organization_id,
        team_id,
        enforce_team_scope,
    )
    if not current:
        raise NotFoundError(f"Preset #{preset_id} not found")
    if current.expert_id:
        # As at setup, and before anything is registered with the provider.
        await _enforce_expert_credential_scope(user_id, current.expert_id, credentials)

    new_webhook = None
    set_up_in_place: WebhookSetup | None = None
    if inputs is not None and credentials is not None:
        # Refused before anything is registered with the provider.
        db.check_preset_text(name, description)
        graph = await get_graph(
            current.graph_id,
            current.graph_version,
            user_id=user_id,
            organization_id=current.organization_id,
            team_id=current.team_id,
        )
        if not graph:
            raise NotFoundError(
                f"Graph #{current.graph_id} is not accessible (anymore)"
            )
        trigger_node = graph.webhook_input_node
        mask_key = node_input_mask_key(trigger_node.id) if trigger_node else ""
        # A run-template preset on a trigger-bearing graph has no trigger to
        # reconfigure; a triggered one is attached or already holds the mask.
        if trigger_node and (
            current.webhook_id or mask_key in current.inputs or mask_key in inputs
        ):
            # A flat preset the boot backfill has not reached is read as delivery
            # reads it, and is stored nested below.
            if mask_key not in inputs and mask_key in current.inputs:
                raise InvalidInputError(
                    f"Missing trigger configuration for node {trigger_node.id}"
                )
            graph_inputs, trigger_config = split_trigger_inputs(inputs, trigger_node.id)
            if not isinstance(trigger_config, dict):
                raise InvalidInputError(
                    f"Trigger configuration for node {trigger_node.id} must be "
                    "an object"
                )
            _refuse_graph_inputs_read_as_trigger_config(graph_inputs)
            trigger_config_with_credentials = {
                **trigger_config,
                **(
                    make_node_credentials_input_map(graph, credentials).get(
                        trigger_node.id
                    )
                    or {}
                ),
            }
            # The stored mask overrides preset.credentials at execution, so it
            # must carry the new credentials, not the ones the caller echoed back.
            stored_inputs = {**graph_inputs, mask_key: trigger_config_with_credentials}
            # What update_preset stores, in the shape it stores it; `payload` is
            # the trigger node's, not a stored row — see setup_triggered_preset.
            db.check_preset_inputs(
                {**stored_inputs, **db.stored_credential_inputs(credentials)},
                user_id=user_id,
            )

            if current.expert_id:
                organization_id, team_id = await _resolve_private_expert_tenancy(
                    user_id,
                    current.expert_id,
                    not_found_message=f"Preset #{preset_id} not found",
                )
            else:
                # The preset's org/team where the user still belongs to it, their
                # own otherwise (which the scoped preset write below refuses).
                organization_id, team_id = await resolve_member_tenancy(
                    user_id, current.organization_id, current.team_id
                )

            # Validate as setup does, before the webhook is registered.
            try:
                await validate_and_construct_node_execution_input(
                    graph_id=graph.id,
                    user_id=user_id,
                    graph_inputs=graph_inputs,
                    graph_version=graph.version,
                    graph_credentials_inputs=credentials,
                    nodes_input_masks={
                        trigger_node.id: {
                            **trigger_config_with_credentials,
                            "payload": {},
                        }
                    },
                    organization_id=organization_id,
                    team_id_restriction=team_id,
                    trigger_setup=True,
                )
            except ValueError as e:
                raise InvalidInputError(f"Invalid preset inputs: {e}")

            setup = functools.partial(
                setup_webhook_for_block,
                user_id=user_id,
                trigger_block=trigger_node.block,
                trigger_config=trigger_config_with_credentials,
                for_preset_id=preset_id,
                organization_id=organization_id,
                team_id=team_id,
            )
            if _changes_a_live_webhook(trigger_node.block):
                set_up_in_place = setup
            else:
                new_webhook = await _set_up(
                    setup, failure=_UPDATE_FAILURE, in_place=False
                )
            inputs = stored_inputs

    replaced = None
    try:
        async with checked_writes(user_id, *checked_in, "create"):
            if set_up_in_place is not None:
                new_webhook = await _set_up(
                    set_up_in_place, failure=_UPDATE_FAILURE, in_place=True
                )
            async with agent_graph_attachment_barrier(current.graph_id):
                updated = await db.update_preset(
                    user_id=user_id,
                    preset_id=preset_id,
                    inputs=inputs,
                    credentials=credentials,
                    name=name,
                    description=description,
                    is_active=is_active,
                    organization_id=organization_id,
                    team_id=team_id,
                    enforce_team_scope=enforce_team_scope,
                )
                if new_webhook:
                    updated, replaced = await db.replace_preset_webhook(
                        user_id,
                        preset_id,
                        new_webhook.id,
                        organization_id,
                        team_id,
                        enforce_team_scope,
                    )
    except Exception:
        # Until it is attached, a webhook registered for this update is orphaned.
        if new_webhook and new_webhook.id != current.webhook_id:
            await _prune_dangling_webhook(user_id, new_webhook.id)
        # A failure after the swap committed (the barrier failing to end) leaves
        # the webhook it replaced attached to nothing. A prune only removes a
        # webhook nothing references, so each is safe to ask.
        await _prune_replaced(user_id, new_webhook, replaced)
        raise

    await _prune_replaced(user_id, new_webhook, replaced)
    return updated


async def _prune_replaced(
    user_id: str, new_webhook: Webhook | None, replaced: str | None
) -> None:
    """Clean up *replaced*, the webhook an update swapped out for
    *new_webhook*, if nothing references it any more: the one attached just
    before it, which a concurrent update may have changed since the update
    read the preset."""
    if new_webhook and replaced and replaced != new_webhook.id:
        await _prune_dangling_webhook(user_id, replaced)


async def delete_preset_with_webhook_cleanup(
    *,
    user_id: str,
    preset_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> None:
    """Delete a preset and prune its webhook if it becomes dangling.

    For the copilot ``delete_preset`` tool: the preset is deleted under the
    barrier (`delete_preset_detaching_webhook`), then its webhook is pruned
    (deregistered with the provider + deleted) if no other trigger references
    it, once the barrier has let go. The ``DELETE /presets/{id}`` routes, which
    hold a barrier of their own around the delete, prune after it.

    Raises:
        NotFoundError: if the preset doesn't exist for this user.
    """
    async with pruning_detached_webhooks(user_id) as detached:
        await delete_preset_detaching_webhook(
            user_id=user_id,
            preset_id=preset_id,
            detached=detached,
            organization_id=organization_id,
            team_id=team_id,
            enforce_team_scope=enforce_team_scope,
        )


@asynccontextmanager
async def pruning_detached_webhooks(user_id: str) -> AsyncIterator[list[str]]:
    """Prune each webhook a preset's delete inside detached
    (`delete_preset_detaching_webhook` adds it to the yielded list), if nothing
    references it any more. Pruning calls the webhook's provider, so enter
    this before any barrier: the barrier has then let go by the time it prunes.

    A delete that failed after detaching its webhook is pruned after too, then
    its error raised: the preset no longer references the webhook, so nothing
    else would prune it."""
    detached: list[str] = []
    try:
        yield detached
    except Exception:
        for webhook_id in detached:
            await _prune_dangling_webhook(user_id, webhook_id)
        raise
    for webhook_id in detached:
        await _prune_dangling_webhook(user_id, webhook_id)


async def delete_preset_detaching_webhook(
    *,
    user_id: str,
    preset_id: str,
    detached: list[str],
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> None:
    """Detach the preset's webhook and delete the preset under the barrier
    (`checked_writes`). The webhook is added to *detached* as soon as it is
    detached, whether or not the delete then fails, for the caller to prune
    once it holds no barrier of its own (`pruning_detached_webhooks`).

    A resend of this call (`answering_a_resend`), made by its client when the
    answer was lost, finds the preset already deleted, by its first send, and
    answers as that send did: deleted.

    Raises:
        NotFoundError: if the preset doesn't exist for this user.
    """
    async with checked_writes(user_id, organization_id, team_id, "delete"):
        preset = await db.get_preset(
            user_id,
            preset_id,
            organization_id,
            team_id,
            enforce_team_scope,
        )
        if not preset:
            if answering_a_resend():
                return
            raise NotFoundError(f"Preset #{preset_id} not found")
        async with agent_graph_attachment_barrier(preset.graph_id):
            await _delete_preset_locked(
                user_id=user_id,
                preset_id=preset_id,
                detached=detached,
                organization_id=organization_id,
                team_id=team_id,
                enforce_team_scope=enforce_team_scope,
            )


async def _delete_preset_locked(
    *,
    user_id: str,
    preset_id: str,
    detached: list[str],
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> None:
    """Detach the preset's webhook, adding it to *detached*, and delete the
    preset.

    Raises:
        NotFoundError: if the preset doesn't exist for this user.
    """
    preset = await db.get_preset(
        user_id,
        preset_id,
        organization_id,
        team_id,
        enforce_team_scope,
    )
    if not preset:
        raise NotFoundError(f"Preset #{preset_id} not found")

    if preset.webhook_id:
        await db.set_preset_webhook(
            user_id,
            preset_id,
            None,
            organization_id,
            team_id,
            enforce_team_scope,
        )
        detached.append(preset.webhook_id)

    await db.delete_preset(
        user_id,
        preset_id,
        organization_id,
        team_id,
        enforce_team_scope,
    )


def refuse_direct_run(preset: models.LibraryAgentPreset) -> None:
    """Refuse running a webhook-triggered preset by hand: its trigger node only
    gets a payload from a delivery, so the run could never start."""
    if preset.webhook_id:
        raise InvalidInputError(
            "This preset runs when its webhook trigger fires, "
            "so it can't be run directly"
        )


def _refuse_graph_inputs_read_as_trigger_config(graph_inputs: GraphInput) -> None:
    # A reader without the graph would take such an input for the trigger config.
    for name, value in graph_inputs.items():
        if is_trigger_config_entry(name, value):
            raise InvalidInputError(
                f"Input {name!r} can't hold an object: names starting with "
                f"{NODE_INPUT_MASK_PREFIX!r} are reserved for trigger settings"
            )


async def _prune_dangling_webhook(user_id: str, webhook_id: str) -> None:
    """Deregister + delete a webhook if no trigger references it anymore.

    Best-effort: webhook cleanup runs *after* the preset update/delete is
    committed, so a failure here (e.g. provider deregister error) must not fail
    the whole mutation — it would leave the preset state correct but raise to the
    caller. We log and move on; at worst the webhook lingers and is pruned later.
    """
    try:
        webhook = await get_webhook(webhook_id)
        await prune_webhook_with_credential_lease(user_id, webhook)
    except Exception as e:
        logger.warning(
            f"Best-effort prune of webhook #{mask_credential(webhook_id)} failed: {e}"
        )
