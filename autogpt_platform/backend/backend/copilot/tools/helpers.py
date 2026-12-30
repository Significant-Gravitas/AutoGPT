"""Shared helpers for chat tools."""

import asyncio
import json
import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from backend.blocks import BlockType, get_block
from backend.blocks._base import AnyBlockSchema
from backend.blocks._person import refusal_for_a_teams_expert
from backend.blocks.helpers.review import ReviewReadError
from backend.copilot.capabilities import block_meta
from backend.copilot.capabilities.block_meta import get_block_provider
from backend.copilot.constants import (
    COPILOT_NODE_PREFIX,
    COPILOT_SESSION_PREFIX,
    MAX_TOOL_WAIT_SECONDS,
)
from backend.copilot.context import get_current_permissions, is_unattended_turn
from backend.copilot.credential_selection import (
    host_selection_key,
    turn_credential_pins,
)
from backend.copilot.model import ChatSession
from backend.copilot.pending_messages import finish_despite_cancellation
from backend.copilot.permissions import denied_block_providers
from backend.copilot.providers import SUPPORTED_PROVIDERS
from backend.copilot.sdk.env import config as chat_config
from backend.copilot.sdk.file_ref import FileRefExpansionError, expand_file_refs_in_args
from backend.copilot.tool_display import emit_tool_display_name
from backend.copilot.tree import charge_credits
from backend.data.acting_for import closing_out
from backend.data.credit import UsageTransactionMetadata
from backend.data.db_accessors import (
    credit_db,
    expert_limits_db,
    spend_approval_db,
    user_db,
    workspace_db,
)
from backend.data.execution import ExecutionContext
from backend.data.expert_spend import SpendReceipt, add_weekly_spend
from backend.data.model import (
    USER_TIMEZONE_NOT_SET,
    APIKeyCredentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
)
from backend.executor.auto_credentials import (
    MissingAutoCredentialsError,
    acquire_auto_credentials,
    picked_credential_ids,
)
from backend.executor.billing import (
    _block_has_paid_cost_entry,
    _with_stop_estimate,
    billed_org_id,
)
from backend.executor.simulator import simulate_block
from backend.executor.utils import _bills_own_wallet, block_usage_cost
from backend.integrations.codex.access import enforce_codex_access
from backend.integrations.credential_lease import (
    CredentialLease,
    iterate_with_credential_lease_guard,
)
from backend.integrations.credential_scope import acting_team_expert
from backend.integrations.credentials_store import (
    is_system_credential,
    provider_matches,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import turn_connections
from backend.integrations.oauth.refresh_failure import CredentialsNeedReconnectError
from backend.integrations.providers import ProviderName
from backend.util.exceptions import (
    BlockError,
    BlockInputError,
    ExpertRunPausedError,
    InsufficientBalanceError,
)
from backend.util.file import separate_exec_files
from backend.util.json import to_dict
from backend.util.request import HTTPClientError
from backend.util.settings import Settings
from backend.util.type import ConversionError, coerce_inputs_to_schema

from .ayrshare_managed import is_ayrshare, is_not_linked_error
from .ayrshare_managed import not_linked_response as ayrshare_not_linked_response
from .ayrshare_managed import provision_for_block as provision_ayrshare_for_block
from .chat_platform_hint import bot_link_hint
from .credential_gaps import annotate_credential_gaps, credentials_for_gaps
from .expert_scope import (
    CredentialScopeSnapshot,
    annotate_expert_grants,
    provider_slug,
    ungranted_credential_hint,
)
from .models import (
    BlockOutputResponse,
    CredentialRejection,
    ErrorResponse,
    InputValidationErrorResponse,
    ReviewRequiredResponse,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
)
from .review_card import review_card_location
from .utils import (
    build_missing_credentials_from_field_info,
    credential_rejection_status,
    get_user_credentials,
    is_per_target_credential,
    match_credentials_to_requirements,
    sanitize_provider_message,
)

logger = logging.getLogger(__name__)

# The least a block priced on its usage is debited before it runs, where the
# executor has no estimate of its cost (see ``_pre_run_charge``).
_MIN_USAGE_PRICED_DEBIT = 1


def get_inputs_from_schema(
    input_schema: dict[str, Any],
    exclude_fields: set[str] | None = None,
    input_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract input field info from JSON schema.

    When *input_data* is provided, each field's ``value`` key is populated
    with the value the CoPilot already supplied — so the frontend can
    prefill the form instead of showing empty inputs.  Fields marked
    ``advanced`` in the schema are flagged so the frontend can hide them
    by default (matching the builder behaviour).
    """
    if not isinstance(input_schema, dict):
        return []

    exclude = exclude_fields or set()
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    provided = input_data or {}

    results: list[dict[str, Any]] = []
    for name, schema in properties.items():
        if name in exclude:
            continue
        # Pass the schema through verbatim so the frontend's generic custom
        # field dispatch (keyed on `format` / json_schema_extra) gets every
        # hint it needs — any block-specific whitelist here would silently
        # downgrade new picker/widget formats to plain text inputs.
        entry: dict[str, Any] = {
            **schema,
            "name": name,
            "title": schema.get("title", name),
            "type": schema.get("type", "string"),
            "description": schema.get("description", ""),
            "required": name in required,
            "default": schema.get("default"),
            "advanced": schema.get("advanced", False),
        }
        if name in provided:
            entry["value"] = provided[name]
        results.append(entry)
    return results


def is_picker_field(schema: Any) -> bool:
    """A field a platform-rendered picker fills.

    Google Drive's picker attaches hidden credentials to the chosen file, so a
    bare ID or URL typed into the chat can never stand in for it. A
    ``resource_picker`` (an Airtable base) lists what the user's own account
    holds, so they choose by name instead of digging an id out of a URL.
    """
    return isinstance(schema, dict) and (
        schema.get("format") == "google-drive-picker"
        or "auto_credentials" in schema
        or "resource_picker" in schema
    )


def missing_picker_fields(
    input_schema: dict[str, Any], required: set[str], input_data: dict[str, Any]
) -> list[str]:
    """Required picker inputs the call leaves unpicked. The prompt tells the
    model to pass an unpicked field as null, so an empty value is as missing
    as an absent one. A call with any of these only shows its setup card."""
    properties = input_schema.get("properties", {})
    return sorted(
        f
        for f in required
        if input_data.get(f) in (None, "") and is_picker_field(properties.get(f))
    )


def get_picker_inputs_from_schema(
    input_schema: dict[str, Any],
    exclude_fields: set[str] | None = None,
    input_data: dict[str, Any] | None = None,
    picker_credentials: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Inputs a setup card should render: picker-backed fields only.

    Every other input is collected in the chat by the CoPilot asking the
    user, so the card carries no form for them. ``picker_credentials`` maps a
    provider to the credential the run will use, which a resource picker
    lists with.
    """
    entries = [
        _with_picker_credentials(entry, picker_credentials or {})
        for entry in get_inputs_from_schema(
            input_schema, exclude_fields=exclude_fields, input_data=input_data
        )
        if is_picker_field(entry)
    ]
    return [entry for entry in entries if entry is not None]


def _with_picker_credentials(
    entry: dict[str, Any], by_provider: dict[str, str]
) -> dict[str, Any] | None:
    """A resource picker lists with the account the run will use. Without
    one there is nothing to list, so the card signs in first and the picker
    follows when the call runs again."""
    picker = entry.get("resource_picker")
    if not isinstance(picker, dict):
        return entry
    credentials_id = by_provider.get(str(picker.get("provider")))
    if not credentials_id:
        return None
    return {**entry, "resource_picker": {**picker, "credentials_id": credentials_id}}


def _unattended_picker_error(
    block_name: str,
    input_schema: dict[str, Any],
    fields: list[str],
    session_id: str,
) -> ErrorResponse:
    """A card in a turn nobody watches is never answered, so say what the
    user must choose, the way a missing credential is reported."""
    titles = " and ".join(_field_titles(input_schema, fields))
    logger.warning(
        "Unattended copilot turn in session %s: %s needs %s picked",
        session_id,
        block_name,
        titles,
    )
    return ErrorResponse(
        message=(
            f"This step did not run: it needs the user's {titles}, which they "
            "choose in a card, and nobody is watching this run. Tell them to "
            "pick it in a chat, then it can run unattended."
        ),
        session_id=session_id,
    ).from_outside()


def _field_titles(input_schema: dict[str, Any], fields: list[str]) -> list[str]:
    properties = input_schema.get("properties", {})
    return [str(properties.get(f, {}).get("title") or f) for f in fields]


def _picker_message(input_schema: dict[str, Any], fields: list[str]) -> str:
    """The card's line for a pick: shown to the user as well as the model, so
    it names each field by its title, never its key."""
    titles = _field_titles(input_schema, fields)
    return (
        f"Choose your {' and '.join(titles)} in the card below. The step runs "
        "again with your choice."
    )


async def _charge_block_credits(
    _credit_db: Any,
    *,
    user_id: str,
    block_name: str,
    block_id: str,
    node_exec_id: str,
    cost: int,
    cost_filter: dict[str, Any],
    session_id: str,
    expert_id: str | None = None,
    paying_org_id: str | None = None,
    team_id: str | None = None,
) -> SpendReceipt | None:
    """Debit a block run before it starts, from the wallet that pays for it
    (``_spend_on_run_wallet``).

    The spend checks the balance and debits in one atomic step, so it is the
    only balance check: it raises ``InsufficientBalanceError`` when the
    balance cannot cover ``cost``, and any other failure propagates too, so
    the caller never runs a block it could not charge for. ``expert_id`` also
    meters the charge on the expert's spend counters; the receipt names the
    counters that took it, for the run's settlement to give back from.
    """
    await _spend_on_run_wallet(
        _credit_db,
        user_id=user_id,
        paying_org_id=paying_org_id,
        team_id=team_id,
        cost=cost,
        metadata=UsageTransactionMetadata(
            chat_session_id=session_id,
            node_exec_id=node_exec_id,
            block_id=block_id,
            block=block_name,
            input=cost_filter,
            reason="copilot_block_execution",
        ),
        # Minted once for the debit: the database manager's client sends it
        # again with the same key when an answer is lost, and the key keeps
        # the resend from debiting twice.
        transaction_key=str(uuid.uuid4()),
    )
    try:
        # Before the expert metering, which can fail after the debit landed.
        await charge_credits(user_id, lambda: cost)
        if expert_id:
            return await add_weekly_spend(expert_id, cost)
    except Exception as e:
        # The debit landed, so the run is paid for and goes ahead; only the
        # chat's spend metering missed it. Log it for reconciliation.
        logger.error(
            "SPEND_METERING_MISSED: block debited but spend metering "
            "failed — user_id=%s, block_id=%s, node_exec_id=%s, cost=%s: %s",
            user_id,
            block_id,
            node_exec_id,
            cost,
            e,
            extra={
                "json_fields": {
                    "spend_metering_missed": True,
                    "user_id": user_id,
                    "cost": str(cost),
                }
            },
        )
    return None


async def execute_block(
    *,
    block: AnyBlockSchema,
    block_id: str,
    input_data: dict[str, Any],
    user_id: str,
    session_id: str,
    node_exec_id: str,
    matched_credentials: dict[str, CredentialsMetaInput],
    dry_run: bool,
    organization_id: str | None = None,
    team_id: str | None = None,
    expert_id: str | None = None,
) -> ToolResponseBase:
    """Execute a block with full context setup, credential injection, and error handling.

    ``expert_id`` is the session's expert; it attributes the run so
    ``workspace://`` inputs resolve inside that expert's file scope.

    This is the shared execution path used by both ``run_capability`` and
    ``resume_capability`` (after an approval).

    Returns:
        BlockOutputResponse on success, ErrorResponse on failure.
    """
    # Dry-run path: simulate the block with an LLM, no real execution.
    if dry_run:
        try:
            # Coerce types to match the block's input schema, same as real execution.
            # This ensures the simulated preview is consistent with real execution
            # (e.g., "42" → 42, string booleans → bool, enum defaults applied).
            coerce_inputs_to_schema(input_data, block.input_schema)
            outputs: dict[str, list[Any]] = defaultdict(list)
            async for output_name, output_data in simulate_block(
                block, input_data, user_id=user_id, org_id=organization_id
            ):
                outputs[output_name].append(output_data)
            # simulator signals internal failure via ("error", "[SIMULATOR ERROR …]")
            sim_error = outputs.get("error", [])
            if (
                sim_error
                and isinstance(sim_error[0], str)
                and sim_error[0].startswith("[SIMULATOR ERROR")
            ):
                return ErrorResponse(
                    message=sim_error[0],
                    error=sim_error[0],
                    session_id=session_id,
                ).from_outside(sim_error[0])

            # Encoded like the real run's outputs below.
            encoded = _encode_outputs(outputs)
            return BlockOutputResponse(
                message=f"Block '{block.name}' executed successfully",
                block_id=block_id,
                block_name=block.name,
                outputs=encoded,
                provider=get_block_provider(block),
                success=True,
                is_dry_run=True,
                session_id=session_id,
            ).from_outside(encoded)
        except ConversionError as e:
            return _bad_input_response(block, e, session_id)
        except Exception as e:
            logger.error("Dry-run simulation failed: %s", e, exc_info=True)
            return ErrorResponse(
                message=f"Dry-run simulation failed: {e}",
                error=str(e),
                session_id=session_id,
            ).from_outside(str(e))

    try:
        workspace = await workspace_db().get_or_create_workspace(user_id)
        # get_user_by_id raises ValueError on missing user; an orphaned
        # session's block call still runs, with no profile timezone.
        try:
            user_timezone = (await user_db().get_user_by_id(user_id)).timezone
        except ValueError:
            user_timezone = USER_TIMEZONE_NOT_SET

        synthetic_graph_id = f"{COPILOT_SESSION_PREFIX}{session_id}"
        synthetic_node_id = f"{COPILOT_NODE_PREFIX}{block_id}"

        execution_context = ExecutionContext(
            user_id=user_id,
            graph_id=synthetic_graph_id,
            graph_exec_id=synthetic_graph_id,
            graph_version=1,
            node_id=synthetic_node_id,
            node_exec_id=node_exec_id,
            workspace_id=workspace.id,
            session_id=session_id,
            user_timezone=user_timezone,
            organization_id=organization_id,
            team_id=team_id,
            # The wallet that pays, decided once as the executor decides a
            # queued run's: the debit, the settlement and a refund all use it.
            bills_own_wallet=await _bills_own_wallet(user_id, organization_id),
            expert_id=expert_id,
        )
        paying_org_id = billed_org_id(execution_context)

        exec_kwargs: dict[str, Any] = {
            "user_id": user_id,
            "execution_context": execution_context,
            "workspace_id": workspace.id,
            "graph_exec_id": synthetic_graph_id,
            "node_exec_id": node_exec_id,
            "node_id": synthetic_node_id,
            "graph_version": 1,
            "graph_id": synthetic_graph_id,
        }

        # Inject credentials
        creds_manager = turn_connections(IntegrationCredentialsManager()).scoped(
            organization_id
        )
        credential_leases: dict[str, CredentialLease] = {}
        credential_field_name = "credentials"
        # A file from the picker names the login the block runs with, so that
        # one stands in for the matched one here and in a reconnect card.
        picked = picked_credential_ids(block.input_schema, input_data)
        matched_credentials = {
            name: (
                meta.model_copy(update={"id": picked[name], "title": None})
                if name in picked and picked[name] != meta.id
                else meta
            )
            for name, meta in matched_credentials.items()
        }
        try:
            for field_name, cred_meta in matched_credentials.items():
                credential_field_name = field_name
                # Always overwrite: the block runs with the resolved
                # credential below, so the input it is priced on must name
                # that same credential, not whatever the model passed.
                input_data[field_name] = cred_meta.model_dump()
                if field_name in picked:
                    # acquire_auto_credentials leases it below; a lease here
                    # too would make that one wait for this run's own lock.
                    continue
                if cred_meta.provider == ProviderName.CODEX:
                    lease = await creds_manager.acquire_lease(user_id, cred_meta.id)
                    credential_leases[field_name] = lease
                    credentials = lease.credentials
                    if not (
                        provider_matches(credentials.provider, cred_meta.provider)
                        and credentials.type == cred_meta.type
                    ):
                        raise ValueError
                    await enforce_codex_access(user_id)
                    exec_kwargs[field_name] = credentials
                    continue

                try:
                    lease = await creds_manager.acquire_lease(user_id, cred_meta.id)
                    credential_leases[field_name] = lease
                    credentials = lease.credentials
                except HTTPClientError as e:
                    # The provider refused the refresh (revoked grant, expired
                    # refresh token). The user can only fix that by
                    # reconnecting, so hand them the card (or, with nobody
                    # watching, an error naming the account) rather than a
                    # bare failure.
                    # Anything else (store, config, handler setup) is not
                    # theirs to fix and takes the usual error path below.
                    await _release_credential_leases(credential_leases)
                    return _credential_rejected_response(
                        block=block,
                        block_id=block_id,
                        input_data=input_data,
                        matched_credentials={field_name: cred_meta},
                        session_id=session_id,
                        status_code=credential_rejection_status(e),
                        exc=e,
                    )
                except Exception:
                    # Not the provider's doing (store, config, handler setup),
                    # so not the user's to fix, and its text can name internal
                    # ids: a fixed message, with the detail kept to the log.
                    logger.exception(
                        "Could not load credential for block %s", block.name
                    )
                    await _release_credential_leases(credential_leases)
                    return ErrorResponse(
                        message=f"Failed to retrieve credentials for {field_name}",
                        session_id=session_id,
                    ).from_outside()
                if not (
                    provider_matches(credentials.provider, cred_meta.provider)
                    and credentials.type == cred_meta.type
                ):
                    await _release_credential_leases(credential_leases)
                    return ErrorResponse(
                        message=f"Failed to retrieve credentials for {field_name}",
                        session_id=session_id,
                    ).from_outside()
                if (
                    isinstance(credentials, APIKeyCredentials)
                    and credentials.is_expired()
                ):
                    await _release_credential_leases(credential_leases)
                    return _credential_rejected_response(
                        block=block,
                        block_id=block_id,
                        input_data=input_data,
                        matched_credentials={field_name: cred_meta},
                        session_id=session_id,
                        status_code=None,
                        exc=credentials.expired_error(user_timezone),
                        expired=True,
                    )
                exec_kwargs[field_name] = credentials
        except ValueError:
            await _release_credential_leases(credential_leases)
            return ErrorResponse(
                message=f"Failed to retrieve credentials for {credential_field_name}",
                session_id=session_id,
            ).from_outside()
        except BaseException:
            await _release_credential_leases(credential_leases)
            raise

        if credential_leases:
            exec_kwargs["credential_leases"] = credential_leases

        # Auto-credentials (picker-populated fields like GoogleDriveFileField).
        # If the picker hasn't been filled, surface the existing setup-card so
        # the user can pick inline via FormRenderer's google-drive-picker; the
        # LLM re-invokes this tool once input_data carries `_credentials_id`.
        auto_leases: list[CredentialLease] = []
        try:
            auto_extra_kwargs, auto_leases = await acquire_auto_credentials(
                input_model=block.input_schema,
                input_data=input_data,
                creds_manager=creds_manager,
                user_id=user_id,
                expert_id=expert_id,
            )
        except HTTPClientError as e:
            # The picked login's refresh was refused: the same card as above.
            await _release_credential_leases(credential_leases)
            return _credential_rejected_response(
                block=block,
                block_id=block_id,
                input_data=input_data,
                matched_credentials=matched_credentials,
                session_id=session_id,
                status_code=credential_rejection_status(e),
                exc=e,
            )
        except MissingAutoCredentialsError as e:
            await _release_credential_leases(credential_leases)
            input_schema = block.input_schema.jsonschema()
            credentials_fields = set(block.input_schema.get_credentials_fields().keys())
            return SetupRequirementsResponse(
                message=str(e),
                session_id=session_id,
                setup_info=SetupInfo(
                    agent_id=block_id,
                    agent_name=block.name,
                    user_readiness=UserReadiness(
                        has_all_credentials=True,
                        missing_credentials={},
                        ready_to_run=False,
                    ),
                    requirements={
                        "credentials": [],
                        "inputs": get_picker_inputs_from_schema(
                            input_schema,
                            exclude_fields=credentials_fields,
                            input_data=input_data,
                        ),
                        "execution_modes": ["immediate"],
                    },
                ),
                graph_id=None,
                graph_version=None,
            ).from_outside()
        except ValueError as e:
            await _release_credential_leases(credential_leases)
            # Our wording around the model's own input: nothing from outside.
            return ErrorResponse(
                message=str(e), error=str(e), session_id=session_id
            ).from_outside()
        except BaseException:
            await _release_credential_leases(credential_leases)
            raise

        # Everything from here owns the auto-cred locks; wrap so any early
        # return / exception (coerce, credit check, execution, etc.) still
        # releases them. Previously a raise between the acquire and the
        # inner wait_for try could strand locks until Redis TTL.
        try:
            exec_kwargs.update(auto_extra_kwargs)

            # Coerce non-matching data types to the expected input schema.
            coerce_inputs_to_schema(input_data, block.input_schema)

            # Debited before it runs, as the graph executor charges a node,
            # and settled to what the run cost once it ends (below).
            cost, cost_filter = _pre_run_charge(block, input_data)
            refused, metered = await _debit_block_run(
                block=block,
                input_data=input_data,
                cost=cost,
                cost_filter=cost_filter,
                user_id=user_id,
                session_id=session_id,
                node_exec_id=node_exec_id,
                expert_id=expert_id,
                paying_org_id=paying_org_id,
                team_id=team_id,
            )
            if refused is not None:
                return refused

            # Execute the block under the shared MCP wait cap. A block is
            # expected to finish in MAX_TOOL_WAIT_SECONDS; if it doesn't, the
            # MCP handler would block the stream close to the idle timeout.
            # wait_for cancels the generator on timeout; the run is still
            # settled, since external side effects may already have landed.
            outputs: dict[str, list[Any]] = defaultdict(list)
            started = perf_counter()
            refunded = stopped = False
            try:
                with separate_exec_files(synthetic_graph_id):
                    await asyncio.wait_for(
                        _collect_block_outputs(
                            block,
                            input_data,
                            exec_kwargs,
                            outputs,
                            [*credential_leases.values(), *auto_leases],
                        ),
                        timeout=MAX_TOOL_WAIT_SECONDS,
                    )
                # The judge locates the outside parts as placed, so declare these.
                encoded = _encode_outputs(outputs)
                return BlockOutputResponse(
                    message=f"Block '{block.name}' executed successfully",
                    block_id=block_id,
                    block_name=block.name,
                    outputs=encoded,
                    provider=get_block_provider(block),
                    success=True,
                    session_id=session_id,
                ).from_outside(encoded)
            except BlockError as e:
                # A setup card (connect or reconnect), or a saved review that
                # could not be read, before any output means the provider did
                # no work, so it stays free.
                if (
                    cost > 0
                    and not outputs
                    and (
                        _is_setup_card_failure(block, e, matched_credentials)
                        or isinstance(e.__cause__, ReviewReadError)
                    )
                ):
                    refunded = True
                    await asyncio.shield(
                        _refund_block_run(
                            block=block,
                            user_id=user_id,
                            session_id=session_id,
                            node_exec_id=node_exec_id,
                            cost=cost,
                            cost_filter=cost_filter,
                            expert_id=expert_id,
                            metered=metered,
                            paying_org_id=paying_org_id,
                            team_id=team_id,
                        )
                    )
                raise
            except asyncio.TimeoutError:
                # Structured record of tool-call timeouts (SECRT-2247 part 3).
                # Grep prod logs for `copilot_tool_timeout` to find tools that
                # keep hitting the cap — candidates for prompt tuning or
                # escalation to the async start+poll pattern.
                logger.warning(
                    "copilot_tool_timeout tool=run_capability block=%s block_id=%s "
                    "input_keys=%s user=%s session=%s cap_s=%d",
                    block.name,
                    block_id,
                    sorted(input_data.keys()),
                    user_id,
                    session_id,
                    MAX_TOOL_WAIT_SECONDS,
                )
                return ErrorResponse(
                    message=(
                        f"Block '{block.name}' exceeded the "
                        f"{MAX_TOOL_WAIT_SECONDS}s single-tool wait cap and "
                        "was cancelled. Long-running work should go through "
                        "run_agent (graph executions) or run_sub_session "
                        "(child sessions) — those use async start+poll "
                        "so nothing blocks the chat stream."
                    ),
                    session_id=session_id,
                ).from_outside()
            except asyncio.CancelledError:
                # The turn was stopped while the block ran.
                stopped = True
                raise
            finally:
                if not refunded:
                    # Finishes even if the turn is stopped meanwhile.
                    settlement = asyncio.ensure_future(
                        _settle_block_run(
                            block=block,
                            input_data=input_data,
                            debited=cost,
                            walltime=perf_counter() - started,
                            stopped=stopped,
                            user_id=user_id,
                            session_id=session_id,
                            node_exec_id=node_exec_id,
                            expert_id=expert_id,
                            metered=metered,
                            paying_org_id=paying_org_id,
                            team_id=team_id,
                        )
                    )
                    try:
                        await asyncio.shield(settlement)
                    except asyncio.CancelledError:
                        await finish_despite_cancellation(settlement)
                        raise
        finally:
            await _release_credential_leases(credential_leases)
            for lease in auto_leases:
                try:
                    await lease.release()
                except Exception as release_exc:
                    logger.warning(
                        "Failed to release auto-credential lock: %s",
                        release_exc,
                    )

    except BlockError as e:
        if is_ayrshare(get_block_provider(block)) and is_not_linked_error(e):
            return await ayrshare_not_linked_response(
                user_id, block, block_id, e, session_id, expert_id
            )
        status_code = credential_rejection_status(e)
        if status_code is not None and matched_credentials:
            logger.warning(
                f"Provider rejected a stored credential for block {block.name} "
                f"with HTTP {status_code}"
            )
            return _credential_rejected_response(
                block=block,
                block_id=block_id,
                input_data=input_data,
                matched_credentials=matched_credentials,
                session_id=session_id,
                status_code=status_code,
                exc=e,
            )
        logger.warning("Block execution failed: %s", e)
        return ErrorResponse(
            message=f"Block execution failed: {e}",
            error=str(e),
            session_id=session_id,
        ).from_outside(str(e))
    except ConversionError as e:
        return _bad_input_response(block, e, session_id)
    except Exception as e:
        logger.error("Unexpected error executing block: %s", e, exc_info=True)
        return ErrorResponse(
            message=f"Failed to execute block: {str(e)}",
            error=str(e),
            session_id=session_id,
        ).from_outside(str(e))


def _bad_input_response(
    block: AnyBlockSchema, error: ConversionError, session_id: str
) -> ToolResponseBase:
    """An input the block can't take is the caller's mistake, not a fault: the
    model is told which one, and the log leaves the value out."""
    logger.warning(f"Block {block.name} was given an input it can't take")
    return ErrorResponse(
        message=f"Failed to execute block: {error}",
        error=str(error),
        session_id=session_id,
    ).from_outside(str(error))


def _encode_outputs(outputs: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Encode block outputs by alias, as stored graph outputs are, so a Drive
    file keeps the `_credentials_id` the next block's picker field reads.

    A model leaves out its unset fields, as the response dump did for model
    fields; an explicit None in a plain dict is data, so it stays. The encoder
    can't tell the two apart, so models are dumped on their own first, through
    pydantic-core like the response dump: some block models override
    ``model_dump`` to drop fields left at their defaults.
    sqlalchemy_safe=False keeps keys starting with `_sa`, which the encoder
    drops by default.
    """
    return to_dict(
        dict(outputs), sqlalchemy_safe=False, custom_encoder={BaseModel: _encode_model}
    )


def _encode_model(model: BaseModel) -> Any:
    return json.loads(model.model_dump_json(by_alias=True, exclude_none=True))


async def _debit_block_run(
    *,
    block: AnyBlockSchema,
    input_data: dict[str, Any],
    cost: int,
    cost_filter: dict[str, Any],
    user_id: str,
    session_id: str,
    node_exec_id: str,
    expert_id: str | None,
    paying_org_id: str | None = None,
    team_id: str | None = None,
) -> tuple[ErrorResponse | None, SpendReceipt | None]:
    """Charge a block run before it starts, or say why it may not run, and
    name the expert spend counters that took the charge.

    The debit is the balance check: the spend checks the balance of the
    wallet that pays for the run (``_spend_on_run_wallet``) and debits it in
    one atomic step, refusing to overdraw.
    Once the run ends, ``_settle_block_run`` charges or gives back the
    difference to what it cost, failed runs included, as the executor
    settles a node, since a run may already have called the provider. The
    exceptions are refunded whole: a setup card before any output (see
    ``_is_setup_card_failure``), and a step whose saved review could not be
    read, which stops before its provider is called.
    """
    if cost <= 0:
        return None, None
    # Invalid input fails in the block before any provider call, so refuse
    # it here rather than charge for it.
    if error := block.input_schema.validate_data(input_data):
        raise BlockInputError(
            message=f"Unable to execute block with invalid input data: {error}",
            block_name=block.name,
            block_id=block.id,
        )
    try:
        metered = await _charge_block_credits(
            credit_db(),
            user_id=user_id,
            block_name=block.name,
            block_id=block.id,
            node_exec_id=node_exec_id,
            cost=cost,
            cost_filter=cost_filter,
            session_id=session_id,
            expert_id=await metered_expert_id(user_id, expert_id),
            paying_org_id=paying_org_id,
            team_id=team_id,
        )
    except InsufficientBalanceError:
        refusal = ErrorResponse(
            message=(
                f"Insufficient credits to run '{block.name}'. "
                "Please top up your credits to continue."
            ),
            session_id=session_id,
        ).from_outside()
        return refusal, None
    return None, metered


def _pre_run_charge(
    block: AnyBlockSchema, input_data: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """What a block run is debited before it starts: the graph executor's
    pre-flight charge for it (``billing.charge_usage``). A block priced on
    its usage (SECOND, ITEMS or COST_USD) is debited its historical
    estimate, or one credit where it has none, so a balance that can't
    cover a credit can't start it. The rest is settled once the run ends
    (``_settle_block_run``)."""
    cost, cost_filter = block_usage_cost(block, input_data)
    if cost <= 0 and _block_has_paid_cost_entry(block, input_data):
        return _MIN_USAGE_PRICED_DEBIT, cost_filter
    return cost, cost_filter


async def _settle_block_run(
    *,
    block: AnyBlockSchema,
    input_data: dict[str, Any],
    debited: int,
    walltime: float,
    stopped: bool,
    user_id: str,
    session_id: str,
    node_exec_id: str,
    expert_id: str | None,
    metered: SpendReceipt | None,
    paying_org_id: str | None = None,
    team_id: str | None = None,
) -> None:
    """Charge, or give back, the difference between a run's debit and what
    it cost, on the wallet its debit came from, as the graph executor
    settles a node (``billing.charge_reconciled_usage``): priced from the
    stats the block recorded and the run's wall time, plus, for a run
    stopped during a model call, that request's estimated input. A charge
    may take the balance below zero, since the provider has already been
    paid. A failure is logged, never raised, so the run's result still
    reaches the user. ``metered`` names the expert spend counters that took
    the debit: a refund comes off those only, as long as they still hold
    it."""
    try:
        stats = block.execution_stats.model_copy(update={"walltime": walltime})
        cost, cost_filter = block_usage_cost(block, input_data, stats=stats)
        if stopped:
            cost = _with_stop_estimate(block, input_data, stats, cost, debited)
        delta = cost - debited
        if delta == 0:
            return
        # A close-out, for a run already made: sent without the tool's
        # scope, so it lands whatever the user's access is by now.
        with closing_out():
            await _spend_on_run_wallet(
                credit_db(),
                user_id=user_id,
                paying_org_id=paying_org_id,
                team_id=team_id,
                cost=delta,
                metadata=UsageTransactionMetadata(
                    chat_session_id=session_id,
                    node_exec_id=node_exec_id,
                    block_id=block.id,
                    block=block.name,
                    input={**cost_filter, "reconciled_delta": delta},
                    reason="copilot_block_execution_settlement",
                ),
                fail_insufficient_credits=False,
            )
    except Exception as e:
        logger.error(
            "BILLING_LEAK: block run not settled — user_id=%s, block_id=%s, "
            "node_exec_id=%s, debited=%s: %s",
            user_id,
            block.id,
            node_exec_id,
            debited,
            e,
            extra={"json_fields": {"billing_leak": True, "user_id": user_id}},
        )
        return
    try:
        # A refund leaves the chat's spend ledger as it was, as
        # ``_refund_block_run`` does.
        if delta > 0:
            await charge_credits(user_id, lambda: delta)
        if metered_id := await metered_expert_id(user_id, expert_id):
            await add_weekly_spend(metered_id, delta, refund_of=metered)
    except Exception as e:
        logger.error(
            "SPEND_METERING_MISSED: block run settled but spend metering "
            "failed — user_id=%s, block_id=%s, node_exec_id=%s, delta=%s: %s",
            user_id,
            block.id,
            node_exec_id,
            delta,
            e,
            extra={
                "json_fields": {
                    "spend_metering_missed": True,
                    "user_id": user_id,
                    "cost": str(delta),
                }
            },
        )


def _is_setup_card_failure(
    block: AnyBlockSchema,
    error: BlockError,
    matched_credentials: dict[str, CredentialsMetaInput],
) -> bool:
    """The provider refused the account before doing any work: an Ayrshare
    network that is not linked, or a credential of the user's own that it
    rejected. The user gets a connect or reconnect card for these (see
    ``execute_block``). A rejected platform-managed credential is not the
    user's to reconnect, so it does not count."""
    if is_ayrshare(get_block_provider(block)) and is_not_linked_error(error):
        return True
    users_own = any(
        not is_system_credential(meta.id) for meta in matched_credentials.values()
    )
    return users_own and credential_rejection_status(error) is not None


async def _refund_block_run(
    *,
    block: AnyBlockSchema,
    user_id: str,
    session_id: str,
    node_exec_id: str,
    cost: int,
    cost_filter: dict[str, Any],
    expert_id: str | None,
    metered: SpendReceipt | None,
    paying_org_id: str | None = None,
    team_id: str | None = None,
) -> None:
    """Give back a run's debit, to the wallet it came from. The chat's spend
    ledger keeps the charge, so it errs towards stopping a chat early, never
    late. The expert's spend counters give it back only where ``metered``,
    the debit's receipt, says they still hold it."""
    try:
        # A close-out, as the settlement is (`_settle_block_run`).
        with closing_out():
            await _spend_on_run_wallet(
                credit_db(),
                user_id=user_id,
                paying_org_id=paying_org_id,
                team_id=team_id,
                cost=-cost,
                metadata=UsageTransactionMetadata(
                    chat_session_id=session_id,
                    node_exec_id=node_exec_id,
                    block_id=block.id,
                    block=block.name,
                    input=cost_filter,
                    reason="copilot_block_execution_refund",
                ),
            )
    except Exception as e:
        logger.error(
            f"Could not refund {cost} credits to user {user_id} for block "
            f"{block.id} (node_exec_id={node_exec_id}): {e}"
        )
        return
    if metered_id := await metered_expert_id(user_id, expert_id):
        await add_weekly_spend(metered_id, -cost, refund_of=metered)


async def _spend_on_run_wallet(
    _credit_db: Any,
    *,
    user_id: str,
    paying_org_id: str | None,
    team_id: str | None,
    cost: int,
    metadata: UsageTransactionMetadata,
    fail_insufficient_credits: bool = True,
    transaction_key: str | None = None,
) -> None:
    """Spend ``cost`` (a refund when negative) for a block run on the wallet
    that pays for it: ``paying_org_id``'s, the run's organization unless it
    is the user's own personal one, decided once for the run by the rule the
    graph executor bills a run's nodes by (``billing.billed_org_id``), or
    the user's own wallet when that is None."""
    if paying_org_id:
        await _credit_db.spend_org_credits(
            org_id=paying_org_id,
            user_id=user_id,
            cost=cost,
            metadata=metadata,
            team_id=team_id,
            fail_insufficient_credits=fail_insufficient_credits,
            transaction_key=transaction_key,
        )
        return
    await _credit_db.spend_credits(
        user_id=user_id,
        cost=cost,
        metadata=metadata,
        fail_insufficient_credits=fail_insufficient_credits,
        transaction_key=transaction_key,
    )


def _credential_rejected_response(
    *,
    block: AnyBlockSchema,
    block_id: str,
    input_data: dict[str, Any],
    matched_credentials: dict[str, CredentialsMetaInput],
    session_id: str,
    status_code: int | None,
    exc: BaseException,
    expired: bool = False,
) -> SetupRequirementsResponse | ErrorResponse:
    """The answer when the provider refused a stored credential, or when
    ``expired``, an API key is past the expiry its owner set.

    A watched turn gets the reconnect card. A scheduled turn's card would go
    unanswered (SECRT-2804), so it gets an error naming the account instead,
    which the turn's reply passes on to the user.
    """
    if not is_unattended_turn():
        return _build_credential_rejected_card(
            block=block,
            block_id=block_id,
            input_data=input_data,
            matched_credentials=matched_credentials,
            session_id=session_id,
            status_code=status_code,
            exc=exc,
            expired=expired,
        )
    rejected, provider = _rejected_credential(block, matched_credentials)
    provider_name = provider.replace("_", " ").title() or "The provider"
    named = f" '{rejected.title}'" if rejected and rejected.title else ""
    if isinstance(exc, CredentialsNeedReconnectError):
        refused = (
            f"The saved {provider_name} credential{named} has to be reconnected: "
            f"{exc.marker.reason(provider_name)}"
        )
    elif status_code is not None:
        refused = (
            f"{provider_name} rejected the saved credential{named} (HTTP {status_code})"
        )
    elif expired:
        refused = f"The saved {provider_name} credential{named} has expired"
    else:
        refused = f"The saved {provider_name} credential{named} could not be refreshed"
    logger.warning(
        "Unattended copilot turn in session %s: block %s did not run, %s",
        session_id,
        block.name,
        refused,
    )
    # An expired key's error names the date and what to do about it.
    expiry = f" {exc}" if expired else ""
    return ErrorResponse(
        message=(
            f"{refused}, so block '{block.name}' did not run.{expiry} Nobody is "
            "watching this turn (it was scheduled), so there is no one to "
            "reconnect it now, and it did not switch to a different account. "
            "Say plainly in your reply that this step was skipped, name that "
            "credential, and tell the user to reconnect it or choose another "
            "before the next run."
        ),
        error="credential_rejected",
        # The scheduled chat's failure streak reads which connection to fix.
        details={"provider": provider} if provider else None,
        session_id=session_id,
    ).from_outside()


def _rejected_credential(
    block: AnyBlockSchema, matched_credentials: dict[str, CredentialsMetaInput]
) -> tuple[CredentialsMetaInput | None, str]:
    """The refused credential, when only one was in play, and its provider."""
    rejected = (
        next(iter(matched_credentials.values()))
        if len(matched_credentials) == 1
        else None
    )
    provider = (
        # ProviderName is a str-Enum: str() would render "ProviderName.X".
        str(getattr(rejected.provider, "value", rejected.provider))
        if rejected
        else get_block_provider(block) or ""
    )
    return rejected, provider


def _build_credential_rejected_card(
    *,
    block: AnyBlockSchema,
    block_id: str,
    input_data: dict[str, Any],
    matched_credentials: dict[str, CredentialsMetaInput],
    session_id: str,
    status_code: int | None,
    exc: BaseException,
    expired: bool = False,
) -> SetupRequirementsResponse:
    """Setup card for a credential the provider refused mid-execution, or an
    API key past its expiry.

    The rejected row is kept — a 401 is not proof the secret is wrong — so
    the ``rejection`` field is what stops the card re-offering it as ready.
    """
    missing_creds_dict = build_missing_credentials_from_field_info(
        _resolve_discriminated_credentials(block, input_data), matched_keys=set()
    )
    rejected, provider = _rejected_credential(block, matched_credentials)
    provider_name = provider.replace("_", " ").title() or "The provider"
    named = f" '{rejected.title}'" if rejected and rejected.title else ""
    detail = sanitize_provider_message(str(exc))
    if isinstance(exc, CredentialsNeedReconnectError):
        message = (
            f"The saved {provider_name} credential{named} has to be reconnected: "
            f"{exc.marker.reason(provider_name)}. Reconnect it or pick a "
            "different one, then re-run."
        )
    elif status_code is not None:
        message = (
            f"{provider_name} rejected the saved credential{named} "
            f"(HTTP {status_code}). Connect or pick a different one, then re-run."
        )
    elif expired:
        message = (
            f"The saved {provider_name} credential{named} has expired. "
            "Add a new key or pick a different one, then re-run."
        )
    else:
        message = (
            f"The saved {provider_name} credential{named} could not be "
            "refreshed. Reconnect it or pick a different one, then re-run."
        )
    picker_inputs: list[dict[str, Any]] = []
    if picked_credential_ids(block.input_schema, input_data):
        # The file names its own login, so another account alone changes nothing.
        picker_inputs = get_picker_inputs_from_schema(
            block.input_schema.jsonschema(),
            exclude_fields=set(block.input_schema.get_credentials_fields()),
            input_data=input_data,
        )
        message += " To use a different account, also choose the file again with it."
    return SetupRequirementsResponse(
        message=message,
        session_id=session_id,
        setup_info=SetupInfo(
            agent_id=block_id,
            agent_name=block.name,
            user_readiness=UserReadiness(
                has_all_credentials=False,
                missing_credentials=missing_creds_dict,
                ready_to_run=False,
            ),
            requirements={
                "credentials": list(missing_creds_dict.values()),
                "inputs": picker_inputs,
                "execution_modes": ["immediate"],
            },
        ),
        rejection=CredentialRejection(
            provider=provider or "unknown",
            detail=detail,
            status_code=status_code,
            credential_id=rejected.id if rejected else None,
            credential_title=rejected.title if rejected else None,
        ),
    ).from_outside(detail)


async def _collect_block_outputs(
    block: AnyBlockSchema,
    input_data: dict[str, Any],
    exec_kwargs: dict[str, Any],
    outputs: dict[str, list[Any]],
    credential_leases: list[CredentialLease],
) -> None:
    """Drive ``block.execute`` and append each emitted pair to *outputs*.

    Extracted so ``asyncio.wait_for`` can wrap exactly the generator-
    consumption step; callers read ``outputs`` afterwards (including from
    the cancellation path) to decide whether the block produced enough
    side-effects to warrant billing.
    """
    iterator = block.execute(input_data, **exec_kwargs)
    async for output_name, output_data in iterate_with_credential_lease_guard(
        iterator,
        credential_leases,
    ):
        outputs[output_name].append(output_data)


async def _release_credential_leases(
    leases: dict[str, CredentialLease],
) -> None:
    for field_name, lease in leases.items():
        try:
            await lease.release()
        except Exception as release_exc:
            logger.warning(
                "Failed to release credential lease for %s: %s",
                field_name,
                release_exc,
            )


async def resolve_block_credentials(
    user_id: str,
    block: AnyBlockSchema,
    input_data: dict[str, Any] | None = None,
    expert_id: str | None = None,
    session_id: str | None = None,
) -> tuple[dict[str, CredentialsMetaInput], list[CredentialsMetaInput]]:
    """Resolve credentials for a block by matching user's available credentials.

    Handles discriminated credentials (e.g. provider selection based on model).
    ``expert_id`` narrows the pool to that expert's granted credentials.
    ``session_id`` is the chat the block runs in: its picked credentials win,
    and a choice between several is handed back to the user.

    Returns:
        (matched_credentials, missing_credentials)
    """
    input_data = input_data or {}
    requirements = _resolve_discriminated_credentials(block, input_data)

    if not requirements:
        return {}, []

    # An optional field runs without a credential, as in the executor. Picker
    # kwargs are not model fields; discriminated fields were decided above.
    required_fields = block.input_schema.get_required_fields()
    optional_fields = {
        name
        for name, info in requirements.items()
        if name not in required_fields
        and name in block.input_schema.model_fields
        and not info.discriminator
    }
    return await match_credentials_to_requirements(
        user_id, requirements, expert_id, session_id, optional_fields
    )


async def unattended_missing_credentials_error(
    subject: str,
    missing: dict[str, dict[str, Any]],
    session_id: str,
    user_id: str,
    expert_id: str | None,
    *,
    credential_scope: CredentialScopeSnapshot | None = None,
) -> ErrorResponse:
    """The answer when a turn nobody watches has no credential to run with.

    *missing* holds the setup card's entries, one per credential field that
    nothing fitted. A setup card there is never answered, and the step used to
    end as a quiet "not configured" (SECRT-2804). Name the provider, so the
    turn's reply tells the user what to connect, and log it so the failure can
    be found.

    When the schedule pinned an account that is gone or cannot do this step,
    name that account: the run refused to switch to another one, and the user
    has to know which. When the account already has a credential the expert was never
    granted and a field would accept, say to grant that one, since connecting
    another would not help.
    """
    providers = {provider_slug(m.get("provider", "")) for m in missing.values()}
    providers -= {""}
    names = ", ".join(sorted(providers)) or "an integration"
    pinned = await _pinned_account_error(
        subject, _missing_selection_keys(missing), session_id, user_id, expert_id
    )
    if pinned is not None:
        return pinned
    grant_hint = await ungranted_credential_hint(
        user_id,
        expert_id,
        providers,
        missing.values(),
        credential_scope=credential_scope,
    )
    logger.warning(
        "Unattended copilot turn in session %s: %s has no %s credential to use",
        session_id,
        subject,
        names,
    )
    if grant_hint:
        state = "granted to this expert"
        fix = (
            "grant this expert one of the existing credentials listed below, "
            f"or connect {names} in their integrations,"
        )
    else:
        state = "connected"
        fix = f"connect {names} in their integrations"
    return ErrorResponse(
        message=(
            f"{subject} has no {names} credential {state}, so this step "
            "did not run. Nobody is watching this turn (it was "
            "scheduled), so there is no one to fix it now. Say plainly "
            "in your reply that this step was skipped and that the user needs "
            f"to {fix} before the next run."
        )
        + grant_hint,
        error="missing_credentials",
        details=_single_provider(providers),
        session_id=session_id,
    ).from_outside()


def _single_provider(providers: set[str]) -> dict[str, Any] | None:
    """The provider to fix, for a scheduled chat's failure streak; only when
    there is exactly one, since a reconnect button opens one."""
    return {"provider": next(iter(providers))} if len(providers) == 1 else None


def _missing_selection_keys(missing: dict[str, dict[str, Any]]) -> set[str]:
    keys = set()
    for entry in missing.values():
        provider = provider_slug(entry.get("provider", ""))
        if not provider:
            continue
        keys.add(provider)
        if "host_scoped" in entry.get("types", []):
            keys.update(
                host_selection_key(provider, url)
                for url in entry.get("discriminator_values", [])
                if isinstance(url, str)
            )
    return keys


async def _pinned_account_error(
    subject: str,
    providers: set[str],
    session_id: str,
    user_id: str,
    expert_id: str | None,
) -> ErrorResponse | None:
    """The error when a missing provider is pinned to an account this run
    could not use, or ``None`` when no pin explains it."""
    pins = turn_credential_pins()
    pinned = set(pins) & providers
    if not pinned:
        return None
    by_id = {c.id: c for c in await get_user_credentials(user_id, expert_id)}
    lost = sorted(p for p in pinned if pins[p].id not in by_id)
    unfit = sorted(
        p
        for p in pinned
        if pins[p].id in by_id
        and (":" in p or not is_per_target_credential(by_id[pins[p].id]))
    )
    if not lost and not unfit:
        return None

    def account(p: str) -> str:
        return (
            f"the {p} account '{pins[p].title or pins[p].id}' "
            f"(credential_id={pins[p].id})"
        )

    detail = "; ".join(
        [
            f"{account(p)}, which has been deleted or is no longer available "
            "to this run"
            for p in lost
        ]
        + [
            f"{account(p)}, which cannot do this step (it lacks the type or "
            "permissions the step needs)"
            for p in unfit
        ]
    )
    logger.warning(
        "Unattended copilot turn in session %s: %s is pinned to %s",
        session_id,
        subject,
        detail,
    )
    return ErrorResponse(
        message=(
            f"{subject} did not run. This schedule is set to use {detail}. It "
            "did not switch to a different account. Say plainly in your reply "
            "that this step was skipped, name that account, and tell the user "
            "to reconnect it with the access this step needs, or choose "
            "another account for this schedule, before the next run."
        ),
        error="pinned_credential_missing" if lost else "pinned_credential_unusable",
        details=_single_provider({p.partition(":")[0] for p in lost + unfit}),
        session_id=session_id,
    ).from_outside()


@dataclass
class BlockPreparation:
    """Result of successful block validation, ready for execution or task creation.

    Attributes:
        block: The resolved block instance (schema definition + execute method).
        block_id: UUID of the block being prepared.
        input_data: User-supplied input values after file-ref expansion.
        matched_credentials: Credential field name -> resolved credential metadata.
        input_schema: JSON Schema for the block's input, with credential
            discriminators resolved for the user's available providers.
        credentials_fields: Set of field names in the schema that are credential
            inputs (e.g. ``{"credentials", "api_key"}``).
        required_non_credential_keys: Schema-required fields minus credential
            fields — the fields the user must supply directly.
        provided_input_keys: Keys the user actually provided in ``input_data``.
        synthetic_graph_id: Auto-generated graph UUID used for CoPilot
            single-block executions (no real graph exists in the DB).
        synthetic_node_id: Auto-generated node UUID paired with
            ``synthetic_graph_id`` to form the execution context for the block.
    """

    block: AnyBlockSchema
    block_id: str
    input_data: dict[str, Any]
    matched_credentials: dict[str, CredentialsMetaInput]
    input_schema: dict[str, Any]
    credentials_fields: set[str]
    required_non_credential_keys: set[str]
    provided_input_keys: set[str]
    synthetic_graph_id: str
    synthetic_node_id: str


async def prepare_block_for_execution(
    block_id: str,
    input_data: dict[str, Any],
    user_id: str,
    session: ChatSession,
    session_id: str,
    dry_run: bool,
    validate_only: bool = False,
    refs_resolved: bool = False,
) -> "BlockPreparation | ToolResponseBase":
    """Validate and prepare a block for execution.

    Performs: block lookup, disabled/excluded-type checks, credential resolution,
    input schema generation, file-ref expansion, missing-credentials check, and
    unrecognized-field validation.

    Does NOT check for missing required fields (tools differ: run_capability shows a
    schema preview).

    Args:
        block_id: Block UUID to prepare.
        input_data: Input values provided by the caller.
        user_id: Authenticated user ID.
        session: Current chat session (needed for file-ref expansion).
        session_id: Chat session ID (used in error responses).

    Returns:
        BlockPreparation on success, or a ToolResponseBase error/setup response.
    """
    block = get_block(block_id)
    if not block:
        return ErrorResponse(
            message=f"Block '{block_id}' not found", session_id=session_id
        ).from_outside()
    if block.disabled:
        return ErrorResponse(
            message=block.disabled_message(), session_id=session_id
        ).from_outside()

    # Before credentials: resolving them can provision a managed profile.
    if refusal := block_run_refusal(block, block_id, session_id):
        return refusal

    emit_tool_display_name(block.name)

    # LLMs sometimes pass `"credentials": null` instead of omitting the field.
    # Treat null credential fields as absent so the injection path below can
    # populate them, and so _base.validate_data doesn't reject null against a
    # required object schema.
    for field_name in block.input_schema.get_credentials_fields():
        if field_name in input_data and input_data[field_name] is None:
            input_data.pop(field_name)

    matched_credentials, missing_credentials = await resolve_block_credentials(
        user_id, block, input_data, session.expert_id, session_id=session_id
    )
    # Ayrshare's credential is a profile AutoGPT provisions, never one the
    # user brings: create it now and hand back the account-linking link.
    if (
        any(is_ayrshare(m.provider) for m in missing_credentials)
        and not (dry_run or validate_only)
        and (
            managed := await provision_ayrshare_for_block(
                user_id, block, block_id, session_id, session.expert_id
            )
        )
    ):
        return managed

    try:
        input_schema: dict[str, Any] = block.input_schema.jsonschema()
    except Exception as e:
        logger.warning("Failed to generate input schema for block %s: %s", block_id, e)
        return ErrorResponse(
            message=f"Block '{block.name}' has an invalid input schema",
            error=str(e),
            session_id=session_id,
        ).from_outside()

    # Expand @@agptfile: refs using the block's input schema so string/list
    # fields get the correct deserialization. A call the gate reviewed arrives
    # resolved, and resolving file content again could expand a reference
    # that is only text inside a file.
    if input_data and not refs_resolved:
        try:
            input_data = await expand_file_refs_in_args(
                input_data, user_id, session, input_schema=input_schema
            )
        except FileRefExpansionError as exc:
            return ErrorResponse(
                message=(
                    f"Failed to resolve file reference: {exc}. "
                    "Ensure the file exists before referencing it."
                ),
                session_id=session_id,
            ).from_outside()

    credentials_fields = set(block.input_schema.get_credentials_fields().keys())
    required_non_credential_keys = required_input_keys(block)
    provided_input_keys = set(input_data.keys()) - credentials_fields

    # Picker-backed required fields that the caller hasn't filled surface the
    # same setup card as missing OAuth credentials — the frontend renders
    # the picker inline via FormRenderer's custom-field dispatch. Detecting
    # it here (instead of only inside execute_block's auto-creds layer)
    # saves a round trip when the caller omitted the field entirely.
    picker_fields_missing = missing_picker_fields(
        input_schema, required_non_credential_keys, input_data
    )

    # validate_only suppresses the setup-card early-return — the caller is
    # doing static introspection, rendering a picker would violate the
    # documented no-side-effects contract of that mode.
    if (missing_credentials or picker_fields_missing) and not (
        dry_run or validate_only
    ):
        credentials_fields_info = _resolve_discriminated_credentials(block, input_data)
        missing_entries = build_missing_credentials_from_field_info(
            credentials_fields_info, set(matched_credentials.keys())
        )
        missing_providers = {provider_slug(m.provider) for m in missing_credentials}
        grant_hint = (
            await ungranted_credential_hint(
                user_id,
                session.expert_id,
                missing_providers,
                missing_entries.values(),
            )
            if missing_credentials
            else ""
        )
        # A pinned account or an ungranted credential is the fix the owner
        # set up, so its error or grant card stands; the bot is the hint
        # only when nothing of theirs would be.
        owners_fix = bool(grant_hint) or bool(
            set(turn_credential_pins()) & _missing_selection_keys(missing_entries)
        )
        bot_hint = "" if owners_fix else bot_link_hint(block.name, input_data)
        if not missing_credentials and is_unattended_turn():
            return _unattended_picker_error(
                block.name, input_schema, picker_fields_missing, session_id
            )
        if missing_credentials and is_unattended_turn():
            unattended = await unattended_missing_credentials_error(
                f"Block '{block.name}'",
                missing_entries,
                session_id,
                user_id,
                session.expert_id,
            )
            unattended.message += bot_hint
            return unattended
        # Connected-but-short (missing scopes, refused refresh) is not "not
        # configured": the card names what is missing and its reconnect asks
        # for the full set of scopes.
        missing_creds_dict, gap_messages = annotate_credential_gaps(
            (
                await credentials_for_gaps(user_id, session.expert_id)
                if missing_credentials
                else []
            ),
            credentials_fields_info,
            missing_entries,
        )
        missing_creds_dict = await annotate_expert_grants(
            user_id, session.expert_id, missing_creds_dict
        )
        missing_creds_list = list(missing_creds_dict.values())
        if gap_messages:
            message = (
                f"Block '{block.name}' can't run yet. "
                + " ".join(gap_messages)
                + grant_hint
                + bot_hint
            )
        elif missing_credentials:
            message = (
                (
                    f"Block '{block.name}' requires credentials that are not "
                    "configured. Please set up the required credentials before "
                    "running this block."
                )
                + grant_hint
                + bot_hint
            )
        else:
            message = _picker_message(input_schema, picker_fields_missing)
        return SetupRequirementsResponse(
            message=message,
            session_id=session_id,
            setup_info=SetupInfo(
                agent_id=block_id,
                agent_name=block.name,
                user_readiness=UserReadiness(
                    has_all_credentials=not missing_credentials,
                    missing_credentials=missing_creds_dict,
                    ready_to_run=False,
                ),
                requirements={
                    "credentials": missing_creds_list,
                    "inputs": get_picker_inputs_from_schema(
                        input_schema,
                        exclude_fields=credentials_fields,
                        input_data=input_data,
                        picker_credentials={
                            provider_slug(m.provider): m.id
                            for m in matched_credentials.values()
                        },
                    ),
                    "execution_modes": ["immediate"],
                },
            ),
            graph_id=None,
            graph_version=None,
        ).from_outside()

    valid_fields = set(input_schema.get("properties", {}).keys()) - credentials_fields
    unrecognized_fields = provided_input_keys - valid_fields
    if unrecognized_fields:
        return InputValidationErrorResponse(
            message=(
                f"Unknown input field(s) provided: {', '.join(sorted(unrecognized_fields))}. "
                "Block was not executed. Please use the correct field names from the schema."
            ),
            session_id=session_id,
            unrecognized_fields=sorted(unrecognized_fields),
            inputs=input_schema,
        ).from_outside()

    synthetic_graph_id = f"{COPILOT_SESSION_PREFIX}{session_id}"
    synthetic_node_id = f"{COPILOT_NODE_PREFIX}{block_id}"

    return BlockPreparation(
        block=block,
        block_id=block_id,
        input_data=input_data,
        matched_credentials=matched_credentials,
        input_schema=input_schema,
        credentials_fields=credentials_fields,
        required_non_credential_keys=required_non_credential_keys,
        provided_input_keys=provided_input_keys,
        synthetic_graph_id=synthetic_graph_id,
        synthetic_node_id=synthetic_node_id,
    )


def block_run_refusal(
    block: AnyBlockSchema, block_id: str, session_id: str
) -> ErrorResponse | None:
    """The refusal when this turn may not run *block* directly: a block made
    for graphs only, or one the session's permissions or provider ceiling
    keep from the run.  Resuming an approved call answers to it too, since an
    approval from an earlier turn is no exemption from this one's."""
    if (
        block.block_type in block_meta.COPILOT_EXCLUDED_BLOCK_TYPES
        or block.id in block_meta.COPILOT_EXCLUDED_BLOCK_IDS
    ):
        if block.block_type == BlockType.MCP_TOOL:
            hint = (
                " Use run_capability on the MCP server entry from find_capability instead — it handles "
                "MCP server discovery, authentication, and execution."
            )
        elif block.block_type == BlockType.AGENT:
            hint = " Use the `run_agent` tool instead."
        else:
            hint = " This block is designed for use within workflows only."
        return ErrorResponse(
            message=f"Block '{block.name}' cannot be run directly.{hint}",
            session_id=session_id,
        ).from_outside()
    if acting_team_expert() is not None:
        if refusal := refusal_for_a_teams_expert(block):
            return ErrorResponse(
                message=f"{refusal} Say so plainly.",
                error="not_for_team_experts",
                session_id=session_id,
            ).from_outside()
    if denied := _permission_denied(block_id, block.name, session_id):
        return denied
    return _provider_denied(block, block_id, session_id)


def _permission_denied(
    block_id: str, block_name: str, session_id: str
) -> ErrorResponse | None:
    """The refusal when the session's permissions do not allow this block."""
    perms = get_current_permissions()
    if perms is None or perms.is_block_allowed(block_id, block_name):
        return None
    available_hint = (
        f"Allowed identifiers: {perms.blocks!r}. "
        if not perms.blocks_exclude and perms.blocks
        else (
            f"Blocked identifiers: {perms.blocks!r}. "
            if perms.blocks_exclude and perms.blocks
            else ""
        )
    )
    return ErrorResponse(
        message=(
            f"Block '{block_name}' ({block_id}) is not permitted "
            f"by the current execution permissions. {available_hint}"
            "Use find_capability to discover blocks that are allowed."
        ),
        session_id=session_id,
    ).from_outside()


def _provider_denied(
    block: AnyBlockSchema, block_id: str, session_id: str
) -> ErrorResponse | None:
    """The refusal when *block* would act with a provider's stored credential
    the run may not use.  The run's ceiling on connected accounts covers
    blocks too, as the sandbox's placeholders are by the swap service."""
    denied = denied_block_providers(get_current_permissions(), block)
    if not denied:
        return None
    names = ", ".join(SUPPORTED_PROVIDERS[p]["name"] for p in denied)
    return ErrorResponse(
        message=(
            f"Block '{block.name}' ({block_id}) acts with the user's {names} "
            "account, which this run is not permitted to use. Tell the user it "
            "is outside what this run was allowed to do."
        ),
        session_id=session_id,
    ).from_outside()


def required_input_keys(block: AnyBlockSchema) -> set[str]:
    """Inputs a block needs from its caller; without them ``run_block`` answers
    with the schema and runs nothing. Credentials resolve on their own."""
    credentials = set(block.input_schema.get_credentials_fields())
    return set(block.input_schema.jsonschema().get("required", [])) - credentials


def _is_paid(
    block: AnyBlockSchema,
    input_data: dict[str, Any],
    credentials: dict[str, CredentialsMetaInput],
) -> bool:
    # Price with the credentials the run will use, not the model's own. A
    # block priced on its usage is paid even before its cost is known.
    resolved = {f: m.model_dump() for f, m in credentials.items()}
    cost, _ = _pre_run_charge(block, {**input_data, **resolved})
    return cost > 0


async def past_the_teams_limits(
    block: AnyBlockSchema,
    input_data: dict[str, Any],
    credentials: dict[str, CredentialsMetaInput],
    user_id: str,
    session: ChatSession,
) -> ErrorResponse | None:
    """Why a paid block of the team's expert the chat is with may not run: what a
    workflow's start would be refused for. Its limits first, of which the weekly one
    pauses it, then the approval that its managers give."""
    if session.expert_id is None or not _is_paid(block, input_data, credentials):
        return None
    try:
        await expert_limits_db().enforce_expert_run_budget(user_id, session.expert_id)
    except ExpertRunPausedError as why:
        return ErrorResponse(
            message=str(why), error="expert_paused", session_id=session.session_id
        )
    needed = await spend_approval_db().spend_approval_required(
        user_id, session.expert_id
    )
    if needed is None:
        return None
    return ErrorResponse(
        message=needed.refusal,
        error="spend_approval_needed",
        session_id=session.session_id,
    )


async def check_spend_approval(
    prep: BlockPreparation, user_id: str, session: ChatSession
) -> "ReviewRequiredResponse | ErrorResponse | None":
    """Park a paid block once the session's expert has reached her spend
    threshold (SECRT-2599), or refuse it for one a team owns, which the user may
    not be the one to approve. None means the block may run."""
    if session.metadata.team_expert:
        return await past_the_teams_limits(
            prep.block, prep.input_data, prep.matched_credentials, user_id, session
        )
    if session.expert_id is None or not _is_paid(
        prep.block, prep.input_data, prep.matched_credentials
    ):
        return None
    needed = await spend_approval_db().spend_approval_required(
        user_id, session.expert_id
    )
    if needed is None:
        return None
    review_id = await spend_approval_db().open_chat_spend_review(
        user_id=user_id,
        session_id=session.session_id,
        needed=needed,
        block_name=prep.block.name,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )
    return ReviewRequiredResponse(
        message=(
            f"{needed.headline}. Tell the user, and after they approve "
            "call run_capability again with the same input. "
            f"{review_card_location(session.metadata)}"
        ),
        session_id=session.session_id,
        block_id=prep.block_id,
        block_name=prep.block.name,
        review_id=review_id,
        input_data=prep.input_data,
    ).from_outside()


async def metered_expert_id(user_id: str, expert_id: str | None) -> str | None:
    """The expert to meter when billing is enabled, independently of file scope."""
    if expert_id is None:
        return None
    if not Settings().config.enable_credit:
        return None
    return expert_id


def _resolve_discriminated_credentials(
    block: AnyBlockSchema,
    input_data: dict[str, Any],
) -> dict[str, CredentialsFieldInfo]:
    """Resolve credential requirements, applying discriminator logic where needed.

    Handles two discrimination modes:
    1. **Provider-based** (``discriminator_mapping`` is set): the discriminator
       field value selects the provider (e.g. an AI model name -> provider).
    2. **URL/host-based** (``discriminator`` is set but ``discriminator_mapping``
       is ``None``): the discriminator field value (typically a URL) is added to
       ``discriminator_values`` so that host-scoped credential matching can
       compare the credential's host against the target URL.
    """
    credentials_fields_info = block.input_schema.get_credentials_fields_info()
    if not credentials_fields_info:
        return {}

    resolved: dict[str, CredentialsFieldInfo] = {}
    required_fields = set(block.input_schema.get_required_fields())

    for field_name, field_info in credentials_fields_info.items():
        effective_field_info = field_info

        if field_info.discriminator:
            discriminator_value = input_data.get(field_info.discriminator)
            if discriminator_value is None:
                field = block.input_schema.model_fields.get(field_info.discriminator)
                if field and field.default is not PydanticUndefined:
                    discriminator_value = field.default

            if (
                field_name not in required_fields
                and not field_info.requires_credentials(discriminator_value)
            ):
                continue

            if discriminator_value is not None:
                if field_info.discriminator_mapping:
                    # Provider-based discrimination (e.g. model -> provider)
                    if discriminator_value in field_info.discriminator_mapping:
                        effective_field_info = field_info.discriminate(
                            discriminator_value
                        )
                        effective_field_info.discriminator_values.add(
                            discriminator_value
                        )
                        # Model names are safe to log (not PII); URLs are
                        # intentionally omitted in the host-based branch below.
                        logger.debug(
                            "Discriminated provider for %s: %s -> %s",
                            field_name,
                            discriminator_value,
                            effective_field_info.provider,
                        )
                else:
                    # URL/host-based discrimination (e.g. url -> host matching).
                    # Deep copy to avoid mutating the cached schema-level
                    # field_info (model_copy() is shallow — the mutable set
                    # would be shared).
                    effective_field_info = field_info.model_copy(deep=True)
                    effective_field_info.discriminator_values.add(discriminator_value)
                    logger.debug(
                        "Added discriminator value for host matching on %s",
                        field_name,
                    )

        resolved[field_name] = effective_field_info

    return resolved


# ---------------------------------------------------------------------------
# Agent-generation gate
# ---------------------------------------------------------------------------
#
# Tools that produce or modify agent JSON (create_agent, edit_agent,
# validate_agent_graph, fix_agent_graph) require the parent agent to have
# read the agent-building guide first — otherwise it tends to generate
# JSON that doesn't match the current block schemas, link semantics, or
# AgentExecutorBlock conventions, then waste turns fixing validation
# errors.  ``require_guide_read`` returns an ``ErrorResponse`` the caller
# should short-circuit with, or ``None`` when the guide has been read.


_AGENT_GUIDE_TOOL_NAME = "get_agent_building_guide"
# Mirrors :data:`backend.copilot.tools.skills.DEFAULT_SKILLS` — the
# agent-building guide now also ships as the canonical default skill,
# so calling ``read_skill("agent_building_guide")`` satisfies the gate.
_AGENT_GUIDE_SKILL_NAME = "agent_building_guide"


_ENTER_BUILDING_MODE_TOOL_NAME = "enter_agent_building_mode"


def session_entered_building_mode(session: ChatSession) -> bool:
    """True when this session is in agent-building mode.

    Any of these signals counts: an ``enter_agent_building_mode`` call
    (preferred path), a ``get_agent_building_guide`` call, or a
    ``read_skill(name="agent_building_guide")`` call. All are durable —
    derived from message history, no session-metadata write needed. Called
    at turn start (by the system-prompt builder) this reflects prior turns
    only; called mid-turn (by the building-mode restart) it also sees the
    current turn's in-flight calls.
    """
    return session.has_tool_been_called(
        _ENTER_BUILDING_MODE_TOOL_NAME
    ) or session_read_building_guide(session)


def session_read_building_guide(session: ChatSession) -> bool:
    """True when the agent-building guide was loaded in this session.

    Accepts either the ``get_agent_building_guide`` tool call or a
    ``read_skill(name="agent_building_guide")`` call.
    """
    return session.has_tool_been_called(
        _AGENT_GUIDE_TOOL_NAME
    ) or _read_skill_called_for(session, _AGENT_GUIDE_SKILL_NAME)


def _read_skill_called_for(session: ChatSession, skill_name: str) -> bool:
    """Return True iff the model has called ``read_skill(name=skill_name)``
    in this session (durable history or current-turn in-flight calls).

    Scans tool-call arguments — :meth:`ChatSession.has_tool_been_called`
    only checks tool names, but the skill registry path discriminates by
    argument.  Defensive against malformed JSON / missing args so a
    badly-formed historical row does not crash the guard.

    Same-turn safety: also inspects in-flight calls (captured via
    :meth:`ChatSession.get_inflight_tool_call_args`) so a ``read_skill``
    dispatched earlier in the *current* turn is recognised before its
    row lands in ``session.messages``.
    """
    # In-flight first — newest calls live here and the dispatcher
    # records argument dicts (not strings) so no JSON parsing needed.
    for args in session.get_inflight_tool_call_args("read_skill"):
        if str(args.get("name") or "").strip().lower() == skill_name:
            return True
    # Durable scan of past turns + already-flushed current turn.
    for msg in reversed(session.messages):
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        for tc in msg.tool_calls:
            # Defensive: a persisted row may carry ``function`` as ``None`` or
            # a non-dict if a past producer ever shipped a malformed payload —
            # treat the flat ``name`` / ``arguments`` shape as the fallback so
            # the gate path never raises on bad data.
            fn_raw = tc.get("function")
            fn: dict = fn_raw if isinstance(fn_raw, dict) else {}
            name = fn.get("name") or tc.get("name")
            if name != "read_skill":
                continue
            raw_args = fn.get("arguments") if fn else tc.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    continue
            elif isinstance(raw_args, dict):
                parsed = raw_args
            else:
                continue
            if str(parsed.get("name") or "").strip().lower() == skill_name:
                return True
    return False


def require_guide_read(session: ChatSession, tool_name: str):
    """Return an ErrorResponse if the guide hasn't been loaded this session.

    Accepts either the legacy ``get_agent_building_guide`` tool call OR
    a ``read_skill(name="agent_building_guide")`` call — the skill
    registry now seeds the same content as the canonical default skill,
    so either path satisfies the contract.

    Import inline to keep ``helpers.py`` free of tool-response imports.
    Uses :meth:`ChatSession.has_tool_been_called` which checks both the
    persisted ``messages`` list (session-wide) and the in-flight
    announcement buffer — so a guide call dispatched earlier in the
    *current* turn (before ``session.messages`` flushes at turn end) is
    recognised too.  Otherwise a second tool in the same turn would
    re-fire this guard despite the guide having been called — seen on
    Kimi K2.6 in particular because its aggressive tool-call chaining
    exercises this path far more than Sonnet does.
    """
    # Builder-bound sessions always receive the guide inline via the
    # per-turn ``<builder_context>`` injection (see
    # ``backend.copilot.builder_context``), so no tool-call gate is needed —
    # requiring one would waste a round-trip every turn.
    if session.metadata.builder_graph_id:
        return None
    # An External API call has no earlier calls to find; its client reads the
    # guide through `get_agent_building_guide` when it wants it.
    if session.external_caller:
        return None
    # Building sessions get the guide in the (cached) system prompt — see
    # ``build_builder_system_prompt_suffix``.
    if session.guide_in_system_prompt:
        return None
    if session_read_building_guide(session):
        return None
    if session.has_tool_been_called(_ENTER_BUILDING_MODE_TOOL_NAME):
        inline_guide = not chat_config.transport.supports_sdk or (
            bool(session.metadata.llm_endpoint_id) and not session.sdk_turn_active
        )
        if inline_guide:
            # SDK-less deployment, or a baseline endpoint chat: the enter
            # tool served the guide inline. An SDK turn on an endpoint only
            # requested building mode, so the gate stays closed until the
            # guide is in the system prompt.
            return None
        return ErrorResponse(
            message=(
                "The engine switch is pending — building continues "
                "automatically on the next turn with the guide loaded. End "
                f"your turn now with a brief note; do not retry tool:{tool_name} "
                "in this turn."
            ),
            session_id=session.session_id,
        )
    return ErrorResponse(
        message=(
            f"Call enter_agent_building_mode first, then retry tool:{tool_name}. "
            "It loads the agent-building guide into your system prompt where "
            "it survives context compaction. (tool:get_agent_building_guide or "
            'tool:read_skill with name="agent_building_guide" also satisfy this gate.) '
            "The guide documents required block ids, input/output schemas, "
            "link semantics, and AgentExecutorBlock / MCPToolBlock usage — "
            "generating agent JSON without it produces schema mismatches."
        ),
        session_id=session.session_id,
    )


_LIBRARY_CHECK_TOOL_NAME = "find_library_agent"


def _has_for_creation_args(args: dict) -> bool:
    """``for_creation=True`` + non-empty ``goal_summary``: the inputs the
    hybrid search actually needs. Empty goal_summary soft-fails without
    running the search, so it must not satisfy the gate."""
    if args.get("for_creation") is not True:
        return False
    goal_summary = args.get("goal_summary")
    return isinstance(goal_summary, str) and bool(goal_summary.strip())


def _was_called_for_creation(session: ChatSession) -> bool:
    """True iff a satisfying ``find_library_agent`` call exists in the
    current turn's in-flight buffer. Turn-scoped on purpose: a stale
    call from an earlier turn's unrelated goal must not satisfy the
    gate for a new create_agent request."""
    for args in session.get_inflight_tool_call_args(_LIBRARY_CHECK_TOOL_NAME):
        if _has_for_creation_args(args):
            return True
    return False


def require_library_check(session: ChatSession, tool_name: str):
    """Return an ErrorResponse if ``find_library_agent(for_creation=true)``
    hasn't been called in this session. Bypassed in builder-bound sessions
    (already editing a specific agent)."""
    from .models import ErrorResponse  # noqa: PLC0415 — avoid circular import

    if session.metadata.builder_graph_id:
        return None
    # As in `require_guide_read`: an External API call has no history; its
    # client searches the library with `find_library_agent` itself.
    if session.external_caller:
        return None
    if _was_called_for_creation(session):
        return None
    return ErrorResponse(
        message=(
            f"Before tool:{tool_name} can run, search the user's library for a "
            "workflow that already does what they want. Call "
            "`find_library_agent` with `for_creation=true` and "
            "`goal_summary=<one-sentence description of the user's goal>` "
            "(default-mode substring search does NOT satisfy this gate). "
            "If any workflows are returned, present them to the user and ask "
            "whether they want to reuse one. Only retry "
            f"tool:{tool_name} with `library_check_ack=true` if the user "
            "explicitly chooses to build a new workflow anyway."
        ),
        session_id=session.session_id,
    )
