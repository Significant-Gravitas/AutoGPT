"""Shared utilities for chat tools."""

import asyncio
import logging
import re
from collections.abc import Mapping
from typing import Any

from backend.api.features.library import model as library_model
from backend.copilot.context import is_unattended_turn
from backend.copilot.credential_selection import (
    host_selection_key,
    selected_credentials,
    turn_credential_pins,
)
from backend.copilot.model import ChatSession
from backend.data.db_accessors import library_db, orgs_db, store_db
from backend.data.graph import GraphModel
from backend.data.model import (
    Credentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
    HostScopedCredentials,
    OAuth2Credentials,
    is_refused_sdk_default,
)
from backend.integrations.credential_scope import (
    CurrentCredentialScope,
    acting_team_expert,
    credential_organization_id,
)
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import turn_connections
from backend.integrations.oauth.refresh_failure import reconnect_required
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NotFoundError
from backend.util.request import CREDENTIAL_REJECTED_STATUS_CODES

from .external_scope import in_tenant
from .models import ErrorResponse

logger = logging.getLogger(__name__)

# Shared UUID v4 pattern used by multiple tools for direct ID lookups.
_UUID_V4_PATTERN = re.compile(
    r"^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$",
    re.IGNORECASE,
)


def is_uuid(text: str) -> bool:
    """Check if text is a valid UUID v4."""
    return bool(_UUID_V4_PATTERN.match(text.strip()))


# Matches "creator/slug" identifiers used in the marketplace
_CREATOR_SLUG_PATTERN = re.compile(r"^[\w-]+/[\w-]+$")


def is_creator_slug(text: str) -> bool:
    """Check if text matches a 'creator/slug' marketplace identifier."""
    return bool(_CREATOR_SLUG_PATTERN.match(text.strip()))


async def fetch_graph_from_store_slug(
    username: str,
    agent_name: str,
) -> tuple[GraphModel | None, Any | None]:
    """
    Fetch graph from store by username/agent_name slug.

    Args:
        username: Creator's username
        agent_name: Agent name/slug

    Returns:
        tuple[Graph | None, StoreAgentDetails | None]: The graph and store agent details,
        or (None, None) if not found.

    Raises:
        NotFoundError: If the listing's version is unavailable or deleted.
        DatabaseError: If there's a database error during lookup.
    """
    sdb = store_db()
    try:
        store_agent = await sdb.get_store_agent_details(username, agent_name)
    except NotFoundError:
        return None, None

    # Sub-graphs are needed to aggregate the full set of required credentials.
    graph = await sdb.get_available_graph(
        store_agent.store_listing_version_id,
        hide_nodes=False,
        include_subgraphs=True,
    )
    return graph, store_agent


def extract_credentials_from_schema(
    credentials_input_schema: dict[str, Any] | None,
) -> list[CredentialsMetaInput]:
    """
    Extract credential requirements from graph's credentials_input_schema.

    This consolidates duplicated logic from get_agent_details.py and setup_agent.py.

    Args:
        credentials_input_schema: The credentials_input_schema from a Graph object

    Returns:
        List of CredentialsMetaInput with provider and type info
    """
    credentials: list[CredentialsMetaInput] = []

    if (
        not isinstance(credentials_input_schema, dict)
        or "properties" not in credentials_input_schema
    ):
        return credentials

    for cred_name, cred_schema in credentials_input_schema["properties"].items():
        provider = _extract_provider_from_schema(cred_schema)
        cred_type = _extract_credential_type_from_schema(cred_schema)

        credentials.append(
            CredentialsMetaInput(
                id=cred_name,
                title=cred_schema.get("title", cred_name),
                provider=provider,  # type: ignore
                type=cred_type,  # type: ignore
            )
        )

    return credentials


def _serialize_missing_credential(
    field_key: str, field_info: CredentialsFieldInfo
) -> dict[str, Any]:
    """
    Convert credential field info into a serializable dict that preserves all supported
    credential types (e.g., api_key + oauth2) so the UI can offer multiple options.
    """
    supported_types = sorted(field_info.supported_types)
    provider = next(iter(field_info.provider), "unknown")
    scopes = sorted(field_info.required_scopes or [])

    result: dict[str, Any] = {
        "id": field_key,
        "title": field_key.replace("_", " ").title(),
        "provider": provider,
        "provider_name": provider.replace("_", " ").title(),
        "type": supported_types[0] if supported_types else "api_key",
        "types": supported_types,
        "scopes": scopes,
    }

    # Include discriminator info so the frontend can auto-match
    # host-scoped credentials (e.g. SendAuthenticatedWebRequestBlock).
    if field_info.discriminator:
        result["discriminator"] = field_info.discriminator
    if field_info.discriminator_values:
        result["discriminator_values"] = sorted(
            str(v) for v in field_info.discriminator_values
        )

    return result


def build_missing_credentials_from_graph(
    graph: GraphModel, matched_credentials: dict[str, CredentialsMetaInput] | None
) -> dict[str, Any]:
    """
    Build a missing_credentials mapping from a graph's aggregated credentials inputs,
    preserving all supported credential types for each field.
    """
    matched_keys = set(matched_credentials.keys()) if matched_credentials else set()
    aggregated_fields = graph.regular_credentials_inputs

    return {
        field_key: _serialize_missing_credential(field_key, field_info)
        for field_key, (field_info, _, _) in aggregated_fields.items()
        if field_key not in matched_keys
    }


def build_missing_credentials_from_field_info(
    credential_fields: dict[str, CredentialsFieldInfo],
    matched_keys: set[str],
) -> dict[str, Any]:
    """
    Build missing_credentials mapping from a simple credentials field info dictionary.
    """
    return {
        field_key: _serialize_missing_credential(field_key, field_info)
        for field_key, field_info in credential_fields.items()
        if field_key not in matched_keys
    }


def _extract_provider_from_schema(cred_schema: dict[str, Any]) -> str:
    """Extract provider from credential schema."""
    if "credentials_provider" in cred_schema and cred_schema["credentials_provider"]:
        return cred_schema["credentials_provider"][0]
    if "properties" in cred_schema and "provider" in cred_schema["properties"]:
        return cred_schema["properties"]["provider"].get("const", "unknown")
    return "unknown"


def _extract_credential_type_from_schema(cred_schema: dict[str, Any]) -> str:
    """Extract credential type from credential schema."""
    if "credentials_types" in cred_schema and cred_schema["credentials_types"]:
        return cred_schema["credentials_types"][0]
    if "properties" in cred_schema and "type" in cred_schema["properties"]:
        return cred_schema["properties"]["type"].get("const", "api_key")
    return "api_key"


async def get_or_create_library_agent(
    graph: GraphModel,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> library_model.LibraryAgent:
    """
    Get existing library agent or create new one.

    This consolidates duplicated logic from run_agent.py and setup_agent.py.

    Args:
        graph: The Graph to add to library
        user_id: The user's ID
        organization_id, team_id: The scope the entry belongs to. An entry is
            reused only in exactly that scope, the one for ``graph``'s version
            first; an entry in another scope is never reused, and a new one is
            made in this scope instead.

    Returns:
        LibraryAgent instance; an archived entry is reused as it is.
    """
    # An entry in use first, then an archived one: making a new entry would
    # restore the archived one with the upsert, which un-archives it.
    for include_archived in (False, True):
        for graph_version in (graph.version, None):
            existing = await library_db().get_library_agent_by_graph_id(
                graph_id=graph.id,
                user_id=user_id,
                graph_version=graph_version,
                include_archived=include_archived,
                organization_id=organization_id,
                team_id_restriction=team_id,
                exact_scope=True,
            )
            if existing and (existing.organization_id, existing.team_id) == (
                organization_id,
                team_id,
            ):
                return existing

    library_agents = await library_db().create_library_agent(
        graph=graph,
        user_id=user_id,
        create_library_agents_for_sub_graphs=False,
        organization_id=organization_id,
        team_id=team_id,
    )
    assert len(library_agents) == 1, "Expected 1 library agent to be created"
    return library_agents[0]


async def match_credentials_to_requirements(
    user_id: str,
    requirements: dict[str, CredentialsFieldInfo],
    expert_id: str | None = None,
    session_id: str | None = None,
    optional_fields: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, CredentialsMetaInput], list[CredentialsMetaInput]]:
    """
    Match user's credentials against a dictionary of credential requirements.

    This is the core matching logic shared by both graph and block credential matching.
    With a ``session_id`` the match is a chat tool's: the credential the user
    picked in that chat is used, and a choice between several is left to them.
    A field in ``optional_fields`` that no credential fits is left out rather
    than reported missing, unless the running turn's schedule pinned its
    account: running without it is the switch the pin exists to prevent.
    """
    matched: dict[str, CredentialsMetaInput] = {}
    missing: list[CredentialsMetaInput] = []

    if not requirements:
        return matched, missing

    available_creds = keep_to_pins(await get_user_credentials(user_id, expert_id))
    selected = await selected_credentials(session_id)
    can_ask = _can_ask_user(session_id)

    for field_name, field_info in requirements.items():
        matching_cred = find_matching_credential(
            available_creds, field_info, selected, ask_when_ambiguous=can_ask
        )

        if matching_cred:
            try:
                matched[field_name] = create_credential_meta_from_match(matching_cred)
            except Exception as e:
                logger.error(
                    f"Failed to create CredentialsMetaInput for field '{field_name}': "
                    f"provider={matching_cred.provider}, type={matching_cred.type}, "
                    f"credential_id={matching_cred.id}",
                    exc_info=True,
                )
                provider = next(iter(field_info.provider), "unknown")
                cred_type = next(iter(field_info.supported_types), "api_key")
                missing.append(
                    CredentialsMetaInput(
                        id=field_name,
                        provider=provider,  # type: ignore
                        type=cred_type,  # type: ignore
                        title=f"{field_name} (validation failed: {e})",
                    )
                )
        elif (
            field_name in optional_fields
            and not _pinned_for(field_info)
            and not any(_credential_fits(c, field_info) for c in available_creds)
        ):
            continue
        else:
            provider = next(iter(field_info.provider), "unknown")
            cred_type = next(iter(field_info.supported_types), "api_key")
            missing.append(
                CredentialsMetaInput(
                    id=field_name,
                    provider=provider,  # type: ignore
                    type=cred_type,  # type: ignore
                    title=field_name.replace("_", " ").title(),
                )
            )

    return matched, missing


async def get_user_credentials(
    user_id: str,
    expert_id: str | None = None,
    *,
    organization_id: (
        str | None | CurrentCredentialScope
    ) = CurrentCredentialScope.CURRENT,
) -> list[Credentials]:
    """Get the credentials available for a user, scoped to an expert if given."""
    credentials, granted = await credentials_with_grants(
        user_id, expert_id, organization_id=organization_id
    )
    if granted is None:
        return credentials

    from backend.api.features.experts.credentials import filter_credentials_for_expert

    return filter_credentials_for_expert(credentials, granted)


async def credentials_with_grants(
    user_id: str,
    expert_id: str | None,
    *,
    organization_id: (
        str | None | CurrentCredentialScope
    ) = CurrentCredentialScope.CURRENT,
) -> tuple[list[Credentials], set[str] | None]:
    """The account's credentials, and the ids *expert_id* was granted (``None``
    for a plain session, which keeps everything).

    The two are read side by side, and a failure is raised in the order they
    ran one after the other. An expert's first grants read seeds its grants,
    a write, so that read still waits until the credentials have been read.
    """
    org_id = (
        credential_organization_id()
        if organization_id is CurrentCredentialScope.CURRENT
        else organization_id
    )
    actor = acting_team_expert()
    if actor is not None:
        # A team's expert: what it was granted, and nobody's own list.
        if expert_id != actor.expert_id:
            raise NotFoundError(f"Expert #{expert_id} not found")
        usable = await turn_connections().scoped(org_id).store.get_all_creds(user_id)
        return usable, {c.id for c in usable}
    store = IntegrationCredentialsManager().scoped(org_id).store
    if expert_id is None:
        return await store.get_all_creds(user_id), None

    from backend.data.db_accessors import experts_db

    experts = experts_db()
    saved_org, _ = await experts.resolve_private_expert_tenancy(user_id, expert_id)
    if organization_id is not CurrentCredentialScope.CURRENT and saved_org != org_id:
        raise NotFoundError(f"Expert #{expert_id} not found")
    store = store.scoped(saved_org)
    credentials, granted = await asyncio.gather(
        store.get_all_creds(user_id),
        experts.seeded_expert_credential_ids(user_id, expert_id),
        return_exceptions=True,
    )
    if isinstance(credentials, BaseException):
        raise credentials
    if isinstance(granted, BaseException):
        raise granted
    if granted is None:
        granted = await experts.expert_allowed_credential_ids(user_id, expert_id)
    return credentials, set(granted)


async def scope_credentials_to_expert(
    user_id: str,
    expert_id: str | None,
    credentials: list[Credentials],
) -> list[Credentials]:
    """Narrow *credentials* to what *expert_id* has been granted.

    A plain (non-expert) session passes ``expert_id=None`` and keeps everything.
    Filtering at selection time — rather than only at the executor's gate — is
    what makes an ungranted integration surface as "missing credentials", so the
    user is offered the connect/grant step instead of a run that fails later.
    """
    if expert_id is None:
        return credentials

    from backend.api.features.experts.credentials import filter_credentials_for_expert
    from backend.data.db_accessors import experts_db

    allowed = set(await experts_db().expert_allowed_credential_ids(user_id, expert_id))
    return filter_credentials_for_expert(credentials, allowed)


def keep_to_pins(available: list[Credentials]) -> list[Credentials]:
    """For each provider the running turn's schedule pinned, leave only the
    pinned account.

    The user chose that account for the schedule. Running on another of
    theirs, or on the platform's, is the silent switch the pin exists to
    prevent, whether the pinned one was deleted or cannot do this step (a
    missing scope). Then nothing fits, and the unattended error names the
    pinned account (SECRT-2804). Host-scoped and MCP credentials are one per
    target, not one per account, so a pin for one target leaves the others.
    """
    pins = turn_credential_pins()
    if not pins:
        return available
    return [
        c
        for c in available
        if _provider_slug(c) not in pins
        or c.id == pins[_provider_slug(c)].id
        or is_per_target_credential(c)
    ]


def _pinned_for(field_info: CredentialsFieldInfo) -> bool:
    """Whether the schedule chose an account for this field."""
    pins = turn_credential_pins()
    if field_info.supported_types == {"host_scoped"}:
        return any(
            _selection_key(p.lower(), field_info) in pins for p in field_info.provider
        )
    return any(
        str(getattr(p, "value", p)) in pins
        for p in field_info.provider
        if p != ProviderName.MCP
    )


def is_per_target_credential(cred: Credentials) -> bool:
    """One credential per host or MCP server, rather than one per account."""
    return cred.type == "host_scoped" or cred.provider == ProviderName.MCP


def _can_ask_user(session_id: str | None) -> bool:
    """Whether a choice between the user's accounts can be handed back to them.

    Only a chat tool can, and only on a turn someone is watching. A scheduled
    turn's setup card goes unanswered and the step ends as "not configured"
    (SECRT-2804), so there the first fit is used, as it is for every other
    caller with nobody to ask. A pick made earlier in the chat still wins.
    """
    return bool(session_id) and not is_unattended_turn()


def find_matching_credential(
    available_creds: list[Credentials],
    field_info: CredentialsFieldInfo,
    selected: Mapping[str, str] | None = None,
    *,
    ask_when_ambiguous: bool = False,
) -> Credentials | None:
    """Find a credential that matches the required provider, type, scopes, host,
    and — for MCP OAuth credentials — the server URL.

    ``selected`` maps a provider or provider:host to the credential picked; a
    pick that fits always wins, even an expired key. ``ask_when_ambiguous`` is
    for a caller that can ask: when several of the user's own credentials fit
    and none was picked, it gets ``None``, which surfaces as a setup card where
    the user chooses. Taking the first fit there would run on whichever account
    was stored first.
    """
    fits = [c for c in available_creds if _credential_fits(c, field_info)]
    if selected:
        # A pick wins even after the provider refused its refresh or its key
        # expired: the run then asks for that account to be reconnected, or
        # for a new key, instead of quietly switching to another one.
        for cred in available_creds:
            if not _credential_fits(cred, field_info, as_pick=True):
                continue
            provider = _provider_slug(cred)
            key = (
                _selection_key(provider, field_info)
                if cred.type == "host_scoped"
                else provider
            )
            if selected.get(key, selected.get(provider)) == cred.id:
                return cred
    # A credential whose refresh the provider refused for good only yields a
    # reconnect card; while any other fits, it must not be picked or counted
    # as a choice. With nothing else, keep it so the card can say why.
    healthy = [c for c in fits if reconnect_required(c) is None]
    fits = healthy or fits
    if field_info.supported_types == {"host_scoped"} and _pinned_for(field_info):
        return None
    own = [c for c in fits if not is_system_credential(c.id)]
    if not ask_when_ambiguous:
        if len(own) > 1 and is_unattended_turn():
            # A schedule made before accounts were chosen at creation.
            logger.info(
                "Unattended turn with no account pinned for %s: using the "
                "first saved of %d (%s)",
                _provider_slug(own[0]),
                len(own),
                fits[0].id,
            )
        return fits[0] if fits else None
    if len(own) > 1:
        return None
    return own[0] if own else (fits[0] if fits else None)


def _provider_slug(cred: Credentials) -> str:
    # ProviderName is a str-Enum: str() would render "ProviderName.X".
    return str(getattr(cred.provider, "value", cred.provider))


def _selection_key(provider: str, field_info: CredentialsFieldInfo) -> str:
    keys = {
        host_selection_key(provider, url)
        for url in field_info.discriminator_values
        if isinstance(url, str)
    }
    return next(iter(keys)) if len(keys) == 1 else provider


def _credential_fits(
    cred: Credentials, field_info: CredentialsFieldInfo, *, as_pick: bool = False
) -> bool:
    # An expired key is refused when it loads, so it never shadows a key that
    # works. Only as the user's own pick does it fit, so the run can say so.
    if cred.type == "api_key" and cred.is_expired() and not as_pick:
        return False
    if cred.provider not in field_info.provider:
        return False
    if is_refused_sdk_default(cred.id):
        # The operator's own key for a provider whose SDK default can't run:
        # ``creds_manager.get`` refuses it, so it fits no field. Counting it
        # would pick it over the "Use Credits" system credential in a watched
        # chat, or make it a second "own" account to choose between.
        return False
    if cred.type not in field_info.supported_types:
        return False
    if cred.type == "oauth2" and not _credential_has_required_scopes(cred, field_info):
        return False
    if cred.type == "host_scoped" and not _credential_is_for_host(cred, field_info):
        return False
    if cred.provider == ProviderName.MCP and not _credential_is_for_mcp_server(
        cred, field_info
    ):
        return False
    return True


def create_credential_meta_from_match(
    matching_cred: Credentials,
) -> CredentialsMetaInput:
    """Create a CredentialsMetaInput from a matched credential."""
    return CredentialsMetaInput(
        id=matching_cred.id,
        provider=matching_cred.provider,  # type: ignore
        type=matching_cred.type,
        title=matching_cred.title,
    )


async def match_user_credentials_to_graph(
    user_id: str,
    graph: GraphModel,
    expert_id: str | None = None,
    session_id: str | None = None,
    available_credentials: list[Credentials] | None = None,
    *,
    organization_id: (
        str | None | CurrentCredentialScope
    ) = CurrentCredentialScope.CURRENT,
) -> tuple[dict[str, CredentialsMetaInput], list[str]]:
    """
    Match user's available credentials against graph's required credentials.

    Uses graph.aggregate_credentials_inputs() which handles credentials from
    multiple nodes and uses frozensets for provider matching.

    Args:
        user_id: The user's ID
        graph: The Graph with credential requirements
        expert_id: Optional expert whose credential grants constrain matching.
        session_id: Optional session whose credential selections apply.
        available_credentials: Pre-resolved credentials to reuse for this match.
        organization_id: Omitted inherits trusted scope; None selects personal.
            Unused when ``available_credentials`` is given.

    Returns:
        tuple[matched_credentials dict, missing_credential_descriptions list]
    """
    graph_credentials_inputs: dict[str, CredentialsMetaInput] = {}
    missing_creds: list[str] = []

    # Get aggregated credentials requirements from the graph
    aggregated_creds = graph.regular_credentials_inputs
    logger.debug(
        f"Matching credentials for graph {graph.id}: {len(aggregated_creds)} required"
    )

    if not aggregated_creds:
        return graph_credentials_inputs, missing_creds

    # Get the credentials available for the user, narrowed to the expert's grants.
    # Card-building callers can pass a pre-resolved snapshot so matching and the
    # subsequent grant UI use the same data without repeated store reads.
    available_creds = available_credentials
    if available_creds is None:
        available_creds = await get_user_credentials(
            user_id, expert_id, organization_id=organization_id
        )
    available_creds = keep_to_pins(available_creds)
    selected = await selected_credentials(session_id)

    # For each required credential field, find a matching user credential
    # field_info.provider is a frozenset because aggregate_credentials_inputs()
    # combines requirements from multiple nodes. A credential matches if its
    # provider is in the set of acceptable providers.
    for credential_field_name, (
        credential_requirements,
        _,
        _,
    ) in aggregated_creds.items():
        matching_cred = find_matching_credential(
            available_creds,
            credential_requirements,
            selected,
            ask_when_ambiguous=_can_ask_user(session_id),
        )

        if matching_cred:
            try:
                graph_credentials_inputs[credential_field_name] = CredentialsMetaInput(
                    id=matching_cred.id,
                    provider=matching_cred.provider,  # type: ignore
                    type=matching_cred.type,
                    title=matching_cred.title,
                )
            except Exception as e:
                logger.error(
                    f"Failed to create CredentialsMetaInput for field '{credential_field_name}': "
                    f"provider={matching_cred.provider}, type={matching_cred.type}, "
                    f"credential_id={matching_cred.id}",
                    exc_info=True,
                )
                missing_creds.append(
                    f"{credential_field_name} (validation failed: {e})"
                )
        else:
            # Build a helpful error message including scope requirements
            error_parts = [
                f"provider in {list(credential_requirements.provider)}",
                f"type in {list(credential_requirements.supported_types)}",
            ]
            if credential_requirements.required_scopes:
                error_parts.append(
                    f"scopes including {list(credential_requirements.required_scopes)}"
                )
            missing_creds.append(
                f"{credential_field_name} (requires {', '.join(error_parts)})"
            )

    logger.info(
        f"Credential matching complete: {len(graph_credentials_inputs)}/{len(aggregated_creds)} matched"
    )

    return graph_credentials_inputs, missing_creds


def _credential_has_required_scopes(
    credential: OAuth2Credentials,
    requirements: CredentialsFieldInfo,
) -> bool:
    """Check if an OAuth2 credential has all the scopes required by the input."""
    # If no scopes are required, any credential matches
    if not requirements.required_scopes:
        return True
    return set(credential.scopes).issuperset(requirements.required_scopes)


def _credential_is_for_host(
    credential: HostScopedCredentials,
    requirements: CredentialsFieldInfo,
) -> bool:
    """Check if a host-scoped credential matches the host required by the input."""
    # We need to know the host to match host-scoped credentials to.
    # Graph.aggregate_credentials_inputs() adds the node's set URL value (if any)
    # to discriminator_values. No discriminator_values -> no host to match against.
    if not requirements.discriminator_values:
        return True

    # Check that credential host matches required host.
    # Host-scoped credential inputs are grouped by host, so any item from the set works.
    return credential.matches_url(list(requirements.discriminator_values)[0])


def _credential_is_for_mcp_server(
    credential: Credentials,
    requirements: CredentialsFieldInfo,
) -> bool:
    """Check if an MCP OAuth credential matches the required server URL."""
    if not requirements.discriminator_values:
        return True

    server_url = (
        credential.metadata.get("mcp_server_url")
        if isinstance(credential, OAuth2Credentials)
        else None
    )
    return server_url in requirements.discriminator_values if server_url else False


async def check_user_has_required_credentials(
    user_id: str,
    required_credentials: list[CredentialsMetaInput],
    expert_id: str | None = None,
) -> list[CredentialsMetaInput]:
    """
    Check which required credentials the user is missing.

    Args:
        user_id: The user's ID
        required_credentials: List of required credentials

    Returns:
        List of missing credentials (empty if user has all)
    """
    if not required_credentials:
        return []

    available_creds = await get_user_credentials(user_id, expert_id)

    missing: list[CredentialsMetaInput] = []
    for required in required_credentials:
        has_matching = any(
            cred.provider == required.provider and cred.type == required.type
            for cred in available_creds
        )
        if not has_matching:
            missing.append(required)

    return missing


def credential_rejection_status(exc: BaseException) -> int | None:
    """Rejection status from *exc* or anything it was raised from, else ``None``.

    Blocks bubble the provider's failure through ``BlockError`` with the
    original exception on ``__cause__``, so the status only survives one
    level down.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = _status_code_of(current)
        if status in CREDENTIAL_REJECTED_STATUS_CODES:
            return status
        current = current.__cause__ or current.__context__
    return None


def sanitize_provider_message(message: str, max_chars: int = 200) -> str:
    """Bounded one-line copy of a provider error, with secrets removed.

    The input is an upstream body we do not control and may quote the request
    it rejected, so anything that can carry a token is dropped before the text
    reaches the chat.
    """
    text = " ".join(str(message)[:_MAX_SANITIZE_INPUT_CHARS].split())
    text = _BEARER_TOKEN_RE.sub("[redacted]", text)
    text = _URL_QUERY_RE.sub(r"\1", text)
    text = _AUTH_HEADER_RE.sub("[redacted]", text)
    text = _SECRET_PARAM_RE.sub("[redacted]", text)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text


def _status_code_of(exc: BaseException) -> int | None:
    for value in (
        getattr(exc, "status_code", None),  # HTTPClientError, openai, httpx wrappers
        getattr(exc, "status", None),  # aiohttp.ClientResponseError
        getattr(getattr(exc, "response", None), "status_code", None),  # requests
    ):
        if isinstance(value, int):
            return value
    return None


# An upstream reply reaches megabytes and these patterns walk what they are
# given, so the text is cut to this first; no caller's max_chars is near it.
_MAX_SANITIZE_INPUT_CHARS = 4096
_BEARER_TOKEN_RE = re.compile(r"(?i)\bbearer\s+\S+")
_URL_QUERY_RE = re.compile(r"(https?://[^\s\"'?]+)\?\S*")
# Optional quotes around the key and value cover the JSON and dict shapes a
# provider echoes back, and the backslash the shapes it echoes back inside a
# JSON string, where every quote arrives escaped.
_Q = r"\\?['\"]?"
# An Authorization value is a scheme plus its token, so a bare \S+ would eat
# only the scheme and leave the credential sitting behind "[redacted]".
_AUTH_HEADER_RE = re.compile(
    rf"(?i){_Q}\bauthorization\b{_Q}\s*[=:]\s*{_Q}(?:\w[\w-]*\s+)?\S+"
)
_SECRET_PARAM_RE = re.compile(
    rf"(?i){_Q}\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token"
    rf"|client[_-]?secret|token|secret|password)\b{_Q}\s*[=:]\s*"
    # The escape goes inside each quoted branch: before them it eats the opening
    # quote, and the bare \S+ left behind stops a multi-word value at its space.
    # A quoted branch takes escapes within the value too, or it ends at the
    # first escaped quote and leaves the rest of the secret standing.
    rf"(?:\\?\"(?:[^\"\\]|\\.)*\"|\\?'(?:[^'\\]|\\.)*'|{_Q}\S+)"
)


async def chat_tenancy(
    user_id: str, session: ChatSession
) -> tuple[str | None, str | None]:
    """The org and team a workflow started from this chat belongs to: the chat's,
    or the user's default for a chat from before org tagging."""
    if session.organization_id is not None:
        return session.organization_id, session.team_id
    return await orgs_db().get_user_default_team(user_id)


def own_workflow_outside_tenant(
    graph: GraphModel | None, user_id: str, tenant: str | None
) -> bool:
    """Whether *graph* is the caller's own and belongs to another of their orgs.

    Only their own: a workflow somebody else owns is reached through the
    marketplace, which no organization scopes.
    """
    return (
        graph is not None
        and graph.user_id == user_id
        and not in_tenant(graph.organization_id, tenant)
    )


def workflow_in_another_organization(session_id: str | None) -> ErrorResponse:
    return ErrorResponse(
        message=(
            "That workflow belongs to another of your organizations and runs only "
            "from there."
        ),
        error="workflow_in_another_organization",
        session_id=session_id,
    ).from_outside()
