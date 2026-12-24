"""Per-expert credential grants — which of the owner's integrations an expert may use.

Deny-by-default: an expert reaches only the credentials granted to it here.
That rule cannot apply retroactively, so an expert whose ``credentialsSeededAt``
is still null gets its allow-list seeded on first read from the credentials its
installed workflows actually resolve to. Once stamped, the list is the user's
to curate — a revoked credential stays revoked, and installing a workflow grants
what that workflow needs so adding one never produces a silently broken expert.

System credentials (the platform's own LLM keys, built from settings rather than
stored per user) are never granted and never filtered: every expert may use them,
or no expert could run a single LLM block.
"""

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import prisma.models

from backend.api.features.experts import scheduling
from backend.api.features.experts.models import ExpertCredentialRef
from backend.data import team_expert_connections
from backend.data.db_endpoints import db_endpoint
from backend.data.expert_access import owned_rows_where
from backend.data.model import Credentials
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.service_identity import (
    credential_display_name,
    service_for_credential,
)
from backend.util.exceptions import ExpertNotFoundError

if TYPE_CHECKING:
    from backend.data.graph import GraphModel

from backend.util.exceptions import SubGraphsTooLargeError

logger = logging.getLogger(__name__)


async def _owned_expert(user_id: str, expert_id: str) -> prisma.models.Expert:
    """The expert row alone; ``_seed_if_needed`` loads workflows if it needs them."""
    row = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        },
    )
    if row is None:
        raise ExpertNotFoundError(expert_id)
    return row


async def _user_credentials(
    user_id: str, organization_id: str | None
) -> list[Credentials]:
    from backend.integrations.creds_manager import IntegrationCredentialsManager

    return (
        await IntegrationCredentialsManager()
        .scoped(organization_id)
        .store.get_all_creds(user_id)
    )


async def _derive_from_workflows(
    user_id: str, expert: prisma.models.Expert
) -> tuple[dict[str, str], bool]:
    """Credential id → provider for everything this expert's workflows resolve to.

    Returns ``(derived, is_complete)``. ``is_complete`` is False when any
    workflow failed to resolve, which keeps the seed pending: a transient
    graph-load failure must not be frozen in as "this expert reaches nothing",
    because enforcement would then block every run it has until the user
    noticed and re-granted by hand.
    """
    from backend.copilot.tools.utils import match_user_credentials_to_graph
    from backend.data.graph import get_graph

    derived: dict[str, str] = {}
    is_complete = True
    owned_ids: set[str] | None = None
    for workflow in expert.Workflows or []:
        library_agent = workflow.LibraryAgent
        if library_agent is None:
            continue
        try:
            # In the expert's organization, where the hire installed it: a
            # read outside it finds no marketplace workflow's graph.
            graph = await get_graph(
                library_agent.agentGraphId,
                library_agent.agentGraphVersion,
                user_id,
                include_subgraphs=True,
                organization_id=expert.organizationId,
            )
            # A workflow whose graph is gone resolves to nothing and always
            # will; that is a complete answer, not a failure to retry.
            if graph is None:
                continue
            matched, _ = await match_user_credentials_to_graph(
                user_id, graph, organization_id=expert.organizationId
            )
            pickers = _picker_credential_ids(graph)
            if pickers and owned_ids is None:
                owned_ids = {
                    c.id
                    for c in await _user_credentials(user_id, expert.organizationId)
                }
        except SubGraphsTooLargeError:
            # Past what one read may load, which will not change by itself; a
            # complete answer, like a workflow whose graph is gone.
            continue
        except Exception:
            logger.warning(
                f"Could not derive credentials for workflow #{workflow.id} on "
                f"expert #{expert.id}; leaving the seed pending",
                exc_info=True,
            )
            is_complete = False
            continue
        for meta in matched.values():
            if not is_system_credential(meta.id):
                derived[meta.id] = str(meta.provider)
        for credential_id, provider in pickers.items():
            if credential_id in (owned_ids or set()) and not is_system_credential(
                credential_id
            ):
                derived.setdefault(credential_id, provider)
    return derived, is_complete


def _picker_credential_ids(graph: "GraphModel") -> dict[str, str]:
    """Credential id → provider for picker-populated fields (``_credentials_id``).

    These never appear in ``match_user_credentials_to_graph``, which only sees
    explicit credential fields, yet the executor holds them to the same grants.
    """
    found: dict[str, str] = {}
    for part in [graph, *graph.sub_graphs]:
        for node in part.nodes:
            if not node.input_default:
                continue
            for info in node.block.input_schema.get_auto_credentials_fields().values():
                value = node.input_default.get(info["field_name"])
                if isinstance(value, dict) and isinstance(
                    value.get("_credentials_id"), str
                ):
                    found[value["_credentials_id"]] = str(
                        info.get("config", {}).get("provider", "unknown")
                    )
    return found


async def _seed_if_needed(user_id: str, expert: prisma.models.Expert) -> None:
    """Seed the allow-list from the expert's workflows, once.

    An incomplete derivation writes what it found but leaves the expert
    unstamped, so the next read retries the workflows that failed. Re-deriving
    is safe because it only ever adds grants — see ``_stamp_seeded`` for the one
    case where that is not good enough.
    """
    if expert.credentialsSeededAt is not None:
        return
    # Only while still pending: once settle_credential_seed has stamped the
    # seed, a workflow the expert installs next must not feed it.
    if expert.Workflows is None:
        pending = await prisma.models.Expert.prisma().find_first(
            where={"id": expert.id, "credentialsSeededAt": None},
            include={"Workflows": {"include": {"LibraryAgent": True}}},
        )
        if pending is None:
            return
        expert = pending
    derived, is_complete = await _derive_from_workflows(user_id, expert)
    if derived:
        await prisma.models.ExpertCredential.prisma().create_many(
            data=[
                {
                    "expertId": expert.id,
                    "credentialId": credential_id,
                    "provider": provider,
                }
                for credential_id, provider in derived.items()
            ],
            skip_duplicates=True,
        )
    if not is_complete:
        return
    # Stamped even when nothing was derived: an expert with no workflows has
    # legitimately been offered nothing, and re-deriving on every read would
    # pay for a graph load per workflow on every header render.
    await _stamp_seeded(expert.id)


async def _stamp_seeded(expert_id: str) -> None:
    """Mark the allow-list as curated, so seeding never runs again.

    Re-seeding is additive, so a pending seed can never undo a *grant* — but it
    can undo a *revoke* by re-deriving the credential the user just removed.
    Revoking therefore finalizes the seed even if derivation never completed:
    an expert missing a grant is a visible, fixable problem, while one that
    silently regains access the user revoked is a broken promise.
    """
    await prisma.models.Expert.prisma().update_many(
        where={"id": expert_id, "credentialsSeededAt": None},
        data={"credentialsSeededAt": datetime.now(timezone.utc)},
    )


async def _grants(expert_id: str) -> list[prisma.models.ExpertCredential]:
    return await prisma.models.ExpertCredential.prisma().find_many(
        where={"expertId": expert_id}, order={"createdAt": "asc"}
    )


def _to_refs(
    grants: list[prisma.models.ExpertCredential],
    credentials: list[Credentials],
) -> list[ExpertCredentialRef]:
    """Grants joined against the owner's live credentials.

    A grant whose credential no longer exists is dropped rather than rendered:
    the row is inert (enforcement matches on id, and the id resolves to
    nothing), and showing a logo for a deleted credential would claim access
    the expert does not have.
    """
    by_id = {c.id: c for c in credentials}
    refs: list[ExpertCredentialRef] = []
    for grant in grants:
        credential = by_id.get(grant.credentialId)
        # A grant of one of the platform's own keys is left over from before
        # SDK keys counted as the platform's (seeding stored them like a user's
        # account). Every expert may use those keys anyway, so the row would
        # only list the platform's key as one of the user's accounts.
        if credential is None or is_system_credential(credential.id):
            continue
        identity = service_for_credential(credential)
        refs.append(
            ExpertCredentialRef(
                credential_id=credential.id,
                provider=str(credential.provider),
                title=credential_display_name(credential),
                type=str(credential.type),
                service=identity.service,
                service_name=identity.name,
                service_icon=identity.icon,
            )
        )
    return refs


@db_endpoint
async def list_expert_credentials(
    user_id: str, expert_id: str
) -> list[ExpertCredentialRef]:
    expert = await _owned_expert(user_id, expert_id)
    await _seed_if_needed(user_id, expert)
    grants, credentials = await _grants(expert_id), await _user_credentials(
        user_id, expert.organizationId
    )
    return _to_refs(grants, credentials)


@db_endpoint
async def grant_expert_credentials(
    user_id: str, expert_id: str, credential_ids: list[str]
) -> list[ExpertCredentialRef]:
    """Grant credentials to an expert. Unknown or system ids are rejected.

    Rejecting rather than ignoring: a silently dropped id would leave the user
    looking at a management list that disagrees with what they just added.
    """
    expert = await _owned_expert(user_id, expert_id)
    credentials = await _user_credentials(user_id, expert.organizationId)
    by_id = {c.id: c for c in credentials}

    unknown = [
        credential_id
        for credential_id in credential_ids
        if credential_id not in by_id or is_system_credential(credential_id)
    ]
    if unknown:
        raise ValueError(f"Not your credentials: {', '.join(sorted(unknown))}")

    # Seed before granting so the seed cannot later overwrite an explicit add.
    await _seed_if_needed(user_id, expert)
    if credential_ids:
        await prisma.models.ExpertCredential.prisma().create_many(
            data=[
                {
                    "expertId": expert_id,
                    "credentialId": credential_id,
                    "provider": str(by_id[credential_id].provider),
                }
                for credential_id in credential_ids
            ],
            skip_duplicates=True,
        )
        # A missing grant is what usually kept a scheduled workflow from
        # getting its schedule at install time; now is the moment to retry.
        await scheduling.create_pending_workflow_schedules(user_id, expert_id)
    return _to_refs(await _grants(expert_id), credentials)


@db_endpoint
async def revoke_expert_credential(
    user_id: str, expert_id: str, credential_id: str
) -> list[ExpertCredentialRef]:
    expert = await _owned_expert(user_id, expert_id)
    # Seed first: revoking from a never-seeded expert must remove that one
    # credential, not leave an empty list that the next read seeds straight back.
    await _seed_if_needed(user_id, expert)
    await prisma.models.ExpertCredential.prisma().delete_many(
        where={"expertId": expert_id, "credentialId": credential_id}
    )
    # Finalize even if the seed was left pending by a failed derivation, or the
    # next read would re-derive exactly the credential just revoked.
    await _stamp_seeded(expert_id)
    return _to_refs(
        await _grants(expert_id),
        await _user_credentials(user_id, expert.organizationId),
    )


@db_endpoint
async def settle_credential_seed(user_id: str, expert_id: str) -> None:
    """Freeze the allow-list before the expert changes its own workflows.

    Seeding derives grants from installed workflows, so an install made from
    the expert's own session must not be able to feed it. Stamped even when a
    workflow failed to derive: a missing grant is visible and fixable, while a
    self-granted one is not.
    """
    expert = await _owned_expert(user_id, expert_id)
    await _seed_if_needed(user_id, expert)
    await _stamp_seeded(expert.id)


@db_endpoint
async def expert_allowed_credential_ids(user_id: str, expert_id: str) -> list[str]:
    """The credential ids *expert_id* may use. Enforcement's source of truth.

    For an expert a team owns, those of its grants that still name a live
    connection of the team's or its organization's, while *user_id* is in that
    team.

    Raises ``ExpertNotFoundError`` for an expert the user may not work with, so
    a bad scope fails the run rather than falling through to unrestricted access.
    """
    try:
        expert = await _owned_expert(user_id, expert_id)
    except ExpertNotFoundError:
        granted = await team_expert_connections.list_team_expert_connections(
            user_id, expert_id
        )
        return [shared.credentials.id for shared in granted]
    await _seed_if_needed(user_id, expert)
    return [grant.credentialId for grant in await _grants(expert_id)]


@db_endpoint
async def seeded_expert_credential_ids(
    user_id: str, expert_id: str
) -> list[str] | None:
    """``expert_allowed_credential_ids`` without its seed: ``None`` while the
    allow-list is unseeded, so the read never writes and can run beside other
    reads. A caller then seeds with ``expert_allowed_credential_ids``.

    Raises ``ExpertNotFoundError`` for an expert the user does not own.
    """
    expert = await _owned_expert(user_id, expert_id)
    if expert.credentialsSeededAt is None:
        return None
    return [grant.credentialId for grant in await _grants(expert_id)]


def filter_credentials_for_expert(
    credentials: list[Credentials], allowed_ids: set[str]
) -> list[Credentials]:
    """Drop credentials an expert has not been granted, keeping the platform's."""
    return [
        credential
        for credential in credentials
        if is_system_credential(credential.id) or credential.id in allowed_ids
    ]
