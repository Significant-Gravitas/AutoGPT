"""What a sign-in has to allow for our steps to run with it.

A person's own connection is widened when a run needs more. A team's or an
organization's isn't, so its sign-in asks at once for what the work that may use it
needs. It asks for everything our steps can use while none of it uses the service yet,
and when it runs a workflow that can't be looked into.

A workflow counts in the version it is kept in, and in an older one that a trigger or a
saved input still runs. An older one that only a schedule still runs doesn't count: the
scheduler knows it, and isn't asked here.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum

from prisma.models import AgentGraph
from prisma.types import (
    AgentGraphWhereInput,
    AgentPresetWhereInput,
    LibraryAgentWhereInput,
    TeamWhereInput,
)
from pydantic import BaseModel, Field

from backend.api.features.integrations import workflow_chains
from backend.api.features.integrations.workflow_chains import (
    RUNS_ANOTHER,
    blocks_of_chains,
)
from backend.api.features.library.shared_entries import usable_entries_where
from backend.blocks import get_block_definition, get_blocks
from backend.data import shared_credential_access as access
from backend.data.db import prisma
from backend.data.expert_access import (
    all_team_experts_where,
    live_teams_experts_where,
)
from backend.integrations.oauth import DEVICE_HANDLERS_BY_NAME, HANDLERS_BY_NAME
from backend.integrations.providers import provider_key
from backend.util.cache import cached


class WorkThere(StrEnum):
    """What the work that may use a sign-in needs of a service."""

    NEEDS_THESE = "needs_these"
    USES_NONE = "uses_none"
    # A workflow there runs one that can't be looked into, so it may need anything.
    NOT_ALL_READ = "not_all_read"


class SignInScopes(BaseModel):
    provider: str
    scopes: list[str] = Field(
        description="What to ask the service for, its default scopes included."
    )
    work_there: WorkThere = Field(
        description="`needs_these`: `scopes` is what the workflows that may use the "
        "connection need. Otherwise it is everything our steps can use: none of them "
        "uses the service (`uses_none`), or what they need couldn't all be read, and "
        "may be any of it (`not_all_read`)."
    )


async def shared_sign_in_scopes(
    user_id: str, organization_id: str, team_id: str | None
) -> list[SignInScopes]:
    """What a sign-in made for the team *team_id*, or for the organization when it is
    None, should ask each service for.

    Raises:
        NotFoundError: the team isn't one of the organization's, or it's archived.
        NotAuthorizedError: the organization is personal, or *user_id* may not manage
            connections there.
    """
    await access.require_connection_manager(user_id, organization_id, team_id)
    block_ids = await _blocks_used(user_id, organization_id, team_id)
    needed = scopes_of_steps(block_ids or ())
    otherwise = WorkThere.USES_NONE if block_ids is not None else WorkThere.NOT_ALL_READ
    return [
        SignInScopes(
            provider=provider,
            scopes=sorted(_default_scopes(provider) | needed.get(provider, every)),
            work_there=WorkThere.NEEDS_THESE if provider in needed else otherwise,
        )
        for provider, every in sorted(scopes_of_every_step().items())
    ]


async def scopes_of_graphs(
    graphs: Sequence[AgentGraph], organization_id: str
) -> list[dict[str, list[str]] | None]:
    """For each of *graphs*, which work in the organization and were read with their
    nodes: by service, what its steps and those of the workflows it runs need of a
    sign-in there. None for one whose chain can't be read whole."""
    own = [{node.agentBlockId for node in graph.Nodes or []} for graph in graphs]
    calling = [i for i, block_ids in enumerate(own) if RUNS_ANOTHER in block_ids]
    chains = await blocks_of_chains([graphs[i] for i in calling], organization_id)
    blocks: list[set[str] | None] = [*own]
    for i, chain in zip(calling, chains):
        blocks[i] = chain
    return [
        (
            None
            if block_ids is None
            else {
                provider: sorted(scopes)
                for provider, scopes in sorted(scopes_of_steps(block_ids).items())
            }
        )
        for block_ids in blocks
    ]


def scopes_of_steps(block_ids: Iterable[str]) -> dict[str, frozenset[str]]:
    """By service, every scope one of these steps needs of a sign-in there. A service
    is left out when none of them signs in to it, or needs a scope to. So is one that
    only a step switched off here uses: nobody can sign in to it."""
    found: defaultdict[str, set[str]] = defaultdict(set)
    for block_id in set(block_ids):
        block = get_block_definition(block_id)
        if block is None or block.disabled:
            continue
        for field in block.input_schema.get_credentials_fields_info().values():
            if "oauth2" not in field.supported_types or not field.required_scopes:
                continue
            # A step that takes one of several services needs none in particular.
            if len(field.provider) == 1:
                [provider] = field.provider
                found[provider_key(provider)] |= field.required_scopes
    return {provider: frozenset(scopes) for provider, scopes in found.items()}


@cached(ttl_seconds=3600)
def scopes_of_every_step() -> Mapping[str, frozenset[str]]:
    """For every service our steps sign in to, all they can need there."""
    return scopes_of_steps(get_blocks())


def _default_scopes(provider: str) -> frozenset[str]:
    handler = HANDLERS_BY_NAME.get(provider) or DEVICE_HANDLERS_BY_NAME.get(provider)
    return frozenset(handler.DEFAULT_SCOPES if handler else ())


async def _blocks_used(
    user_id: str, organization_id: str, team_id: str | None
) -> set[str] | None:
    """The blocks in the team's workflows that *user_id* may open, triggers of theirs
    included, in those of its experts, and in the workflows these run. For the
    organization, whose connection every team may use, in those of all its teams and its
    own. None when one of them runs a chain that can't be read whole."""
    counts = _workflows_that_count(user_id, organization_id, team_id)
    rows = await prisma.agentnode.group_by(
        by=["agentBlockId"], where={"AgentGraph": {"is": counts}}
    )
    block_ids = {row["agentBlockId"] for row in rows if "agentBlockId" in row}
    if RUNS_ANOTHER not in block_ids:
        return block_ids
    calling = await prisma.agentgraph.find_many(
        where={"AND": [counts, {"Nodes": {"some": {"agentBlockId": RUNS_ANOTHER}}}]},
        # More than one read may load aren't read, and one more says so.
        take=workflow_chains.MAX_WORKFLOWS + 1,
    )
    for chain in await blocks_of_chains(calling, organization_id):
        if chain is None:
            return None
        block_ids |= chain
    return block_ids


def _workflows_that_count(
    user_id: str, organization_id: str, team_id: str | None
) -> AgentGraphWhereInput:
    # Archiving an entry stops nothing: its triggers and schedules go on.
    entry: LibraryAgentWhereInput = {
        "organizationId": organization_id,
        "isDeleted": False,
        **usable_entries_where(user_id),
    }
    # Where a saved input runs is its own place, not the workflow's: one from the
    # Marketplace is kept in its creator's organization.
    saved: AgentPresetWhereInput = {
        "organizationId": organization_id,
        "isDeleted": False,
    }
    runnable: AgentGraphWhereInput = {
        "OR": [
            {
                "organizationId": organization_id,
                "OR": [{"userId": user_id}, {"userId": None}],
            },
            {"LibraryAgents": {"some": entry.copy()}},
        ]
    }
    if team_id is not None:
        entry["teamId"] = team_id
        saved["teamId"] = team_id
        expert = all_team_experts_where(organization_id, team_id)
    else:
        # A team that is gone does nothing any more.
        live_team: TeamWhereInput = {"archivedAt": None}
        expert = live_teams_experts_where(organization_id)
        entry["AND"] = [{"OR": [{"teamId": None}, {"Team": {"is": live_team}}]}]
        saved["OR"] = [{"teamId": None}, {"Team": {"is": live_team}}]
    experts_entry: LibraryAgentWhereInput = {
        "organizationId": organization_id,
        "isDeleted": False,
        "ExpertWorkflows": {
            "some": {"Expert": {"is": {**expert, "isArchived": False}}}
        },
    }
    return {
        "OR": [
            {"LibraryAgents": {"some": {"OR": [entry, experts_entry]}}},
            {"AND": [{"Presets": {"some": saved}}, runnable]},
        ]
    }
