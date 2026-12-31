"""What a sign-in has to allow for our steps to run with it.

A person's own connection is widened when a run needs more. A team's or an
organization's isn't, so its sign-in asks at once for what the work that may use it
needs, or for everything our steps can use while none of it uses the service yet.

A workflow counts in the version it is kept in, and in an older one that a trigger or a
saved input still runs. One that only a schedule still runs doesn't count: the scheduler
knows it, and isn't asked here.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from prisma.enums import OwnerType, ResourceVisibility
from prisma.models import AgentGraph
from prisma.types import (
    AgentGraphWhereInput,
    ExpertWhereInput,
    LibraryAgentWhereInput,
)
from pydantic import BaseModel, Field

from backend.api.features.library.shared_entries import usable_entries_where
from backend.blocks import get_block_definition, get_blocks
from backend.blocks.agent import AgentExecutorBlock
from backend.data import shared_credential_access as access
from backend.data.db import prisma
from backend.data.graph import get_sub_graphs_of_each
from backend.integrations.oauth import DEVICE_HANDLERS_BY_NAME, HANDLERS_BY_NAME
from backend.integrations.providers import provider_key
from backend.util.cache import cached

_RUNS_ANOTHER = AgentExecutorBlock().id


class SignInScopes(BaseModel):
    provider: str
    scopes: list[str] = Field(
        description="What to ask the service for, its default scopes included."
    )
    needed: bool = Field(
        description="Workflows that may use the connection sign in to the service, and "
        "`scopes` is what they need. False: none does, and `scopes` is everything our "
        "steps can use."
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
    block_ids, all_read = await _blocks_used(user_id, organization_id, team_id)
    needed = scopes_of_steps(block_ids)
    return [
        SignInScopes(
            provider=provider,
            scopes=sorted(
                _default_scopes(provider)
                | (needed[provider] if all_read and provider in needed else every)
            ),
            needed=provider in needed,
        )
        for provider, every in sorted(scopes_of_every_step().items())
    ]


async def scopes_of_graphs(
    graphs: Sequence[AgentGraph],
) -> list[dict[str, list[str]] | None]:
    """For each of *graphs*, read with their nodes: by service, what its steps and those
    of the workflows it runs need of a sign-in there. None for one that runs more than
    one read may load."""
    calling = [i for i, graph in enumerate(graphs) if _runs_others(graph)]
    children = await _run_by([graphs[i] for i in calling])
    run_by = {i: children.get(position) for position, i in enumerate(calling)}
    found: list[dict[str, list[str]] | None] = []
    for i, graph in enumerate(graphs):
        run = run_by.get(i, [])
        if run is None:
            found.append(None)
            continue
        scopes = scopes_of_steps(
            node.agentBlockId for each in (graph, *run) for node in each.Nodes or []
        )
        found.append(
            {provider: sorted(scopes[provider]) for provider in sorted(scopes)}
        )
    return found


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
) -> tuple[set[str], bool]:
    """The blocks in the team's workflows that *user_id* may open, triggers of theirs
    included, in those of its experts, and in the workflows these run. For the
    organization, whose connection every team may use, in those of all its teams and its
    own. And whether all were read: a workflow can run more than one read may load."""
    counts = _workflows_that_count(user_id, organization_id, team_id)
    rows = await prisma.agentnode.group_by(
        by=["agentBlockId"], where={"AgentGraph": {"is": counts}}
    )
    block_ids = {row["agentBlockId"] for row in rows if "agentBlockId" in row}
    if _RUNS_ANOTHER not in block_ids:
        return block_ids, True
    calling = await prisma.agentgraph.find_many(
        where={"AND": [counts, {"Nodes": {"some": {"agentBlockId": _RUNS_ANOTHER}}}]},
        include={"Nodes": {"where": {"agentBlockId": _RUNS_ANOTHER}}},
    )
    children = await _run_by(calling)
    block_ids |= {
        node.agentBlockId
        for graphs in children.values()
        for graph in graphs
        for node in graph.Nodes or []
    }
    return block_ids, len(children) == len(calling)


def _workflows_that_count(
    user_id: str, organization_id: str, team_id: str | None
) -> AgentGraphWhereInput:
    entry: LibraryAgentWhereInput = {
        "organizationId": organization_id,
        "isDeleted": False,
        "isArchived": False,
        **usable_entries_where(user_id),
    }
    expert: ExpertWhereInput = {
        "ownerType": OwnerType.TEAM,
        "ownerUserId": None,
        "organizationId": organization_id,
        "visibility": ResourceVisibility.TEAM,
        "isTemplate": False,
        "isArchived": False,
    }
    pinned: AgentGraphWhereInput = {
        "organizationId": organization_id,
        "Presets": {"some": {"isDeleted": False}},
        "OR": [{"userId": user_id}, {"userId": None}],
    }
    if team_id is not None:
        entry["teamId"] = team_id
        expert["teamId"] = team_id
        pinned["teamId"] = team_id
    else:
        # A team that is gone does nothing any more.
        expert["Team"] = {"is": {"archivedAt": None}}
        entry["AND"] = [
            {"OR": [{"teamId": None}, {"Team": {"is": {"archivedAt": None}}}]}
        ]
        pinned["AND"] = [
            {"OR": [{"teamId": None}, {"Team": {"is": {"archivedAt": None}}}]}
        ]
    experts_entry: LibraryAgentWhereInput = {
        "organizationId": organization_id,
        "isDeleted": False,
        "ExpertWorkflows": {"some": {"Expert": {"is": expert}}},
    }
    return {"OR": [{"LibraryAgents": {"some": {"OR": [entry, experts_entry]}}}, pinned]}


def _runs_others(graph: AgentGraph) -> bool:
    return any(node.agentBlockId == _RUNS_ANOTHER for node in graph.Nodes or [])


async def _run_by(graphs: Sequence[AgentGraph]) -> dict[int, list[AgentGraph]]:
    """By position in *graphs*, the workflows each runs, at any depth, with their nodes.
    One that runs more than one read may load is left out."""
    if not graphs:
        return {}
    return await get_sub_graphs_of_each(graphs, include={"Nodes": True})
