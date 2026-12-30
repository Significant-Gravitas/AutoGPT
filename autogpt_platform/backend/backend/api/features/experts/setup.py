"""What stands between a hired expert and its scheduled work.

A workflow "needs setup" when its roster cadence could not become a schedule
at install time — the graph needs a credential the expert cannot reach, or an
input value only the user can give. This names that gap per workflow so the
Team page can offer the one fix that clears it: connect a service, allow the
expert to use one the user already has, or fill the workflow's inputs in.
"""

import logging
from enum import Enum

import prisma.models
import prisma.types

from backend.api.features.experts.credentials import (
    _user_credentials,
    expert_allowed_credential_ids,
    filter_credentials_for_expert,
)
from backend.api.features.experts.experts_db import LIVE_WORKFLOWS
from backend.api.features.experts.models import ExpertSetupItem
from backend.api.features.experts.scheduling import unsatisfied_required_inputs
from backend.api.features.orgs.db import get_user_default_team
from backend.data.expert_access import owned_rows_where
from backend.data.model import Credentials
from backend.data.tenancy import has_live_resource_access
from backend.util.exceptions import SubGraphsTooLargeError

logger = logging.getLogger(__name__)

_INCLUDE: prisma.types.ExpertInclude = {
    "Workflows": {
        "where": LIVE_WORKFLOWS,
        "include": {
            "LibraryAgent": {"include": {"AgentGraph": True}},
            "StoreListingVersion": True,
        },
    }
}


async def list_setup_items(
    user_id: str, *, organization_id: str | None = None
) -> list[ExpertSetupItem]:
    if organization_id is None:
        organization_id, _ = await get_user_default_team(user_id)
    if organization_id is None or not await has_live_resource_access(
        user_id, organization_id, None, "view"
    ):
        return []
    experts = await prisma.models.Expert.prisma().find_many(
        where={
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
            "organizationId": organization_id,
        },
        include=_INCLUDE,
        order={"createdAt": "asc"},
    )
    pending = [
        (expert, workflow)
        for expert in experts
        for workflow in expert.Workflows or []
        if workflow.scheduleCron and workflow.scheduleId is None
    ]
    if not pending:
        return []

    credentials = await _user_credentials(user_id, organization_id=organization_id)
    reachable_by_expert: dict[str, list[Credentials]] = {}
    items: list[ExpertSetupItem] = []
    for expert, workflow in pending:
        if expert.id not in reachable_by_expert:
            allowed = set(await expert_allowed_credential_ids(user_id, expert.id))
            reachable_by_expert[expert.id] = filter_credentials_for_expert(
                credentials, allowed
            )
        items.extend(
            await _workflow_items(
                user_id,
                organization_id,
                expert,
                workflow,
                credentials,
                reachable_by_expert[expert.id],
            )
        )
    return items


async def _workflow_items(
    user_id: str,
    organization_id: str,
    expert: prisma.models.Expert,
    workflow: prisma.models.ExpertWorkflow,
    credentials: list[Credentials],
    reachable: list[Credentials],
) -> list[ExpertSetupItem]:
    # Imported here: the matcher lives beside the executor, which imports this
    # package at module load.
    from backend.copilot.tools.utils import find_matching_credential
    from backend.data.graph import get_graph

    def item(**overrides) -> ExpertSetupItem:
        return ExpertSetupItem(
            expert_id=expert.id,
            expert_name=expert.name,
            expert_avatar_url=expert.avatarUrl,
            workflow_id=workflow.id,
            workflow_name=_workflow_name(workflow),
            library_agent_id=workflow.libraryAgentId,
            **overrides,
        )

    library_agent = workflow.LibraryAgent
    if library_agent is None:
        return [item(providers=[], resolution="workflow")]
    try:
        # Read where the hire installed it: a library read outside the
        # expert's organization doesn't find a marketplace workflow's graph.
        graph = await get_graph(
            library_agent.agentGraphId,
            library_agent.agentGraphVersion,
            user_id,
            include_subgraphs=True,
            organization_id=organization_id,
        )
    except SubGraphsTooLargeError:
        # Reported where the bound was hit; a stack trace on every read of a
        # workflow that will keep being too large says nothing new.
        graph = None
    except Exception:
        logger.warning(
            f"Could not load graph for workflow #{workflow.id} on expert "
            f"#{expert.id}; reporting it as needing its schedule",
            exc_info=True,
        )
        graph = None
    if graph is None:
        return [item(providers=[], resolution="workflow")]

    items: list[ExpertSetupItem] = []
    for field_info, _, is_required in graph.regular_credentials_inputs.values():
        # An optional credential never blocks a schedule: the scheduler skips
        # the node instead.
        if not is_required:
            continue
        if find_matching_credential(reachable, field_info):
            continue
        candidate = find_matching_credential(credentials, field_info)
        items.append(
            item(
                providers=sorted(_provider_slug(p) for p in field_info.provider),
                resolution="allow" if candidate else "connect",
                credential_id=candidate.id if candidate else None,
            )
        )
    if missing_inputs := unsatisfied_required_inputs(graph):
        items.append(
            item(providers=[], resolution="inputs", missing_inputs=missing_inputs)
        )
    # Nothing is missing yet the schedule is not there: whatever failed was
    # neither a credential nor an input, so hand the user the workflow itself.
    return items or [item(providers=[], resolution="workflow")]


def _workflow_name(workflow: prisma.models.ExpertWorkflow) -> str | None:
    listing = workflow.StoreListingVersion
    if listing is not None:
        return listing.name
    library_agent = workflow.LibraryAgent
    if library_agent is None:
        return None
    graph = library_agent.AgentGraph
    return library_agent.name or (graph.name if graph else None)


def _provider_slug(provider: object) -> str:
    return provider.value if isinstance(provider, Enum) else str(provider)
