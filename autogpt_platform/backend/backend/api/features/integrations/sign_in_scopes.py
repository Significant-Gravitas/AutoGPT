"""What a sign-in has to allow for our steps to run with it.

A person's own connection is widened when a run needs more. A team's or an
organization's isn't, so its sign-in asks at once for what the work that may use it
needs, or for everything our steps can use while none of it uses the service yet.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from prisma.enums import OwnerType
from prisma.types import ExpertWhereInput, LibraryAgentWhereInput
from pydantic import BaseModel, Field

from backend.api.features.library.shared_entries import usable_entries_where
from backend.blocks import get_block_definition, get_blocks
from backend.data import shared_credential_access as access
from backend.data.db import prisma
from backend.integrations.oauth import DEVICE_HANDLERS_BY_NAME, HANDLERS_BY_NAME
from backend.integrations.providers import provider_key
from backend.util.cache import cached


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
    needed = scopes_of_steps(await _blocks_used(user_id, organization_id, team_id))
    return [
        SignInScopes(
            provider=provider,
            scopes=sorted(_default_scopes(provider) | needed.get(provider, every)),
            needed=provider in needed,
        )
        for provider, every in sorted(scopes_of_every_step().items())
    ]


def scopes_of_steps(block_ids: Iterable[str]) -> dict[str, frozenset[str]]:
    """By service, every scope one of these steps needs of a sign-in there. A service
    is left out when none of them signs in to it, or needs a scope to."""
    found: defaultdict[str, set[str]] = defaultdict(set)
    for block_id in set(block_ids):
        block = get_block_definition(block_id)
        if block is None:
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
    return scopes_of_steps(
        block_id
        for block_id in get_blocks()
        if (block := get_block_definition(block_id)) and not block.disabled
    )


def _default_scopes(provider: str) -> frozenset[str]:
    handler = HANDLERS_BY_NAME.get(provider) or DEVICE_HANDLERS_BY_NAME.get(provider)
    return frozenset(handler.DEFAULT_SCOPES if handler else ())


async def _blocks_used(
    user_id: str, organization_id: str, team_id: str | None
) -> list[str]:
    """The blocks in the team's workflows that *user_id* may open, triggers of theirs
    included, and in those of its experts. For the organization, whose connection every
    team may use, in those of all its teams and its own."""
    entry: LibraryAgentWhereInput = {
        "organizationId": organization_id,
        "isDeleted": False,
        "isArchived": False,
        **usable_entries_where(user_id),
    }
    expert: ExpertWhereInput = {
        "ownerType": OwnerType.TEAM,
        "organizationId": organization_id,
        "isTemplate": False,
        "isArchived": False,
    }
    if team_id is not None:
        entry["teamId"] = team_id
        expert["teamId"] = team_id
    rows = await prisma.agentnode.group_by(
        by=["agentBlockId"],
        where={
            "AgentGraph": {
                "is": {
                    "LibraryAgents": {
                        "some": {
                            "OR": [
                                entry,
                                {
                                    "isDeleted": False,
                                    "ExpertWorkflows": {
                                        "some": {"Expert": {"is": expert}}
                                    },
                                },
                            ]
                        }
                    }
                }
            }
        },
    )
    return [row["agentBlockId"] for row in rows if "agentBlockId" in row]
