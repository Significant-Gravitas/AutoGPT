"""
V2 External API - Library route helpers

Shared logic for the endpoints that start runs, the folder check every
route that names a folder makes, and the check a library delete makes.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Mapping, Optional

import prisma.types
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from starlette import status

from backend.api.features.library import db as library_db
from backend.api.features.library.model import LibraryFolder as InternalFolder
from backend.data.credit import get_credit_model
from backend.data.graph import missing_inputs, unknown_inputs
from backend.data.tenancy import get_user_team_ids, live_resource_permission_barrier
from backend.util.exceptions import NotAuthorizedError, NotFoundError

from ..tenancy import TenantContext, reaches


async def assert_can_pay(auth: TenantContext) -> None:
    """Refuse a run on a zero balance, as the internal run route does.

    Not the same guard as the paywall inside `add_graph_execution`, which asks
    whether the user has a subscription at all.
    """
    credit_model = await get_credit_model(auth.user_id, auth.organization_id)
    if await credit_model.get_credits(auth.user_id) <= 0:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Insufficient balance to execute the agent. "
            "Please top up your account.",
        )


def assert_inputs_match(
    input_schema: dict[str, Any], inputs: Mapping[str, Any], *, partial: bool = False
) -> None:
    """422 on an input the graph does not have, or a required one omitted or null:
    the executor runs either and finishes with no outputs and no error.

    `partial` allows omissions, for inputs a later request completes."""
    missing = [] if partial else missing_inputs(input_schema, inputs)
    errors = [
        {
            "type": "extra_forbidden",
            "loc": ["body", "inputs", name],
            "msg": "Unknown input",
        }
        for name in unknown_inputs(input_schema, inputs)
    ] + [
        {"type": "missing", "loc": ["body", "inputs", name], "msg": "Input required"}
        for name in missing
    ]
    if errors:
        raise RequestValidationError(errors)


async def folder_in_tenant(folder_id: str, auth: TenantContext) -> InternalFolder:
    """The folder, or 404 if the credentials cannot reach it (`folder_reach`):
    checked before reading or changing one, which then happens in the
    folder's own organization and team."""
    scope = await library_db.get_folder_scope(folder_id, auth.user_id)
    if scope is None or not (await folder_reach(auth))(*scope):
        raise NotFoundError(f"Folder #{folder_id} not found")
    return await library_db.get_folder(folder_id, auth.user_id, *scope)


def folder_reach_where(auth: TenantContext) -> prisma.types.LibraryFolderWhereInput:
    """Where `folder_reach` can find a folder, as a filter on the query that
    lists them: the credential's organization, which every folder carries one
    of. A listing then reads one organization's folders, not every folder its
    user has. The team is left to `folder_reach`, which judges each folder
    read."""
    return {"organizationId": auth.organization_id}


async def folder_reach(
    auth: TenantContext,
) -> Callable[[Optional[str], Optional[str]], bool]:
    """Whether the credential reaches a folder of its user's in this
    organization and team: by the shared rule (`reaches`), and for a key not
    pinned to a team, only at the organization's home or in a team its owner
    is active in, as the app shows the folders."""
    if auth.team_id_restriction is not None:
        return lambda organization_id, team_id: reaches(auth, organization_id, team_id)
    teams = set(await get_user_team_ids(auth.user_id, auth.organization_id))
    return lambda organization_id, team_id: reaches(
        auth, organization_id, team_id
    ) and (team_id is None or team_id in teams)


@asynccontextmanager
async def deleting_where_it_lives(
    user_id: str, organization_id: Optional[str], team_id: Optional[str]
) -> AsyncIterator[None]:
    """A library delete by the role the web app deletes with, where the item
    lives (`OrgAction.CREATE_RESOURCES`, `TeamAction.DELETE_AGENTS`), checked
    under that scope's locks and held until the delete is done, as the web
    app's library deletes hold them (`require_live_library_delete`): a
    membership change waits for it, and once the caller's place there is
    gone the delete is refused."""
    async with live_resource_permission_barrier(
        user_id,
        organization_id,
        team_id,
        OrgAction.CREATE_RESOURCES,
        TeamAction.DELETE_AGENTS,
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        yield
