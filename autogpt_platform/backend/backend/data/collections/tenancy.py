"""The organization a chat or a workflow run reads and writes pages and
collections in."""

from pydantic import BaseModel

from backend.data.db_accessors import orgs_db

from .model import CollectionError


class Tenancy(BaseModel):
    organization_id: str
    team_id: str | None = None


async def acting_tenancy(
    user_id: str, organization_id: str | None, team_id: str | None
) -> Tenancy:
    """The organization and team the chat or run carries while *user_id* is
    still an active member there, otherwise the user's own, as a run resolves
    them."""
    org, team = await orgs_db().resolve_member_tenancy(
        user_id, organization_id, team_id
    )
    if org is None:
        org, team = await orgs_db().get_user_default_team(user_id)
    if org is None:
        raise CollectionError("Your account has no organization yet; try again")
    return Tenancy(organization_id=org, team_id=team)
