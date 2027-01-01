"""The connections an expert a team owns may use.

An `ExpertCredential` row grants it one, by id. The grant alone gives nothing:
every read here joins it to a live connection that the expert's team, or its
organization, owns. So a connection removed, or moved to another owner, is gone
from the expert at the next read, and a grant that names anybody's own
connection never gives it.

A turn's reads (`team_expert_actor`, `list_team_expert_connections`,
`get_team_expert_connection`) also ask, each time, whether the person who started
it is still in the team, and whether the expert is still at work there. How a
turn is kept to these connections is in `backend.integrations.expert_connections`.
"""

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from prisma import Prisma
from prisma.enums import CredentialOwnerType, OwnerType
from prisma.models import ChatSession, Expert, IntegrationCredential
from prisma.types import IntegrationCredentialWhereInput
from pydantic import BaseModel

from backend.data.db import prisma
from backend.data.expert_access import team_expert_at_work_where
from backend.data.shared_credentials import SharedCredential, to_shared_credential
from backend.integrations.credential_scope import TeamExpertActor
from backend.integrations.service_identity import provider_name
from backend.util.exceptions import ExpertNotFoundError

if TYPE_CHECKING:
    from backend.copilot.model import ChatSessionMetadata


# In English wherever the server runs.
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


class ConnectionPlace(BaseModel):
    """The team whose expert it is, and its organization."""

    organization_id: str
    team_id: str


async def is_team_expert(expert_id: str) -> bool | None:
    """Whether a team owns the expert, or None when there is no such expert.
    An expert's owner type never changes."""
    row = await prisma.expert.find_unique(where={"id": expert_id})
    return None if row is None else row.ownerType == OwnerType.TEAM


class ChatTeamExpert(BaseModel):
    """The team's expert a chat is with, or that it's with none."""

    expert_id: str | None
    # Set for a run of one of the expert's routines: the connections it may use.
    only_connections: list[str] | None = None


async def team_expert_of_chat(session_id: str) -> ChatTeamExpert | None:
    """Which team's expert the chat is with; None when there is no such chat.
    Says nothing about who may work with it. A chat's expert never changes.

    Raises:
        ExpertNotFoundError: the chat was with one, which is gone.
    """
    chat = await prisma.chatsession.find_unique(
        where={"id": session_id}, include={"Expert": True}
    )
    if chat is None:
        return None
    metadata = _metadata(chat)
    if chat.expertId is None and metadata.team_expert:
        raise ExpertNotFoundError(session_id)
    expert = chat.Expert
    teams = expert is not None and expert.ownerType == OwnerType.TEAM
    return ChatTeamExpert(
        expert_id=chat.expertId if teams else None,
        only_connections=metadata.run_connection_ids,
    )


def _metadata(chat: ChatSession) -> "ChatSessionMetadata":
    # Imported here: the chat's model imports this module.
    from backend.copilot.model import ChatSessionMetadata

    return ChatSessionMetadata.model_validate(chat.metadata or {})


async def team_expert_actor(user_id: str, expert_id: str) -> TeamExpertActor:
    """The team's expert that a turn *user_id* started acts as.

    Raises:
        ExpertNotFoundError: no team owns it, it's archived, or *user_id* isn't
            in its live team.
    """
    expert = await _expert_at_work(user_id, expert_id)
    place = _place(expert)
    return TeamExpertActor(
        expert_id=expert.id,
        organization_id=place.organization_id,
        team_id=place.team_id,
        user_id=user_id,
    )


async def list_team_expert_connections(
    user_id: str, expert_id: str
) -> list[SharedCredential]:
    """The connections the team's expert may use, for a turn *user_id* started,
    oldest first.

    Raises:
        ExpertNotFoundError: as `team_expert_actor`.
    """
    expert = await _expert_at_work(user_id, expert_id)
    rows = await granted_rows(_place(expert), _granted_ids(expert))
    return [shared for row in rows if (shared := to_shared_credential(row))]


async def team_expert_connection_ids(user_id: str, expert_id: str) -> list[str]:
    """Which connections it may use, without reading what is in them: whether one
    is still granted is asked far more often than for the connection itself.

    Raises:
        ExpertNotFoundError: as `team_expert_actor`.
    """
    expert = await _expert_at_work(user_id, expert_id)
    return [row.id for row in await granted_rows(_place(expert), _granted_ids(expert))]


async def get_team_expert_connection(
    user_id: str, expert_id: str, credential_id: str
) -> SharedCredential | None:
    """The one connection, if the team's expert may use it; None otherwise.

    Raises:
        ExpertNotFoundError: as `team_expert_actor`.
    """
    expert = await _expert_at_work(user_id, expert_id)
    if credential_id not in _granted_ids(expert):
        return None
    rows = await granted_rows(_place(expert), [credential_id])
    return to_shared_credential(rows[0]) if rows else None


async def granted_rows(
    place: ConnectionPlace, credential_ids: Iterable[str], client: Prisma | None = None
) -> list[IntegrationCredential]:
    """Which of *credential_ids* are live connections the team of *place*, or
    its organization, owns, oldest first."""
    ids = sorted(set(credential_ids))
    if not ids:
        return []
    owners: list[IntegrationCredentialWhereInput] = [
        {
            "ownerType": CredentialOwnerType.TEAM,
            "ownerId": place.team_id,
            "teamId": place.team_id,
        },
        {
            "ownerType": CredentialOwnerType.ORG,
            "ownerId": place.organization_id,
            "teamId": None,
        },
    ]
    return await (client or prisma).integrationcredential.find_many(
        where={
            "id": {"in": ids},
            "organizationId": place.organization_id,
            "status": "active",
            "OR": owners,
        },
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )


def connection_names(
    rows: list[IntegrationCredential], timezone: str
) -> dict[str, str]:
    """What to call each of them in a sentence, by id: its name and its service, and the
    day in *timezone* it was connected where two would be called the same."""
    names = {row.id: _called(row) for row in rows}
    # A sign-in without a title is called after its service, as another one may be.
    alike = {name for name, times in Counter(names.values()).items() if times > 1}
    return {
        row.id: _called(row, _day(row, timezone) if names[row.id] in alike else None)
        for row in rows
    }


def _called(row: IntegrationCredential, connected_on: str | None = None) -> str:
    # The name of one that an MCP server was signed in to says which it is.
    says = [] if row.provider == "mcp" else [provider_name(row.provider)]
    if connected_on is not None:
        says.append(f"connected on {connected_on}")
    return f"{row.displayName} ({', '.join(says)})" if says else row.displayName


def _day(row: IntegrationCredential, timezone: str) -> str:
    at = row.createdAt.astimezone(ZoneInfo(timezone))
    return f"{_MONTHS[at.month - 1]} {at.day}, {at.year}"


async def _expert_at_work(user_id: str, expert_id: str) -> Expert:
    row = await prisma.expert.find_first(
        where={"id": expert_id, **team_expert_at_work_where(user_id)},
        include={"Credentials": True, "Team": True},
    )
    # The team is checked to be the organization's: the two columns are written
    # together, and only a later migration's trigger holds them together.
    if row is None or row.Team is None or row.Team.orgId != row.organizationId:
        raise ExpertNotFoundError(expert_id)
    return row


def _place(expert: Expert) -> ConnectionPlace:
    if expert.organizationId is None or expert.teamId is None:
        raise ExpertNotFoundError(expert.id)
    return ConnectionPlace(organization_id=expert.organizationId, team_id=expert.teamId)


def _granted_ids(expert: Expert) -> set[str]:
    return {grant.credentialId for grant in expert.Credentials or []}
