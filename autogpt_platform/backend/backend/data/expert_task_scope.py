"""Which tasks a read for one workspace keeps. A task is in the organization
and team of its chat (``ChatSession.organizationId`` and ``teamId``), read
through the chat, never copied onto the task: a chat's tenancy can change.

The organization is matched exactly. Within it, a Home with no team in view
is the organization's: the chats of its own space, which have no team, and
those of the teams in view (every team the person is in, ``home_team_ids``).
A Home with a team in view keeps that team's chats only, as the chat API
reaches a chat from a team (``copilot.chats.sessions.get_owned_chat``), so
every task it shows can be acted on there."""

from prisma.types import ChatSessionWhereInput, ExpertTaskWhereInput
from pydantic import BaseModel


class TaskScope(BaseModel):
    """The organization a read keeps tasks of, and the teams in view there."""

    organization_id: str
    team_ids: list[str]
    org_space: bool = True
    """Whether the chats of the organization's own space (no team) are in
    view: only while no one team is."""


def chat_in_scope(scope: TaskScope) -> ChatSessionWhereInput:
    """The chats in *scope*, as a filter."""
    teams: list[ChatSessionWhereInput] = [{"teamId": {"in": list(scope.team_ids)}}]
    if scope.org_space:
        teams.append({"teamId": None})
    return {"organizationId": scope.organization_id, "OR": teams}


def task_in_scope(scope: TaskScope) -> ExpertTaskWhereInput:
    """The tasks whose chat is in *scope*, as a filter."""
    return {"Session": {"is": chat_in_scope(scope)}}


def scope_sql(chat: str, first_param: int) -> str:
    """The same rule in raw SQL for the chat aliased *chat*. It takes the
    three parameters ``scope_params`` gives, from *first_param* on, and keeps
    every chat when the organization is NULL (a read with no scope)."""
    org = f"${first_param}::text"
    teams = f"${first_param + 1}::text[]"
    space = f"${first_param + 2}::boolean"
    return (
        f'({org} IS NULL OR ({chat}."organizationId" = {org}'
        f' AND ({chat}."teamId" = ANY({teams})'
        f' OR ({space} AND {chat}."teamId" IS NULL))))'
    )


def scope_params(scope: TaskScope | None) -> tuple[str | None, list[str], bool]:
    """The organization, the teams in view and whether its own space is, as
    ``scope_sql`` takes them."""
    if scope is None:
        return None, [], True
    return scope.organization_id, list(scope.team_ids), scope.org_space
