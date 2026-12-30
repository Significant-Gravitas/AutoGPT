"""Trusted expert scope for workflows, credentials, and runs.

Every check here derives from ``session.expert_id`` — the persisted expert
attribution the executor loaded — never from a tool argument. A personal
AutoPilot session (``expert_id is None``) is the account owner acting and is
unrestricted; it may also name one of the owner's experts to manage that
expert's resources.
"""

import logging
from collections.abc import Iterable
from enum import Enum
from typing import Any, cast

from pydantic import BaseModel, Field

from backend.copilot.context import is_unattended_turn
from backend.copilot.model import ChatSession
from backend.data.db_accessors import experts_db, team_expert_chats_db
from backend.data.model import Credentials, CredentialsFieldInfo, CredentialsType
from backend.integrations.credential_scope import TeamExpertActor, acting_team_expert
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.providers import ProviderName
from backend.integrations.service_identity import credential_display_name

from .models import AgentSavedResponse, ErrorResponse, ToolResponseBase
from .utils import credentials_with_grants, find_matching_credential

logger = logging.getLogger(__name__)

WORKFLOW_NOT_INSTALLED = (
    "'{name}' is not installed on this expert. Experts can only run, edit, "
    "and schedule their installed workflows. Install it first with "
    "tool:install_expert_workflow, from the marketplace or the owner's library."
)
EXPERT_OWNER_DENIED = (
    "Experts can only manage their own workflows and integrations. Open "
    "personal AutoPilot to manage another expert."
)
EXPERT_REQUIRED = (
    "Name the expert with expert_id. Personal AutoPilot manages experts' "
    "resources on their behalf; tool:list_team shows their ids."
)


class ExpertWorkflowScope(BaseModel):
    """The workflows an expert may run, edit, and schedule."""

    expert_id: str
    library_agent_ids: list[str] = Field(default_factory=list)
    graph_ids: list[str] = Field(default_factory=list)
    entry_of_graph: dict[str, str] = Field(default_factory=dict)

    def allows_graph(self, graph_id: str) -> bool:
        return graph_id in self.graph_ids

    def allows_agent(
        self, *, library_agent_id: str | None, graph_id: str | None
    ) -> bool:
        return (library_agent_id in self.library_agent_ids) or (
            graph_id is not None and self.allows_graph(graph_id)
        )


class CredentialScopeSnapshot:
    """One consistent view of an account's credentials and expert grants."""

    def __init__(self, owned: list[Credentials], allowed_ids: set[str] | None) -> None:
        self.owned = owned
        self.allowed_ids = allowed_ids

    @property
    def available(self) -> list[Credentials]:
        if self.allowed_ids is None:
            return self.owned
        return [
            credential
            for credential in self.owned
            if is_system_credential(credential.id) or credential.id in self.allowed_ids
        ]


async def resolve_credential_scope(
    user_id: str, expert_id: str | None
) -> CredentialScopeSnapshot:
    """Load credentials and grants once for one card-building operation."""
    owned, allowed_ids = await credentials_with_grants(user_id, expert_id)
    return CredentialScopeSnapshot(owned=owned, allowed_ids=allowed_ids)


async def expert_workflow_scope(
    user_id: str, expert_id: str, *, organization_id: str | None = None
) -> ExpertWorkflowScope:
    """Installed workflows of *expert_id*. Fails closed to an empty scope."""
    if acting_team_expert() is not None:
        expert = await team_expert_chats_db().team_expert_with_workflows(
            user_id, expert_id
        )
    else:
        expert = await experts_db().get_expert(
            user_id, expert_id, organization_id=organization_id
        )
    if expert is None:
        return ExpertWorkflowScope(expert_id=expert_id)
    return ExpertWorkflowScope(
        expert_id=expert_id,
        library_agent_ids=[
            w.library_agent_id for w in expert.workflows if w.library_agent_id
        ],
        graph_ids=[w.graph_id for w in expert.workflows if w.graph_id],
        entry_of_graph={
            w.graph_id: w.library_agent_id
            for w in expert.workflows
            if w.graph_id and w.library_agent_id
        },
    )


async def session_workflow_scope(
    user_id: str, session: ChatSession
) -> ExpertWorkflowScope | None:
    """``None`` for personal AutoPilot: every workflow in the account."""
    if session.expert_id is None:
        return None
    return await expert_workflow_scope(
        user_id, session.expert_id, organization_id=session.organization_id
    )


TEAM_WORKFLOW_NOT_GIVEN = (
    "'{name}' is not one of the workflows this expert's team gave it, so it can't "
    "run it. Say so plainly. Someone who manages the team's experts can add it."
)


async def require_installed_workflow(
    user_id: str,
    session: ChatSession,
    *,
    graph_id: str | None = None,
    library_agent_id: str | None = None,
    name: str,
) -> ErrorResponse | None:
    """Refuse a workflow an expert session has not installed.

    Either identifier form satisfies the check, so callers that accept a
    library agent id or a graph id can pass the value as both.
    """
    scope = await session_workflow_scope(user_id, session)
    if scope is None or scope.allows_agent(
        library_agent_id=library_agent_id, graph_id=graph_id
    ):
        return None
    teams = acting_team_expert() is not None
    message = TEAM_WORKFLOW_NOT_GIVEN if teams else WORKFLOW_NOT_INSTALLED
    return ErrorResponse(
        message=message.format(name=name),
        error="workflow_not_installed",
        session_id=session.session_id,
    )


async def resolve_target_expert(
    user_id: str, session: ChatSession, requested_expert_id: str | None
) -> str | ErrorResponse:
    """Which expert a management tool call acts on.

    An expert session always acts on itself and may not name another expert.
    Personal AutoPilot must name one of the owner's active experts.
    """
    session_id = session.session_id
    if session.expert_id is not None:
        if requested_expert_id and requested_expert_id != session.expert_id:
            return ErrorResponse(
                message=EXPERT_OWNER_DENIED,
                error="access_denied",
                session_id=session_id,
            )
        requested_expert_id = session.expert_id
    if not requested_expert_id:
        return ErrorResponse(
            message=EXPERT_REQUIRED, error="expert_required", session_id=session_id
        )
    expert = await experts_db().get_expert(
        user_id,
        requested_expert_id,
        include_workflows=False,
        organization_id=session.organization_id,
    )
    if expert is None:
        return ErrorResponse(
            message=f"Expert '{requested_expert_id}' was not found on this account.",
            error="expert_not_found",
            session_id=session_id,
        )
    return expert.id


class RoutineOwner(BaseModel):
    """Whose standing work a routine call acts on.

    ``expert_id is None`` is not "unknown" — it is the account itself. Otto is
    the platform's default assistant rather than a row in ``Expert``, so its
    routines hang off the owner, and a personal AutoPilot session that names no
    expert is asking about its own.

    ``team`` is set for a team's expert, whose routines are its team's.
    """

    expert_id: str | None = None
    team: TeamExpertActor | None = None


async def resolve_routine_owner(
    user_id: str, session: ChatSession, requested_expert_id: str | None
) -> RoutineOwner | ErrorResponse:
    """``resolve_target_expert``'s rule, minus the requirement to name someone.

    An expert session still acts on itself and may not name another. Personal
    AutoPilot may name one of the owner's experts to manage its standing work,
    and naming nobody means the account's own — the one case where
    ``resolve_target_expert`` has to refuse and this does not.
    """
    if session.expert_id is not None:
        if requested_expert_id and requested_expert_id != session.expert_id:
            return ErrorResponse(
                message=EXPERT_OWNER_DENIED,
                error="access_denied",
                session_id=session.session_id,
            )
        requested_expert_id = session.expert_id
        team = acting_team_expert()
        if team is not None:
            return RoutineOwner(expert_id=team.expert_id, team=team)
    if not requested_expert_id:
        return RoutineOwner()
    expert = await experts_db().get_expert(
        user_id,
        requested_expert_id,
        include_workflows=False,
        organization_id=session.organization_id,
    )
    if expert is None:
        return ErrorResponse(
            message=f"Expert '{requested_expert_id}' was not found on this account.",
            error="expert_not_found",
            session_id=session.session_id,
        )
    return RoutineOwner(expert_id=expert.id)


async def settle_expert_grants(
    user_id: str, session: ChatSession, expert_id: str
) -> None:
    """Only the owner, typing in their own Otto chat, widens an expert's grants.

    The allow-list is seeded from the expert's workflows on first read, so
    settle it before any other install lands; otherwise the new workflow's
    credentials would be granted by an action the owner did not take.
    """
    if (
        session.expert_id is None
        and session.metadata.origin == "interactive"
        and not is_unattended_turn()
    ):
        return
    await experts_db().settle_credential_seed(user_id, expert_id)


async def install_saved_agent(
    user_id: str, session: ChatSession, result: ToolResponseBase
) -> ToolResponseBase:
    """An agent an expert just built becomes one of its installed workflows.

    Keeps the invariant that an expert only ever runs installed workflows
    without making it re-request its own creation. Failure is reported in
    the response message, never raised: the agent is already saved.
    """
    if session.expert_id is None or not isinstance(result, AgentSavedResponse):
        return result
    try:
        await settle_expert_grants(user_id, session, session.expert_id)
        await experts_db().install_workflow(
            user_id, session.expert_id, library_agent_id=result.library_agent_id
        )
    except Exception:
        logger.exception(
            f"Failed to install created agent {result.library_agent_id} "
            f"on expert {session.expert_id}"
        )
        return result.model_copy(
            update={
                "message": (
                    f"{result.message} The agent was saved but could not be "
                    "installed on this expert; run tool:install_expert_workflow "
                    f"with library_agent_id='{result.library_agent_id}'."
                )
            }
        )
    return result.model_copy(
        update={"message": f"{result.message} Installed on this expert."}
    )


def provider_slug(value: object) -> str:
    """The wire value of a provider, whether it arrives as the ``ProviderName``
    enum (whose ``str()`` is ``ProviderName.X``) or as a plain string."""
    return str(value.value) if isinstance(value, Enum) else str(value)


async def _ungranted_credentials(
    user_id: str,
    expert_id: str,
    providers: set[str],
    credential_scope: CredentialScopeSnapshot | None = None,
) -> list[Credentials]:
    """Account credentials for *providers* that *expert_id* cannot use yet."""
    try:
        scope = credential_scope or await resolve_credential_scope(user_id, expert_id)
    except Exception:
        logger.warning("Could not resolve ungranted credentials", exc_info=True)
        return []
    return [
        c
        for c in scope.owned
        if provider_slug(c.provider) in providers
        and c.id not in (scope.allowed_ids or set())
        and not is_system_credential(c.id)
    ]


async def annotate_expert_grants(
    user_id: str,
    expert_id: str | None,
    missing: dict[str, Any],
    credential_scope: CredentialScopeSnapshot | None = None,
) -> dict[str, Any]:
    """Tell the setup card which expert is asking and what it could be granted.

    Each missing credential gains an ``expert_grant`` entry so the card can
    offer "Grant access" for an account credential the expert lacks, and can
    grant a freshly connected one to the expert instead of leaving it
    account-only. Returns a new mapping; personal AutoPilot passes through.
    """
    if expert_id is None or not missing:
        return missing
    providers = {
        provider_slug(entry.get("provider", "")) for entry in missing.values()
    } - {""}
    candidates = await _ungranted_credentials(
        user_id, expert_id, providers, credential_scope
    )
    return {
        key: {
            **entry,
            "expert_grant": {
                "expert_id": expert_id,
                "credentials": [
                    {
                        "id": c.id,
                        "title": credential_display_name(c),
                        "type": str(c.type),
                    }
                    for c in candidates
                    if _satisfies_requirement(c, entry)
                ],
            },
        }
        for key, entry in missing.items()
    }


def _satisfies_requirement(credential: Credentials, entry: dict[str, Any]) -> bool:
    """The same provider/type/scope/host predicate a run applies when matching,
    so an offered grant is one the next run will accept."""
    provider = provider_slug(entry.get("provider", ""))
    types = entry.get("types") or ([entry["type"]] if entry.get("type") else [])
    if not provider or not types:
        return False
    scopes = entry.get("scopes") or None
    field_info = CredentialsFieldInfo[ProviderName, CredentialsType](
        credentials_provider=frozenset([cast(ProviderName, provider)]),
        credentials_types=frozenset(cast(CredentialsType, t) for t in types),
        credentials_scopes=frozenset(scopes) if scopes else None,
        discriminator=entry.get("discriminator"),
        discriminator_values=set(entry.get("discriminator_values") or []),
    )
    return find_matching_credential([credential], field_info) is not None


async def ungranted_credential_hint(
    user_id: str,
    expert_id: str | None,
    providers: set[str],
    requirements: Iterable[dict[str, Any]] | None = None,
    credential_scope: CredentialScopeSnapshot | None = None,
) -> str:
    """Point at credentials the account already has but the expert lacks.

    Appended to a missing-credentials message in expert chats so the user is
    asked to grant an existing integration instead of connecting a duplicate
    the expert still could not use. With *requirements* (the missing entries),
    only a credential one of them would accept is named: granting one of the
    wrong type or without the scopes would not let the next run through.
    """
    if expert_id is None or not providers:
        return ""
    candidates = await _ungranted_credentials(
        user_id, expert_id, providers, credential_scope
    )
    if requirements is not None:
        entries = list(requirements)
        candidates = [
            c
            for c in candidates
            if any(_satisfies_requirement(c, entry) for entry in entries)
        ]
    if not candidates:
        return ""
    lines = "\n".join(
        f"- {c.title or c.provider} ({c.provider}, credential_id={c.id})"
        for c in candidates
    )
    return (
        "\n\nThe account already has matching credentials that this expert has "
        f"not been granted:\n{lines}\nDo not ask the user to sign in again. Ask "
        "them to grant one with the Grant button on the setup card, on the "
        "expert's Integrations page, or from personal AutoPilot with "
        "tool:grant_expert_credential; tool:request_credential_grant parks the "
        "ask on Home under 'Needs you'."
    )
