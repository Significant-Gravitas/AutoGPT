"""What a held call's ids point at: ``folder_id="f-111"`` becomes “Q3 reports”,
linked to its page, resolved once when the call is held and frozen into the card."""

import asyncio
import logging
from datetime import datetime
from typing import Any, Awaitable, Callable, Literal
from urllib.parse import quote, urlencode

from pydantic import BaseModel, field_serializer

from backend.api.features.experts.models import Expert, ExpertRoutine, ExpertTemplate
from backend.api.features.experts.team_expert_models import TeamExpertRoutine
from backend.api.features.library.model import LibraryAgent, LibraryFolder
from backend.copilot.context import get_workspace_manager
from backend.copilot.model import ChatSession, get_chat_session_metadata
from backend.copilot.tasks.cadence import cron_words
from backend.data.db_accessors import (
    experts_db,
    library_db,
    store_db,
    team_expert_connections_db,
    team_expert_routines_db,
)
from backend.data.redis_client import get_redis_async
from backend.executor.scheduler_models import GraphExecutionJobInfo
from backend.integrations.credential_scope import TeamExpertActor, acting_team_expert
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import (
    TeamExpertConnections,
    team_expert_actor,
)
from backend.integrations.service_identity import credential_display_name
from backend.util.clients import get_scheduler_client

logger = logging.getLogger(__name__)

Entity = Literal[
    "library_folder",
    "library_agent",
    "graph",
    "agent_or_graph",
    "preset",
    "schedule",
    "chat_session",
    "expert",
    "expert_or_name",
    "expert_workflow",
    "credential",
    "routine",
    "store_listing",
    "workspace_file",
    "team_change",
    "soul_change",
]

LOOKUP_SECONDS = 1.0
CARD_SECONDS = 2.0
# Ids of a list resolved for the card; the rest read "+N more".
MAX_LISTED = 5
_MAX_SUMMARY_CHARS = 140
_MAX_DESCRIPTION_CHARS = 240


class Fact(BaseModel):
    """One short fact; with ``cron`` or ``at`` the card words it for the viewer."""

    text: str
    cron: str | None = None
    # Shown as the label and the time relative to now, e.g. "Last active 5 minutes ago".
    label: str | None = None
    at: datetime | None = None

    # Stored in a JSON payload, so the card always parses one ISO form.
    @field_serializer("at")
    def _iso(self, at: datetime | None) -> str | None:
        return at.isoformat() if at else None


class Reference(BaseModel):
    key: str
    entity: Entity
    id: str
    # None: unresolved, and the card shows the raw id. href is None then too.
    name: str | None = None
    href: str | None = None
    # The hover card: what family the thing is, its own prose, short facts.
    kind: str | None = None
    description: str | None = None
    meta: list[Fact] = []
    avatar_url: str | None = None
    avatar_color: str | None = None
    skills: list[str] = []
    # The card's facts as one line, for surfaces with room for no more.
    summary: str | None = None


async def resolve_references(
    tool_name: str, args: dict[str, Any], user_id: str, session: ChatSession
) -> list[Reference]:
    """Every id the call carries, named where its owner can see it; never raises."""
    wanted = wanted_references(tool_name, args)
    if not wanted:
        return []
    call = _Call(user_id=user_id, session=session, args=args)
    try:
        return list(
            await asyncio.wait_for(
                asyncio.gather(*(_resolve(ref, call) for ref in wanted)),
                CARD_SECONDS,
            )
        )
    except asyncio.TimeoutError:
        logger.warning(f"Gate card references for {tool_name} timed out")
        return wanted


def wanted_references(tool_name: str, args: dict[str, Any]) -> list[Reference]:
    """The ids whose schema names the entity; ``"entity": None`` is not ours."""
    refs: list[Reference] = []
    for key, entity in declared_entities(tool_name).items():
        if entity is None:
            continue
        refs.extend(
            Reference(key=key, entity=entity, id=id)
            for id in listed_ids(args.get(key))[:MAX_LISTED]
        )
    return refs


def declared_entities(tool_name: str) -> dict[str, Entity | None]:
    """Each argument whose schema says what platform thing its id names."""
    from backend.copilot.tools import get_tool  # the tools package imports the gate

    tool = get_tool(tool_name)
    props = (tool.parameters.get("properties") or {}) if tool else {}
    return {key: spec["entity"] for key, spec in props.items() if "entity" in spec}


def listed_ids(value: Any) -> list[str]:
    """The ids an argument holds, blanks and non-strings dropped."""
    values = value if isinstance(value, list) else [value]
    return [v.strip() for v in values if isinstance(v, str) and v.strip()]


class _Call(BaseModel):
    user_id: str
    session: ChatSession
    args: dict[str, Any]


class _Found(BaseModel):
    kind: str
    name: str
    href: str | None = None
    description: str | None = None
    meta: list[str | Fact | None] = []
    avatar_url: str | None = None
    avatar_color: str | None = None
    skills: list[str] = []


async def _resolve(ref: Reference, call: _Call) -> Reference:
    try:
        found = await asyncio.wait_for(
            _RESOLVERS[ref.entity](ref.id, call), LOOKUP_SECONDS
        )
    except asyncio.TimeoutError:
        logger.warning(f"Gate reference {ref.entity} lookup timed out")
        return ref
    except Exception as e:
        # Not found or not owned raise here as often as a real failure does.
        logger.debug("Gate reference %s unresolved: %s", ref.entity, e)
        return ref
    if found is None or not found.name.strip():
        return ref
    facts = [fact for m in found.meta if (fact := _fact(m))]
    # A role and an area can be the same word; say it once.
    meta = [f for i, f in enumerate(facts) if f.text not in {g.text for g in facts[:i]}]
    description = _clip(found.description, _MAX_DESCRIPTION_CHARS)
    return ref.model_copy(
        update={
            "name": " ".join(found.name.split()),
            "href": found.href,
            "kind": found.kind,
            "description": description,
            "meta": meta,
            "avatar_url": found.avatar_url,
            "avatar_color": found.avatar_color or None,
            "skills": found.skills,
            "summary": _one_line(" · ".join(fact.text for fact in meta))
            or _one_line(description),
        }
    )


async def _library_folder(folder_id: str, call: _Call) -> _Found | None:
    folder = await _users_folder(folder_id, call)
    if folder is None:
        return None
    parent = await _parent_folder(folder.parent_id, call) if folder.parent_id else None
    return _Found(
        kind="Library folder",
        name=folder.name,
        href=f"/library?{urlencode({'folder': folder.id})}",
        meta=[
            _count(folder.agent_count, "workflow"),
            _count(folder.subfolder_count, "subfolder"),
            f"In {parent.name}" if parent else None,
        ],
    )


async def _library_agent(agent_id: str, call: _Call) -> _Found | None:
    agent = await library_db().get_library_agent(agent_id, call.user_id)
    return _agent(agent)


async def _graph(graph_id: str, call: _Call) -> _Found | None:
    agent = await library_db().get_library_agent_by_graph_id(call.user_id, graph_id)
    return _agent(agent) if agent else None


async def _agent_or_graph(agent_id: str, call: _Call) -> _Found | None:
    return await _graph(agent_id, call) or await _library_agent(agent_id, call)


async def _preset(preset_id: str, call: _Call) -> _Found | None:
    preset = await library_db().get_preset(call.user_id, preset_id)
    if preset is None:
        return None
    agent = await library_db().get_library_agent_by_graph_id(
        call.user_id, preset.graph_id
    )
    # A preset with a webhook lists under Triggers, the rest under Templates.
    kind, tab, item = (
        ("Trigger", "triggers", f"preset:{preset_id}")
        if preset.webhook_id
        else ("Template", "templates", preset_id)
    )
    return _Found(
        kind=kind,
        name=preset.name,
        href=_agent_href(agent.id, activeTab=tab, activeItem=item) if agent else None,
        description=preset.description,
        meta=[
            f"Workflow: {agent.name}" if agent else None,
            None if preset.is_active else "Inactive",
        ],
    )


async def _schedule(schedule_id: str, call: _Call) -> _Found | None:
    # No by-id read exists; include_paused, as the tools list them.
    jobs = await get_scheduler_client().get_execution_schedules(
        user_id=call.user_id, include_paused=True
    )
    job = next((j for j in jobs if j.id == schedule_id), None)
    if job is None:
        return None
    # include_paused lists schedules with no next run.
    when = datetime.fromisoformat(job.next_run_time) if job.next_run_time else None
    href, agent = "/library/followups", None
    if isinstance(job, GraphExecutionJobInfo):
        agent = await library_db().get_library_agent_by_graph_id(
            call.user_id, job.graph_id
        )
        if agent is not None:
            href = _agent_href(agent.id, activeTab="scheduled", activeItem=schedule_id)
    return _Found(
        kind="Schedule",
        name=job.name,
        href=href,
        meta=[
            _cron(job.cron) if job.cron else "Runs once",
            _when("Next run", when) if when else "Paused",
            f"Workflow: {agent.name}" if agent else None,
        ],
    )


async def _chat_session(session_id: str, call: _Call) -> _Found | None:
    meta = await get_chat_session_metadata(session_id, call.user_id)
    if meta is None:
        return None
    return _Found(
        kind="Chat",
        name=meta.title or "Untitled chat",
        href=f"/copilot?{urlencode({'sessionId': session_id})}",
        meta=[
            _when("Started", meta.started_at),
            _when("Last active", meta.updated_at),
        ],
    )


async def _expert(expert_id: str, call: _Call) -> _Found | None:
    expert = await experts_db().get_expert(
        call.user_id,
        expert_id,
        include_workflows=False,
        organization_id=call.session.organization_id,
    )
    return _teammate(expert) if expert else None


async def _expert_or_name(reference: str, call: _Call) -> _Found | None:
    # Lazy: the tools package imports the gate.
    from backend.copilot.tools.expert_delegation import resolve_target_expert

    expert = await resolve_target_expert(call.user_id, reference, call.session)
    return _teammate(expert) if expert else None


async def _expert_workflow(workflow_id: str, call: _Call) -> _Found | None:
    label = await experts_db().get_workflow_label(call.user_id, workflow_id)
    if label is None or label.name is None:
        return None
    return _Found(
        kind="Expert workflow", name=label.name, href=_team_href(label.expert_id)
    )


async def _credential(credential_id: str, call: _Call) -> _Found | None:
    actor = await team_expert_actor(
        call.user_id,
        call.session.expert_id,
        only=call.session.metadata.run_connection_ids,
    )
    if actor is not None:
        return await _team_connection(TeamExpertConnections(actor), credential_id)
    creds = await IntegrationCredentialsManager().store.get_creds_by_id(
        call.user_id, credential_id
    )
    if creds is None:
        return None
    return _Found(
        kind="Credential",
        name=creds.title or str(creds.provider),
        href="/settings/integrations",
        meta=[str(creds.provider), creds.type.replace("_", " ")],
    )


async def _team_connection(
    connections: TeamExpertConnections, credential_id: str
) -> _Found | None:
    """The team's or the organization's, said as theirs: whoever approves the
    call isn't lending an account of their own."""
    shared = await connections.granted(credential_id)
    if shared is None:
        return None
    creds = shared.credentials
    owner = "Team" if shared.team_id else "Organization"
    return _Found(
        kind=f"{owner} connection",
        name=creds.title or str(creds.provider),
        meta=[str(creds.provider), creds.type.replace("_", " ")],
    )


async def _routine(routine_id: str, call: _Call) -> _Found | None:
    # get_routine is unscoped, so the owner's own listing is the lookup.
    if (team := acting_team_expert()) is not None:
        listed = await team_expert_routines_db().list_team_routines(
            team.user_id, team.organization_id, team.team_id, team.expert_id
        )
        theirs = next((r for r in listed.routines if r.id == routine_id), None)
        if theirs is None:
            return None
        found = _routine_found(theirs)
        found.meta.append(await _may_use(team, theirs.connection_ids or []))
        return found
    expert_id = call.args.get("expert_id") or call.session.expert_id
    routines = await experts_db().list_routines(
        call.user_id, expert_id, organization_id=call.session.organization_id
    )
    routine = next((r for r in routines if r.id == routine_id), None)
    if routine is None:
        return None
    href = _team_href(routine.expert_id) if routine.expert_id else None
    return _routine_found(routine, href=href)


async def _may_use(team: TeamExpertActor, connection_ids: list[str]) -> str:
    """Which connected accounts its runs may use, unless the call says others."""
    shared = await team_expert_connections_db().list_team_expert_connections(
        team.user_id, team.expert_id
    )
    names = [
        credential_display_name(s.credentials)
        for s in shared
        if s.credentials.id in connection_ids
    ]
    return f"May use {', '.join(names)}" if names else "May use no connected account"


def _routine_found(
    routine: ExpertRoutine | TeamExpertRoutine, *, href: str | None = None
) -> _Found:
    # A person's own is in their time zone. A team's is in that of whoever set it.
    zone = routine.timezone if isinstance(routine, TeamExpertRoutine) else None
    return _Found(
        kind="Routine",
        name=routine.title,
        href=href,
        description=routine.prompt,
        meta=[
            *(_cron(cron) for cron in routine.crons),
            _when("Runs", routine.run_at) if routine.run_at else None,
            None if routine.enabled else "Paused",
            f"Time zone: {zone}" if zone else None,
        ],
    )


async def _store_listing(version_id: str, call: _Call) -> _Found | None:
    agent = await store_db().get_store_agent_by_version_id(version_id)
    return _Found(
        kind="Marketplace workflow",
        name=agent.agent_name,
        href=f"/marketplace/agent/{quote(agent.creator, safe='')}/"
        f"{quote(agent.slug, safe='')}",
        description=agent.sub_heading or agent.description,
        meta=[
            f"By {agent.creator}",
            _count(agent.runs, "run"),
            f"{agent.rating:.1f} ★" if agent.rating else None,
        ],
    )


async def _workspace_file(file_id: str, call: _Call) -> _Found | None:
    manager = await get_workspace_manager(call.user_id, call.session.session_id)
    file = await manager.get_file_info(file_id)
    if file is None:
        return None
    query = f"?{urlencode({'folder': file.folder_id})}" if file.folder_id else ""
    folder = file.path.rsplit("/", 1)[0].lstrip("/")
    return _Found(
        kind="Workspace file",
        name=file.name,
        href=f"/artifacts{query}",
        meta=[
            file.mime_type,
            _size(file.size_bytes),
            _when("Modified", file.updated_at),
            f"In {folder}" if folder else None,
        ],
    )


async def _team_change(confirmation_id: str, call: _Call) -> _Found | None:
    # Read without load_bound_proposal, which deletes a proposal it rejects.
    from backend.copilot.tools.expert_proposal import ExpertChangeProposal, proposal_key

    raw = await (await get_redis_async()).get(proposal_key(confirmation_id))
    if raw is None:
        return None
    proposal = ExpertChangeProposal.model_validate_json(raw)
    if not _bound(proposal.user_id, proposal.session_id, call):
        return None
    preview = proposal.preview
    # A hire's skills and area live on its template, as the marketplace card shows them.
    template = (
        await _template(preview.template_id, call.user_id)
        if preview.template_id
        else None
    )
    # Confirming a hire's hand-off id also starts a task, so a held confirm
    # names it: otherwise its card reads like the plain hire.
    task = proposal.handoff if proposal.hand_off else None
    return _Found(
        kind=(
            f"{_TEAM_CHANGE_KINDS[preview.kind]} with a first task"
            if task
            else _TEAM_CHANGE_KINDS[preview.kind]
        ),
        name=f"{preview.name} to take on {task.title}" if task else preview.name,
        href=_team_href(proposal.expert_id) if proposal.expert_id else None,
        description=preview.tagline or preview.about,
        meta=[preview.job_title or preview.role, _area(template) if template else None],
        avatar_url=preview.avatar_url,
        avatar_color=preview.color,
        skills=[skill.title for skill in template.bundled_skills] if template else [],
    )


async def _soul_change(confirmation_id: str, call: _Call) -> _Found | None:
    from backend.copilot.tools.soul_proposal import SoulEditProposal, proposal_key

    raw = await (await get_redis_async()).get(proposal_key(confirmation_id))
    if raw is None:
        return None
    proposal = SoulEditProposal.model_validate_json(raw)
    if not _bound(proposal.user_id, proposal.session_id, call):
        return None
    found = await _expert(proposal.expert_id, call)
    return found.model_copy(update={"kind": "Expert update"}) if found else None


_TEAM_CHANGE_KINDS = {
    "hire": "New hire",
    "raise": "New expert",
    "update": "Expert update",
}

_RESOLVERS: dict[Entity, Callable[[str, _Call], Awaitable[_Found | None]]] = {
    "library_folder": _library_folder,
    "library_agent": _library_agent,
    "graph": _graph,
    "agent_or_graph": _agent_or_graph,
    "preset": _preset,
    "schedule": _schedule,
    "chat_session": _chat_session,
    "expert": _expert,
    "expert_or_name": _expert_or_name,
    "expert_workflow": _expert_workflow,
    "credential": _credential,
    "routine": _routine,
    "store_listing": _store_listing,
    "workspace_file": _workspace_file,
    "team_change": _team_change,
    "soul_change": _soul_change,
}


def _bound(user_id: str, session_id: str, call: _Call) -> bool:
    return user_id == call.user_id and session_id == call.session.session_id


def _agent_href(library_agent_id: str, **params: str) -> str:
    href = f"/library/agents/{quote(library_agent_id, safe='')}"
    return f"{href}?{urlencode(params)}" if params else href


def _team_href(expert_id: str) -> str:
    return f"/team/{quote(expert_id, safe='')}"


async def _parent_folder(parent_id: str, call: _Call) -> LibraryFolder | None:
    try:
        return await _users_folder(parent_id, call)
    except Exception:
        # The folder itself resolved; a missing parent only drops the line.
        return None


async def _users_folder(folder_id: str, call: _Call) -> LibraryFolder | None:
    """The caller's own folder, read in the org and team it lives in: the
    folder a held call names can be in any of their workspaces."""
    scope = await library_db().get_folder_scope(folder_id, call.user_id)
    if scope is None:
        return None
    organization_id, team_id = scope
    return await library_db().get_folder(
        folder_id,
        call.user_id,
        organization_id=organization_id,
        team_id_restriction=team_id,
    )


def _agent(agent: LibraryAgent) -> _Found:
    return _Found(
        kind="Workflow",
        name=agent.name,
        href=_agent_href(agent.id),
        description=agent.description,
        meta=[
            f"Version {agent.graph_version}",
            f"In {agent.folder_name}" if agent.folder_name else None,
            _when("Last run", agent.last_run_at) if agent.last_run_at else "Never run",
        ],
    )


def _teammate(expert: Expert) -> _Found:
    return _Found(
        kind="Expert",
        name=expert.name,
        href=_team_href(expert.id),
        description=expert.tagline or expert.bio,
        meta=[
            expert.job_title or expert.role,
            "Archived" if expert.is_archived else None,
        ],
        avatar_url=expert.avatar_url,
        avatar_color=expert.color,
    )


async def _template(template_id: str, user_id: str) -> ExpertTemplate | None:
    template = await experts_db().get_template(template_id, user_id)
    if template is None:
        return None
    [card] = await experts_db().with_bundled_skills([template], user_id)
    return card


def _area(template: ExpertTemplate) -> str | None:
    return template.categories[0] if template.categories else None


def _fact(item: str | Fact | None) -> Fact | None:
    if isinstance(item, Fact):
        return item
    line = _one_line(item)
    return Fact(text=line) if line else None


def _cron(cron: str) -> Fact:
    # The card words the cron itself; this text is what a line with no room
    # for that reads, and never the cron.
    return Fact(text=f"Runs {cron_words(cron) or 'on a schedule'}", cron=cron)


def _when(label: str, at: datetime) -> Fact:
    return Fact(text=f"{label} {at:%Y-%m-%d}", label=label, at=at)


def _one_line(text: str | None) -> str | None:
    return _clip(text, _MAX_SUMMARY_CHARS)


def _clip(text: str | None, limit: int) -> str | None:
    line = " ".join((text or "").split())
    if len(line) > limit:
        return line[: limit - 1] + "…"
    return line or None


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
