"""What each read and write of a hired expert answers for one person, against a
real database: their own expert, archived or not, someone else's, a template,
one whose visibility isn't PRIVATE, one in an organization they have left, and
an id that names nothing.

A person's expert is never TEAM or ORG in the app, so those rows are written here
directly. Most calls refuse them. The few that match a row by its owner alone are
listed as reaching them.

An expert a team owns is another matter: these calls all serve a person's own, so
each answers it as it does someone else's, whoever asks. Its own calls are in
`team_experts`, tested end to end in `api/request_path/team_experts_test.py`.
"""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import prisma.enums
import prisma.models
import pytest
import pytest_asyncio
from fastapi import HTTPException
from pydantic import BaseModel

from backend.api.features.chat.removed_chat import chat_removed_error
from backend.api.features.experts import (
    credentials,
    experts_db,
    raise_attachments,
    reset,
    routines,
    scheduling,
    setup,
    spend_approval,
)
from backend.api.features.experts.models import ExpertSoulUpdate
from backend.api.features.orgs import db as orgs_db
from backend.copilot.model import ChatSessionInfo
from backend.copilot.scheduled_chats.forget import owned_routines
from backend.data import expert_attribution
from backend.data.db import prisma as db_client
from backend.data.execution import create_graph_execution
from backend.data.expert_access import (
    ExpertAccess,
    expert_access,
    team_expert_standing,
    team_experts_where,
)
from backend.data.skill_scope import resolve_skill_registry_scope
from backend.data.user import get_or_create_user
from backend.data.workspace_scope import resolve_expert_workspace_scope

pytestmark = pytest.mark.asyncio(loop_scope="session")

KINDS = ("live", "archived", "foreign", "template", "team", "org", "left", "absent")
# Who asks for an expert a private team owns, in an organization of someone
# else's that all but the outsider are in.
TEAM_STANDINGS = (
    "team admin",
    "team member",
    "organization admin",
    "organization admin in the team",
    "outsider",
)
FOUND = "found"
NOTHING = "nothing"
NOT_FOUND = "ExpertNotFoundError"
NO_TENANCY = "ExpertPrivateTenancyNotFoundError"


class Scene(BaseModel):
    """One expert of one kind, with a workflow and a routine, and the person
    who asks for it."""

    user_id: str
    expert_id: str
    organization_id: str
    team_id: str
    graph_id: str
    library_agent_id: str
    workflow_id: str
    routine_id: str


class Case(BaseModel):
    """What *call* answers for each kind: found for those in *found*, *refused*
    for the rest, apart from *otherwise*. *writes* is whether an answer of found
    changes the expert's row; any other answer must leave it alone."""

    name: str
    call: Callable[[Scene], Awaitable[object]]
    found: set[str]
    refused: str
    otherwise: dict[str, str] = {}
    writes: bool = False


SOUL = ExpertSoulUpdate(
    name="Renamed", identity="Rewritten", voice_preferences="", boundaries=""
)


async def _in_roster(s: Scene) -> bool:
    roster = await experts_db.list_experts(s.user_id, organization_id=s.organization_id)
    return s.expert_id in {expert.id for expert in roster}


async def _in_identities(s: Scene) -> bool:
    identities = await experts_db.list_expert_identities(
        s.user_id, organization_id=s.organization_id
    )
    return s.expert_id in {identity.id for identity in identities}


async def _set_up(s: Scene) -> bool:
    return await experts_db.expert_setup_status(s.user_id, s.expert_id) == "failed"


async def _reads_workspace(s: Scene) -> bool:
    scope = await resolve_expert_workspace_scope(s.user_id, s.expert_id)
    return scope.owns_skills_folder


async def _named_in_removed_chat(s: Scene) -> bool:
    error = await chat_removed_error(
        ChatSessionInfo(
            session_id="chat",
            user_id=s.user_id,
            expert_id=s.expert_id,
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
    )
    assert isinstance(error, HTTPException) and isinstance(error.detail, dict)
    return error.detail["expert_name"] is not None


async def _needs_setup(s: Scene) -> bool:
    items = await setup.list_setup_items(s.user_id, organization_id=s.organization_id)
    return s.expert_id in {item.expert_id for item in items}


async def _named_in_spend_approval(s: Scene) -> bool:
    needed = await spend_approval.spend_approval_required(s.user_id, s.expert_id)
    assert needed is not None
    return needed.expert_name != "Your expert"


async def _run_starts(s: Scene) -> object:
    return await create_graph_execution(
        graph_id=s.graph_id,
        graph_version=1,
        starting_nodes_input=[],
        inputs={},
        user_id=s.user_id,
        expert_id=s.expert_id,
        organization_id=s.organization_id,
        team_id=s.team_id,
    )


async def _attributed(s: Scene) -> object:
    return await experts_db.resolve_attributable_expert(s.user_id, s.expert_id)


async def _attributed_and_locked(s: Scene) -> object:
    async with db_client.tx() as tx:
        return await expert_attribution.resolve_attributable_expert(
            tx, s.user_id, s.expert_id, lock_for_update=True
        )


async def _streak_routine(s: Scene) -> object:
    return await prisma.models.ExpertRoutine.prisma().find_first(
        where={"id": s.routine_id, **owned_routines(s.user_id)}
    )


async def _made_routine(s: Scene) -> object:
    # The resend of a creation, which answers with the routine already there.
    return await routines.create_routine(
        s.user_id, s.expert_id, title="Morning", prompt="x", routine_id=s.routine_id
    )


# A call that raises for what it can't do beyond the expert still found it.
CASES = [
    Case(
        name="get_expert",
        call=lambda s: experts_db.get_expert(s.user_id, s.expert_id),
        found={"live"},
        refused=NOTHING,
    ),
    Case(
        name="get_expert with archived ones",
        call=lambda s: experts_db.get_expert(
            s.user_id, s.expert_id, include_archived=True, include_credentials=True
        ),
        found={"live", "archived"},
        refused=NOTHING,
    ),
    Case(name="list_experts", call=_in_roster, found={"live"}, refused=NOTHING),
    Case(
        name="list_expert_identities",
        call=_in_identities,
        found={"live", "archived", "team", "org"},
        refused=NOTHING,
    ),
    Case(
        name="owns_active_expert",
        call=lambda s: experts_db.owns_active_expert(s.user_id, s.expert_id),
        found={"live"},
        refused=NOTHING,
    ),
    Case(
        name="owns_private_active_expert",
        call=lambda s: experts_db.owns_private_active_expert(s.user_id, s.expert_id),
        found={"live"},
        refused=NOTHING,
    ),
    Case(
        name="active_expert_ids",
        call=lambda s: experts_db.active_expert_ids(s.user_id, {s.expert_id}),
        found={"live"},
        refused=NOTHING,
    ),
    Case(
        name="list_expert_runs",
        call=lambda s: _reached(experts_db.list_expert_runs(s.user_id, s.expert_id)),
        found={"live", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="get_expert_activity",
        call=lambda s: experts_db.get_expert_activity(s.user_id, s.expert_id),
        found={"live"},
        refused=NOT_FOUND,
    ),
    Case(
        name="expert_row_exists",
        call=lambda s: experts_db.expert_row_exists(s.user_id, s.expert_id),
        found={"live", "archived", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="expert_setup_status",
        call=_set_up,
        found={"live", "archived", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="resolve_private_expert_tenancy",
        call=lambda s: experts_db.resolve_private_expert_tenancy(
            s.user_id, s.expert_id
        ),
        found={"live"},
        refused=NOT_FOUND,
        otherwise={"left": NO_TENANCY},
    ),
    Case(
        name="check_private_expert",
        call=lambda s: experts_db.check_private_expert(s.user_id, s.expert_id),
        found={"live"},
        refused=NOT_FOUND,
        otherwise={"left": NO_TENANCY},
    ),
    Case(
        name="get_autopilot_mode",
        call=lambda s: experts_db.get_autopilot_mode(s.user_id, s.expert_id),
        found={"live"},
        refused=NOTHING,
    ),
    Case(
        name="set_expert_learning_paused",
        call=lambda s: experts_db.set_expert_learning_paused(
            s.user_id, s.expert_id, True
        ),
        found={"live"},
        refused=NOTHING,
        # The write matches the row by its owner, and the read back doesn't.
        otherwise={
            "team": "nothing, changed",
            "org": "nothing, changed",
            "left": "nothing, changed",
        },
        writes=True,
    ),
    Case(
        name="update_skills",
        call=lambda s: experts_db.update_skills(s.user_id, s.expert_id, []),
        found={"live"},
        refused=NOT_FOUND,
    ),
    Case(
        name="add_expert_skill_name",
        call=lambda s: _reached(
            experts_db.add_expert_skill_name(s.user_id, s.expert_id, "brief")
        ),
        found=set(),
        refused=FOUND,
        otherwise={
            "live": "found, changed",
            "team": "found, changed",
            "org": "found, changed",
            "left": "found, changed",
        },
    ),
    Case(
        name="remove_expert_skill_name",
        call=lambda s: _reached(
            experts_db.remove_expert_skill_name(s.user_id, s.expert_id, "filing")
        ),
        found=set(),
        refused=FOUND,
        otherwise={
            "live": "found, changed",
            "archived": "found, changed",
            "team": "found, changed",
            "org": "found, changed",
            "left": "found, changed",
        },
    ),
    Case(
        name="update_soul",
        call=lambda s: experts_db.update_soul(s.user_id, s.expert_id, SOUL),
        found={"live"},
        refused=NOT_FOUND,
        writes=True,
    ),
    Case(
        name="update_soul_if_current",
        call=lambda s: experts_db.update_soul_if_current(
            s.user_id,
            s.expert_id,
            SOUL,
            expected_name="Scout",
            expected_identity="You are Scout.",
            expected_voice_preferences="",
            expected_boundaries="",
        ),
        found={"live"},
        refused=NOTHING,
        writes=True,
    ),
    Case(
        name="update_soul_fields",
        call=lambda s: experts_db.update_soul_fields(
            s.user_id, s.expert_id, identity="Rewritten"
        ),
        found={"live"},
        refused=NOT_FOUND,
        writes=True,
    ),
    Case(
        name="update_soul_fields_if_current",
        call=lambda s: experts_db.update_soul_fields_if_current(
            s.user_id,
            s.expert_id,
            identity="Rewritten",
            expected_identity="You are Scout.",
        ),
        found={"live"},
        refused=NOTHING,
        writes=True,
    ),
    Case(
        name="update_avatar",
        call=lambda s: experts_db.update_avatar(s.user_id, s.expert_id, "/a.png"),
        found={"live"},
        refused=NOT_FOUND,
        writes=True,
    ),
    Case(
        name="update_budget",
        call=lambda s: experts_db.update_budget(s.user_id, s.expert_id, 700),
        found={"live"},
        refused=NOT_FOUND,
        writes=True,
    ),
    Case(
        name="reset_budget_window",
        call=lambda s: experts_db.reset_budget_window(s.user_id, s.expert_id, "day"),
        found={"live"},
        refused=NOT_FOUND,
        # Refused only by the read back, after the counter restarted.
        otherwise={"left": NOT_FOUND},
    ),
    Case(
        name="update_autopilot_mode",
        call=lambda s: experts_db.update_autopilot_mode(
            s.user_id, s.expert_id, "ask_first"
        ),
        found={"live"},
        refused=NOT_FOUND,
        writes=True,
    ),
    Case(
        name="assign_pod",
        call=lambda s: experts_db.assign_pod(s.user_id, s.expert_id, None),
        found={"live"},
        refused=NOT_FOUND,
        otherwise={"left": NO_TENANCY},
    ),
    Case(
        name="install_workflow",
        call=lambda s: experts_db.install_workflow(
            s.user_id, s.expert_id, library_agent_id=str(uuid.uuid4())
        ),
        found=set(),
        refused=NOT_FOUND,
        # Past the expert: the workflow named isn't there, and neither is the
        # access that would look for it.
        otherwise={"live": "NotFoundError", "left": NO_TENANCY},
    ),
    Case(
        name="remove_workflow",
        call=lambda s: _reached(
            experts_db.remove_workflow(s.user_id, s.expert_id, s.workflow_id)
        ),
        found={"live", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="get_workflow_label",
        call=lambda s: experts_db.get_workflow_label(s.user_id, s.workflow_id),
        found={"live", "archived", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="resolve_expert_for_graph",
        call=lambda s: experts_db.resolve_expert_for_graph(s.user_id, s.graph_id),
        found={"live", "left"},
        refused=NOTHING,
        otherwise={"team": NOT_FOUND, "org": NOT_FOUND},
    ),
    Case(
        name="resolve_attributable_expert",
        call=_attributed,
        found={"live", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="resolve_attributable_expert, locked",
        call=_attributed_and_locked,
        found={"live", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="archive_expert",
        call=lambda s: _reached(experts_db.archive_expert(s.user_id, s.expert_id)),
        found={"live", "left"},
        refused=NOT_FOUND,
        otherwise={"archived": FOUND},
        writes=True,
    ),
    Case(
        name="reset_expert",
        call=lambda s: reset.reset_expert(s.user_id, s.expert_id),
        found={"live", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="list_expert_credentials",
        call=lambda s: _reached(
            credentials.list_expert_credentials(s.user_id, s.expert_id)
        ),
        found={"live", "team", "org", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="grant_expert_credentials",
        call=lambda s: _reached(
            credentials.grant_expert_credentials(s.user_id, s.expert_id, [])
        ),
        found={"live", "team", "org", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="revoke_expert_credential",
        call=lambda s: _reached(
            credentials.revoke_expert_credential(s.user_id, s.expert_id, "none")
        ),
        found={"live", "team", "org", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="expert_allowed_credential_ids",
        call=lambda s: _reached(
            credentials.expert_allowed_credential_ids(s.user_id, s.expert_id)
        ),
        found={"live", "team", "org", "left"},
        refused=NOT_FOUND,
    ),
    Case(
        name="install_marketplace_workflow",
        call=lambda s: raise_attachments._install_marketplace_workflow_once_locked(
            s.user_id, s.expert_id, str(uuid.uuid4())
        ),
        found=set(),
        refused=NO_TENANCY,
        # Past the expert: no such listing to attach.
        otherwise={"live": "ForeignKeyViolationError"},
    ),
    Case(
        name="list_routines",
        call=lambda s: routines.list_routines(s.user_id, s.expert_id),
        found={"live", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="get_routine",
        call=lambda s: routines.get_routine(
            s.routine_id, user_id=s.user_id, expert_id=s.expert_id
        ),
        found={"live", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="create_routine, resent",
        call=_made_routine,
        found={"live", "team", "org", "left"},
        refused="RoutineNotFoundError",
    ),
    Case(
        name="owned_routines",
        call=_streak_routine,
        found={"live", "archived", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="create_pending_workflow_schedules",
        call=lambda s: scheduling.create_pending_workflow_schedules(
            s.user_id, s.expert_id
        ),
        found={"live", "archived", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="pause_expert_schedules",
        call=lambda s: scheduling.pause_expert_schedules(
            s.user_id, s.expert_id, reason="test"
        ),
        found={"live", "left"},
        refused=NOTHING,
        writes=True,
    ),
    Case(
        name="resume_expert_schedules",
        call=lambda s: scheduling.resume_expert_schedules(s.user_id, s.expert_id),
        found={"live", "left"},
        refused=NOTHING,
    ),
    Case(
        name="enforce_expert_run_budget",
        call=lambda s: _reached(
            scheduling.enforce_expert_run_budget(s.user_id, s.expert_id)
        ),
        found={"live", "left"},
        refused="ExpertRunPausedError: Expert is unavailable.",
        otherwise={
            "archived": "ExpertRunPausedError: "
            "Scout is archived; her schedules do not run."
        },
    ),
    Case(
        name="spend_approval_required",
        call=_named_in_spend_approval,
        found={"live", "archived", "left"},
        refused=NOTHING,
    ),
    Case(
        name="list_setup_items",
        call=_needs_setup,
        found={"live", "team", "org"},
        refused=NOTHING,
    ),
    Case(
        name="chat_removed_error",
        call=_named_in_removed_chat,
        found={"live", "archived", "team", "org", "left"},
        refused=NOTHING,
    ),
    Case(
        name="resolve_skill_registry_scope",
        call=lambda s: resolve_skill_registry_scope(s.user_id, s.expert_id),
        found={"live"},
        refused=NO_TENANCY,
    ),
    Case(
        name="resolve_expert_workspace_scope",
        call=_reads_workspace,
        found={"live", "left"},
        refused=NOTHING,
    ),
]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
async def test_who_reaches_an_expert(case: Case, world: "World"):
    answers = {kind: await _answer(case, await world.scene(kind)) for kind in KINDS}

    found = f"{FOUND}, changed" if case.writes else FOUND
    assert answers == {
        kind: case.otherwise.get(kind, found if kind in case.found else case.refused)
        for kind in KINDS
    }


@pytest.mark.parametrize("standing", TEAM_STANDINGS)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
async def test_nobody_reaches_a_teams_expert_as_their_own(
    case: Case, standing: str, world: "World"
):
    """Not its team's admin or a member, the organization's admin or anyone
    outside, though the row and its workflow are the team's to see. Those who
    may work with it are told what the team gave it, which is nothing here, and
    are held to its limits when they run its workflows."""
    scene = await world.team_scene(standing)

    refused = case.otherwise.get("foreign", case.refused)
    works_with_it = standing in (
        "team admin",
        "team member",
        "organization admin in the team",
    )
    asks_its_grants = case.name == "expert_allowed_credential_ids"
    asks_its_limits = case.name in (
        "enforce_expert_run_budget",
        "spend_approval_required",
    )
    assert await _answer(case, scene) == (
        FOUND if works_with_it and (asks_its_grants or asks_its_limits) else refused
    )
    if works_with_it and asks_its_grants:
        assert not await credentials.expert_allowed_credential_ids(
            scene.user_id, scene.expert_id
        )


@pytest.mark.parametrize("standing", TEAM_STANDINGS)
async def test_a_teams_expert_gives_each_person_their_standing(
    standing: str, world: "World"
):
    """The rule itself, by the row and as a filter."""
    scene = await world.team_scene(standing)
    row = await prisma.models.Expert.prisma().find_unique_or_raise(
        where={"id": scene.expert_id}
    )

    theirs = await team_expert_standing(
        scene.user_id, scene.organization_id, scene.team_id
    )

    expected = {
        "team admin": (ExpertAccess.TEAM_ADMIN, True, True),
        "team member": (ExpertAccess.TEAM_MEMBER, False, False),
        "organization admin": (ExpertAccess.VIEW, False, True),
        "organization admin in the team": (ExpertAccess.TEAM_MEMBER, True, True),
        "outsider": None,
    }[standing]
    assert expert_access(scene.user_id, row) is None
    if theirs is None:
        assert expected is None
        return
    assert (theirs.access, theirs.may_manage, theirs.may_stop) == expected
    assert expert_access(scene.user_id, row, theirs) is theirs.access
    elsewhere = theirs.model_copy(update={"team_id": world.team_id})
    assert expert_access(scene.user_id, row, elsewhere) is None
    for columns in (
        {"ownerUserId": scene.user_id},
        {"visibility": prisma.enums.ResourceVisibility.PRIVATE},
        {"ownerType": prisma.enums.OwnerType.ORG},
        {"isTemplate": True},
    ):
        disagreeing = row.model_copy(update=columns)
        assert expert_access(scene.user_id, disagreeing, theirs) is None
    where = team_experts_where(theirs)
    found = await prisma.models.Expert.prisma().find_many(where=where)
    assert [expert.id for expert in found] == [row.id]


async def test_a_run_starts_only_for_a_live_private_expert(world: "World"):
    """An expert the runner doesn't own is refused as one that isn't there."""
    answers: dict[str, str] = {}
    # A run in an organization its starter has left is refused before its
    # expert is looked at, so "left" says nothing here.
    for kind in set(KINDS) - {"left", "foreign", "template", "absent"}:
        scene = await world.scene(kind)
        try:
            await _run_starts(scene)
            answers[kind] = FOUND
        except ValueError as e:
            answers[kind] = str(e).replace(scene.expert_id, "")
    theirs = await world.scene("live")
    for kind in ("foreign", "template", "absent"):
        other = (await world.scene(kind)).expert_id
        try:
            await _run_starts(theirs.model_copy(update={"expert_id": other}))
            answers[kind] = FOUND
        except ValueError as e:
            answers[kind] = str(e).replace(other, "")

    refused = "Expert # is unavailable"
    assert answers == {"live": FOUND} | dict.fromkeys(
        ("archived", "foreign", "template", "team", "org", "absent"), refused
    )


async def test_the_counts_take_every_expert_the_person_holds(world: "World"):
    """The caps and the removal check count what a person holds, shared or not
    and wherever it is."""
    for kind in KINDS:
        if kind != "absent":
            await world.scene(kind)

    assert await experts_db.count_active_experts(world.user_id) == 4
    assert await experts_db.count_raised_experts(world.user_id) == 5
    with pytest.raises(ValueError, match="own active resources"):
        await orgs_db.assert_no_owned_resources(
            db_client, world.organization_id, world.user_id
        )
    async with db_client.tx() as tx:
        await experts_db._ensure_active_expert_capacity(tx, world.user_id)


@pytest.mark.parametrize("kind", ["live", "archived", "team", "org"])
async def test_hiring_a_template_again(kind: str, world: "World"):
    """A hire already there comes back, revived if it was archived. One that
    isn't PRIVATE is refused and stays as it was, held template or not."""
    template = await world.template()
    scene = await world.scene(kind, source_template_id=template)
    held = await experts_db.get_held_template(template, world.user_id)
    before = await _row(scene.expert_id)

    private = kind in ("live", "archived")
    if private:
        hired = await experts_db.hire_expert(world.user_id, template, None)
        assert hired.expert.id == scene.expert_id
    else:
        with pytest.raises(experts_db.ExpertNotFoundError):
            await experts_db.hire_expert(world.user_id, template, None)
        assert await _row(scene.expert_id) == before
    assert (held is not None) is (kind == "live")


async def _reached(call: Awaitable[object]) -> bool:
    """For a call whose answer says nothing about the expert, or whose empty
    answer is one: that it came back at all."""
    await call
    return True


async def _answer(case: Case, scene: Scene) -> str:
    before = await _row(scene.expert_id)
    try:
        answer = FOUND if await case.call(scene) else NOTHING
    except Exception as e:
        answer = type(e).__name__
        if answer == "ExpertRunPausedError":
            answer += f": {e}"
    changed = await _row(scene.expert_id) != before
    return f"{answer}, changed" if changed else answer


async def _row(expert_id: str) -> dict[str, object] | None:
    """The expert's row, without the columns that only say it was looked at."""
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    return row.model_dump(exclude={"updatedAt", "credentialsSeededAt"}) if row else None


class World:
    """Someone in their personal organization, someone else, and a company
    organization the first person has left."""

    def __init__(self, user_id: str, other_id: str):
        self.user_id = user_id
        self.other_id = other_id
        self.organization_id = ""
        self.team_id = ""
        self.left_place = ("", "")
        self.other_place = ("", "")
        self._templates: list[str] = []

    async def settle(self) -> None:
        self.organization_id, self.team_id = await _default_place(self.user_id)
        self.other_place = await _default_place(self.other_id)
        company = await orgs_db.create_org(
            "Left behind", f"left-{uuid.uuid4()}", self.other_id
        )
        team = await prisma.models.Team.prisma().find_first_or_raise(
            where={"orgId": company.id, "isDefault": True}
        )
        self.left_place = (company.id, team.id)

    async def template(self) -> str:
        row = await prisma.models.Expert.prisma().create(
            data={
                "name": "Scout",
                "role": "Research",
                "identity": "You are Scout.",
                "isTemplate": True,
            }
        )
        self._templates.append(row.id)
        return row.id

    async def scene(self, kind: str, *, source_template_id: str | None = None) -> Scene:
        organization_id, team_id = self.organization_id, self.team_id
        owner = self.user_id
        if kind == "foreign":
            owner, (organization_id, team_id) = self.other_id, self.other_place
        elif kind == "left":
            organization_id, team_id = self.left_place
            await self._join(organization_id, team_id)
        graph = await prisma.models.AgentGraph.prisma().create(
            data={
                "userId": owner,
                "name": "Sort",
                "description": "",
                "organizationId": organization_id,
                "teamId": team_id,
            }
        )
        library_agent = await prisma.models.LibraryAgent.prisma().create(
            data={
                "userId": owner,
                "agentGraphId": graph.id,
                "agentGraphVersion": 1,
                "organizationId": graph.organizationId,
                "teamId": graph.teamId,
            }
        )
        visibility = {
            "team": prisma.enums.ResourceVisibility.TEAM,
            "org": prisma.enums.ResourceVisibility.ORG,
        }.get(kind, prisma.enums.ResourceVisibility.PRIVATE)
        template = kind == "template"
        expert = await prisma.models.Expert.prisma().create(
            data={
                "ownerUserId": None if template else owner,
                "organizationId": None if template else organization_id,
                "teamId": None if template else team_id,
                "sourceTemplateId": source_template_id,
                "name": "Scout",
                "role": "Research",
                "identity": "You are Scout.",
                "skills": ["filing"],
                "autopilotMode": "auto",
                "isTemplate": template,
                "isArchived": kind == "archived",
                "visibility": visibility,
                "setupStatus": prisma.enums.ExpertSetupStatus.FAILED,
            }
        )
        if template:
            self._templates.append(expert.id)
        workflow = await prisma.models.ExpertWorkflow.prisma().create(
            data={
                "expertId": expert.id,
                "libraryAgentId": library_agent.id,
                "scheduleCron": "0 9 * * *",
            }
        )
        routine = await prisma.models.ExpertRoutine.prisma().create(
            data={
                "expertId": expert.id,
                "key": "morning",
                "title": "Morning",
                "prompt": "x",
            }
        )
        if kind == "left":
            await self._leave(organization_id, team_id)
        return Scene(
            user_id=self.user_id,
            expert_id=str(uuid.uuid4()) if kind == "absent" else expert.id,
            organization_id=organization_id,
            team_id=team_id,
            graph_id=str(uuid.uuid4()) if kind == "absent" else graph.id,
            library_agent_id=library_agent.id,
            workflow_id=str(uuid.uuid4()) if kind == "absent" else workflow.id,
            routine_id=str(uuid.uuid4()) if kind == "absent" else routine.id,
        )

    async def team_scene(self, standing: str) -> Scene:
        """An expert a private team owns, in the organization the first person
        has left, as *standing* sees it: the first person is let back in."""
        organization_id, general = self.left_place
        team = await prisma.models.Team.prisma().create(
            data={
                "name": f"Squad {uuid.uuid4().hex[:8]}",
                "orgId": organization_id,
                "joinPolicy": prisma.enums.TeamJoinPolicy.PRIVATE,
            }
        )
        if standing != "outsider":
            await self._join(organization_id, general)
        if standing.startswith("organization admin"):
            await prisma.models.OrgMember.prisma().update_many(
                where={"orgId": organization_id, "userId": self.user_id},
                data={"isAdmin": True},
            )
        if standing.startswith("team") or standing.endswith("in the team"):
            await prisma.models.TeamMember.prisma().create(
                data={
                    "teamId": team.id,
                    "userId": self.user_id,
                    "isAdmin": standing == "team admin",
                }
            )
        teams = {
            "ownerType": prisma.enums.OwnerType.TEAM,
            "organizationId": organization_id,
            "teamId": team.id,
        }
        graph = await prisma.models.AgentGraph.prisma().create(
            data={"name": "Sort", "description": "", **teams}
        )
        entry = await prisma.models.LibraryAgent.prisma().create(
            data={"agentGraphId": graph.id, "agentGraphVersion": 1, **teams}
        )
        expert = await prisma.models.Expert.prisma().create(
            data={
                "name": "Scout",
                "role": "Research",
                "identity": "You are Scout.",
                "skills": ["filing"],
                "autopilotMode": "auto",
                "visibility": prisma.enums.ResourceVisibility.TEAM,
                "createdByUserId": self.user_id,
                "setupStatus": prisma.enums.ExpertSetupStatus.FAILED,
                **teams,
            }
        )
        workflow = await prisma.models.ExpertWorkflow.prisma().create(
            data={
                "expertId": expert.id,
                "libraryAgentId": entry.id,
                "scheduleCron": "0 9 * * *",
            }
        )
        routine = await prisma.models.ExpertRoutine.prisma().create(
            data={
                "expertId": expert.id,
                "key": "morning",
                "title": "Morning",
                "prompt": "x",
            }
        )
        return Scene(
            user_id=self.user_id,
            expert_id=expert.id,
            organization_id=organization_id,
            team_id=team.id,
            graph_id=graph.id,
            library_agent_id=entry.id,
            workflow_id=workflow.id,
            routine_id=routine.id,
        )

    async def _join(self, organization_id: str, team_id: str) -> None:
        await prisma.models.OrgMember.prisma().create(
            data={"orgId": organization_id, "userId": self.user_id}
        )
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team_id, "userId": self.user_id}
        )

    async def _leave(self, organization_id: str, team_id: str) -> None:
        await prisma.models.TeamMember.prisma().delete_many(
            where={"teamId": team_id, "userId": self.user_id}
        )
        await prisma.models.OrgMember.prisma().delete_many(
            where={"orgId": organization_id, "userId": self.user_id}
        )

    async def remove(self) -> None:
        people = [self.user_id, self.other_id]
        await prisma.models.Expert.prisma().delete_many(
            where={
                "OR": [
                    {"ownerUserId": {"in": people}},
                    {"id": {"in": self._templates}},
                    {
                        "ownerType": prisma.enums.OwnerType.TEAM,
                        "organizationId": self.left_place[0],
                    },
                ]
            }
        )
        # A team's workflows name nobody.
        teams: prisma.types.LibraryAgentWhereInput = {
            "ownerType": prisma.enums.OwnerType.TEAM,
            "organizationId": self.left_place[0],
        }
        await prisma.models.LibraryAgent.prisma().delete_many(where=teams)
        await prisma.models.AgentGraph.prisma().delete_many(
            where={
                "ownerType": prisma.enums.OwnerType.TEAM,
                "organizationId": self.left_place[0],
            }
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": people}})
        await prisma.models.Organization.prisma().delete_many(
            where={
                "OR": [
                    {"bootstrapUserId": {"in": people}},
                    {"id": self.left_place[0]},
                ]
            }
        )


@pytest.fixture(autouse=True)
def quiet(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Stands in for the services an expert's writes reach: the scheduler, the
    memory graph, its computer and the marketplace. Spend is over the approval
    threshold and every counter resets."""
    for module, name, answer in (
        (experts_db, "sync_expert_scope", None),
        (experts_db, "reset_window_spend", True),
        (experts_db, "copy_skill_to_expert", None),
        (experts_db, "find_user_skill_slugs", {}),
        (experts_db, "invalidate_skills_index_cache", None),
        (scheduling, "sync_expert_scope", None),
        (scheduling, "reset_weekly_spend", True),
        (scheduling, "detach_expert_triggers", None),
        (scheduling, "reattach_expert_triggers", None),
        (scheduling, "suspend_workflow_triggers", []),
        (scheduling, "create_workflow_schedule", True),
        (reset, "erase_scope", 0),
        (reset, "_erase_computer", False),
        (credentials, "_seed_if_needed", None),
        (credentials, "_user_credentials", []),
        (setup, "_user_credentials", []),
        (setup, "expert_allowed_credential_ids", []),
        (spend_approval, "get_spend", 10_000_000),
        (
            raise_attachments.library_db,
            "is_store_listing_version_available_for_install",
            True,
        ),
        (
            raise_attachments.library_db,
            "add_store_agent_to_library_in_transaction",
            SimpleNamespace(id=None),
        ),
    ):
        monkeypatch.setattr(module, name, AsyncMock(return_value=answer))
    monkeypatch.setattr(spend_approval, "approval_threshold", lambda: 1)
    monkeypatch.setattr(spend_approval.settings.config, "enable_credit", True)
    for module in (experts_db, reset):
        monkeypatch.setattr(module, "emit_funnel_event", lambda *_, **__: None)
    monkeypatch.setattr(
        experts_db, "spawn_background_task", lambda coro, **_: coro.close()
    )
    yield


@pytest_asyncio.fixture(loop_scope="session")
async def world() -> AsyncIterator[World]:
    connected_here = not db_client.is_connected()
    if connected_here:
        await db_client.connect()
    made = World(str(uuid.uuid4()), str(uuid.uuid4()))
    try:
        for user_id, name in (
            (made.user_id, "Asker"),
            (made.other_id, "Somebody Else"),
        ):
            await get_or_create_user(
                {
                    "sub": user_id,
                    "email": f"expert-access-{uuid.uuid4().hex[:8]}@example.com",
                    "name": name,
                }
            )
        await made.settle()
        yield made
    finally:
        await made.remove()
        if connected_here:
            await db_client.disconnect()


async def _default_place(user_id: str) -> tuple[str, str]:
    organization_id, team_id = await orgs_db.get_user_default_team(user_id)
    assert organization_id is not None and team_id is not None
    return organization_id, team_id
