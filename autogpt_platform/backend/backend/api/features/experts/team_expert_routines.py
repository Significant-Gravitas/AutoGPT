"""The routines of an expert a team owns: work it does on its own.

Whoever manages the team's experts sets them up, for the team. The one who
switches one on is responsible for it: it runs on their usage in the organization.
So whoever changes what a routine that is on does becomes responsible for it. Its
times stay in the time zone of whoever set them. Every member reads the list.

Each run starts a new chat, so a routine's row names none. The row says when it runs
next (`team_routine_runs`), and it has no jobs in the scheduler, which belong to a
person. The row also lists which of the expert's connections its runs may use: none,
unless whoever switches it on picks some.

Every write goes through `changing_team_experts` and holds the expert's row, so two
changes to its routines never mix, and none lands on an expert being archived.

The database manager serves these to the chat tools, so they answer with models.
"""

import logging
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import pairwise

import prisma.models
from apscheduler.triggers.cron import CronTrigger
from prisma import Prisma
from prisma.enums import ExpertRoutineSession, ExpertRoutineSource
from prisma.types import ExpertRoutineCreateInput, ExpertRoutineUpdateInput

from backend.api.features.experts.routine_jobs import spread_crons
from backend.api.features.experts.routine_responsibility import Managers, why_stopped
from backend.api.features.experts.team_expert_models import (
    AddTeamExpertRoutineRequest,
    ChangeTeamExpertRoutineRequest,
    TeamExpertRoutine,
    TeamExpertRoutineChanged,
    TeamExpertRoutineList,
    TeamExpertRoutineSwitchedOn,
)
from backend.api.features.experts.team_expert_writes import (
    EXPERT_NOT_FOUND,
    TeamExpertChange,
    changing_team_experts,
)
from backend.api.features.experts.team_experts import permissions_of, team_standing
from backend.api.features.experts.team_routine_approvals import (
    approvals_of,
    refuse_without,
)
from backend.api.features.experts.team_routine_runs import (
    SHORTEST_INTERVAL,
    never_ran_without_approvals,
)
from backend.copilot.given_addresses import addresses_in
from backend.copilot.scheduled_chats.forget import forget_failures
from backend.data.db import prisma as prisma_client
from backend.data.db import query_raw_with_schema, transaction
from backend.data.expert_access import (
    ExpertAccess,
    TeamExpertStanding,
    team_experts_where,
)
from backend.data.team_expert_connections import (
    ConnectionPlace,
    connection_names,
    granted_rows,
)
from backend.data.user import get_user_by_id
from backend.util.cron import next_run, validate_cron
from backend.util.exceptions import (
    NotAuthorizedError,
    NotFoundError,
    RoutineChangedError,
    RoutineNotFoundError,
    RoutineTimePassedError,
    RoutineUnansweredAsksError,
)
from backend.util.timezone_utils import get_user_timezone_or_utc

logger = logging.getLogger(__name__)

# Of one expert, besides those of the roster, which it is hired with.
MOST_ROUTINES = 20
TOO_MANY = (
    f"An expert can have {MOST_ROUTINES} routines besides the ones it came with. Remove "
    "one first."
)
TOO_OFTEN = "A routine of a team's expert can run once an hour at most."
ROUTINE_NOT_FOUND = "Routine not found"
JOIN_TO_READ = "Join this team to see what its experts do on their own."
NOT_THE_EXPERTS = "Give the expert that connection first."
ITS_ROUTINES = "the expert's routines"
IT_REPEATS = "This routine repeats. Change its times instead."
NOT_BOTH = "Give a new time or other changes, not both."
GOES_ON = "It has a new name and goes on as before, for whoever is responsible for it."


async def list_team_routines(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> TeamExpertRoutineList:
    """The expert's routines, on or off, oldest first.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
        NotAuthorizedError: they only look at the team.
    """
    standing = await team_standing(user_id, organization_id, team_id)
    if standing.access is ExpertAccess.VIEW and not standing.may_stop:
        raise NotAuthorizedError(JOIN_TO_READ)
    expert = await prisma.models.Expert.prisma().find_first(
        where={"id": expert_id, **team_experts_where(standing), "isArchived": False},
        include={"Routines": {"order_by": [{"createdAt": "asc"}, {"id": "asc"}]}},
    )
    if expert is None:
        raise NotFoundError(EXPERT_NOT_FOUND)
    rows = expert.Routines or []
    timezone = await _timezone(user_id)
    notices = await _notices(prisma_client, standing, expert, rows, timezone)
    routines = [
        _seen_by(standing, row).model_copy(update={"notice": notices.get(row.id)})
        for row in rows
    ]
    managers = Managers(organization_id)
    on = [row for row in rows if TeamExpertRoutine.of(row).enabled]
    await managers.ask_of_responsible((row, team_id) for row in on)
    stopped = {row.id: await why_stopped(row, team_id, managers) for row in on}
    never_ran = await never_ran_without_approvals(rows)
    return TeamExpertRoutineList(
        routines=[
            routine.model_copy(
                update={
                    "stopped_by": (
                        "approvals_off"
                        if routine.id in never_ran
                        else stopped.get(routine.id)
                    )
                }
            )
            for routine in routines
        ],
        permissions=await permissions_of(user_id, standing),
    )


async def add_team_routine(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    new: AddTeamExpertRoutineRequest,
    *,
    routine_id: str,
) -> TeamExpertRoutine:
    """Add a routine to the expert, switched off. *routine_id* is its id, new for
    each routine: a call sent again finds the one its first send added.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        ValueError: its times don't work.
    """
    timezone = await _timezone(user_id)
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.lock_expert(expert_id)
        row = await _added(change, expert_id, new, routine_id, timezone)
    return TeamExpertRoutine.of(row)


async def add_team_routine_switched_on(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    new: AddTeamExpertRoutineRequest,
    *,
    routine_id: str,
    connection_ids: list[str] | None = None,
) -> TeamExpertRoutineSwitchedOn:
    """`add_team_routine` and `switch_team_routine_on` in one step: both or neither."""
    timezone = await _timezone(user_id)
    approvals = await approvals_of(user_id)
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        expert = await change.lock_expert(expert_id)
        refuse_without(approvals, expert.name)
        row = await _added(change, expert_id, new, routine_id, timezone)
        row, notice = await _switched_on(change, row, timezone, connection_ids)
    return TeamExpertRoutineSwitchedOn(routine=TeamExpertRoutine.of(row), notice=notice)


async def _added(
    change: TeamExpertChange,
    expert_id: str,
    new: AddTeamExpertRoutineRequest,
    routine_id: str,
    timezone: str,
) -> prisma.models.ExpertRoutine:
    """The routine as the caller, who is in *timezone*, adds it to the locked expert."""
    existing = await change.tx.expertroutine.find_first(
        where={"id": routine_id, "expertId": expert_id}
    )
    if existing is not None:
        return existing
    has = await change.tx.expertroutine.count(
        where={"expertId": expert_id, "source": ExpertRoutineSource.OWNER}
    )
    if has >= MOST_ROUTINES:
        raise ValueError(TOO_MANY)
    seed = change.standing.team_id
    data: ExpertRoutineCreateInput = {
        "id": routine_id,
        "expertId": expert_id,
        "title": new.title,
        "prompt": new.prompt,
        "crons": _times(new.crons or [], seed, routine_id, timezone),
        "timezone": timezone if new.crons else None,
        "runAt": _future(new.run_at) if new.run_at else None,
        "sessionMode": ExpertRoutineSession.FRESH,
        "source": ExpertRoutineSource.OWNER,
        "customizedAt": datetime.now(UTC),
    }
    row = await change.tx.expertroutine.create(data=data)
    await change.record("TEAM_EXPERT_ROUTINE_ADDED", expert_id, routineId=routine_id)
    return row


async def change_team_routine(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
    wanted: ChangeTeamExpertRoutineRequest,
) -> TeamExpertRoutineChanged:
    """Change what the request names. New instructions or a new time answer what a
    routine from the roster asks, and make *user_id* responsible for one that is on.

    Raises:
        RoutineChangedError: it isn't the version any more that *wanted* was written on.
        NotFoundError: no such team, expert or routine, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        ApprovalsOffError, ApprovalsUnreadError: they would become responsible for it,
            and its runs wouldn't start for them, or whether they would isn't known.
        ValueError: its times don't work.
    """
    timezone = await _timezone(user_id)
    approvals = "on" if wanted.only_renames else await approvals_of(user_id)
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await _locked_routine(change, expert_id, routine_id)
        before = row
        refuse = partial(refuse_without, approvals, await _expert_name(change, row))
        row = await _changed(change, row, wanted, timezone, refuse)
        moved = before.responsibleUserId != row.responsibleUserId
        theirs = moved and row.responsibleUserId is not None
        notice = await _notice(change, row, timezone) if theirs else None
    if moved:
        await forget_failures(before)
    return TeamExpertRoutineChanged(routine=TeamExpertRoutine.of(row), notice=notice)


async def _changed(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    wanted: ChangeTeamExpertRoutineRequest,
    timezone: str,
    refuse_responsibility: Callable[[], None],
) -> prisma.models.ExpertRoutine:
    """The routine with what *wanted* names, for the caller, who is in *timezone*.
    *refuse_responsibility* raises if they can't be responsible for it. *row* is locked, so of two changes written on one version the second is refused.
    """
    try:
        _refuse_if_changed_since(wanted.version, row)
    except RoutineChangedError:
        # By this very change, sent again as its answer was lost.
        if _is_saved(change, row, wanted, timezone):
            return row
        raise
    if not wanted.changed:
        return row
    data = _as_stored(change, row, wanted, timezone)
    # Here and not in `_as_stored`, or a change sent again once its time has passed
    # wouldn't be known as saved.
    if (at := data.get("runAt")) is not None:
        _future(at)
    data["customizedAt"] = datetime.now(UTC)
    if not wanted.only_renames:
        data["asks"] = []
        if TeamExpertRoutine.of(row).enabled:
            refuse_responsibility()
            data["Responsible"] = {"connect": {"id": change.user_id}}
            if {"crons", "run_at"} & set(wanted.changed):
                data["nextRunAt"] = next_run(
                    data.get("crons") or [], data.get("runAt"), timezone
                )
        elif row.responsibleUserId not in (None, change.user_id):
            # Off after three failures, and not for whoever was responsible to resume
            # any more, now that it does something else.
            data["Responsible"] = {"disconnect": True}
    updated = await _write(change, row, data)
    await change.record(
        "TEAM_EXPERT_ROUTINE_CHANGED",
        str(row.expertId),
        routineId=row.id,
        changed=wanted.changed,
    )
    return updated


async def switch_team_routine_on(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
    wanted: ChangeTeamExpertRoutineRequest | None = None,
    *,
    connection_ids: list[str] | None = None,
    version: str | None = None,
    run_at: datetime | None = None,
) -> TeamExpertRoutineSwitchedOn:
    """Switch the routine on, with *user_id* responsible for it, also when somebody
    else had switched it on. Its runs may use *connection_ids* of the expert's
    connections; None keeps what it had. With *wanted*, change it first, or neither if
    either is refused; one that is on and gets only a new title goes on as it was.
    *version* is the one they were shown, if the caller knows it. *run_at*, in place of
    *wanted*, is a new time for one that runs once.

    Raises:
        RoutineChangedError: it isn't that version any more.
        NotFoundError: no such team, expert or routine, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        RoutineUnansweredAsksError: what it asks isn't answered.
        ApprovalsOffError, ApprovalsUnreadError: none of its runs would start for them,
            or whether they would isn't known.
        ValueError: its times don't work, such as a single one that has passed, or
            the expert doesn't have one of the connections, or both *wanted* and
            *run_at* are given.
    """
    if wanted is not None and run_at is not None:
        raise ValueError(NOT_BOTH)
    timezone = await _timezone(user_id)
    approvals = await approvals_of(user_id)
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await _locked_routine(change, expert_id, routine_id)
        _refuse_if_changed_since(version, row)
        if run_at is not None:
            if row.crons:
                raise ValueError(IT_REPEATS)
            wanted = ChangeTeamExpertRoutineRequest(run_at=run_at)
        before = row
        was_on = TeamExpertRoutine.of(row).enabled
        only_renamed = (
            wanted is not None
            and wanted.only_renames
            and was_on
            and connection_ids is None
        )
        refuse = partial(refuse_without, approvals, await _expert_name(change, row))
        if not only_renamed:
            refuse()
        if wanted is not None:
            row = await _changed(change, row, wanted, timezone, refuse)
        if only_renamed:
            notice = GOES_ON
        else:
            row, notice = await _switched_on(change, row, timezone, connection_ids)
    if before.responsibleUserId != row.responsibleUserId or before.enabledAt is None:
        await forget_failures(before)
    return TeamExpertRoutineSwitchedOn(routine=TeamExpertRoutine.of(row), notice=notice)


async def _expert_name(
    change: TeamExpertChange, row: prisma.models.ExpertRoutine
) -> str:
    return (await change.expert(str(row.expertId))).name


async def _switched_on(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    timezone: str,
    connection_ids: list[str] | None,
) -> tuple[prisma.models.ExpertRoutine, str]:
    """The routine on, with the caller, who is in *timezone*, responsible for it, and
    what they should know. Its runs may use *connection_ids*; None keeps what it had."""
    if row.asks:
        raise RoutineUnansweredAsksError(
            f"'{row.title}' needs answers before it can run: " + "; ".join(row.asks)
        )
    runs_in = row.timezone or timezone
    crons = _times(row.crons, change.standing.team_id, row.key or row.id, runs_in)
    if row.runAt is not None:
        _future(row.runAt)
    elif not crons:
        raise ValueError("Say when it runs first.")
    given = await _given(change.tx, change.standing, str(row.expertId), timezone)
    if connection_ids is None:
        only = [id for id in row.connectionIds if id in given]
    elif unknown := set(connection_ids) - given.keys():
        raise ValueError(f"{NOT_THE_EXPERTS} (#{', #'.join(sorted(unknown))})")
    else:
        only = sorted(set(connection_ids))
    was = TeamExpertRoutine.of(row)
    if (
        not was.enabled
        or was.responsible_user_id != change.user_id
        or only != row.connectionIds
    ):
        data: ExpertRoutineUpdateInput = {
            "crons": crons,
            "timezone": runs_in if crons else None,
            "enabledAt": datetime.now(UTC),
            "firedAt": None,
            "connectionIds": only,
            "Responsible": {"connect": {"id": change.user_id}},
            # From here on a new roster no longer rewords it, on or off.
            "customizedAt": row.customizedAt or datetime.now(UTC),
        }
        if not was.enabled:
            data["nextRunAt"] = next_run(crons, row.runAt, runs_in)
        row = await _write(change, row, data)
        await change.record(
            "TEAM_EXPERT_ROUTINE_SWITCHED_ON",
            str(row.expertId),
            routineId=row.id,
            connectionIds=only,
        )
    return row, await _notice(change, row, timezone)


async def switch_team_routine_off(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
) -> TeamExpertRoutine:
    """Switch the routine off. What it does and when stays, to switch on again.

    Raises:
        NotFoundError: no such team, expert or routine, or *user_id* may not see it.
        NotAuthorizedError: they may not stop the team's experts.
    """
    async with changing_team_experts(
        user_id, organization_id, team_id, "stop"
    ) as change:
        row = await _locked_routine(change, expert_id, routine_id)
        before = row
        # One its failures switched off still has somebody responsible, who could resume
        # it; this ends that too.
        if row.enabledAt is None and row.responsibleUserId is None:
            return _seen_by(change.standing, row)
        off: ExpertRoutineUpdateInput = {
            "enabledAt": None,
            "nextRunAt": None,
            "Responsible": {"disconnect": True},
        }
        row = await _write(change, row, off)
        await change.record(
            "TEAM_EXPERT_ROUTINE_SWITCHED_OFF", expert_id, routineId=routine_id
        )
    await forget_failures(before)
    return _seen_by(change.standing, row)


async def remove_team_routine(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
    version: str | None = None,
) -> None:
    """Remove the routine for good. *version* is the one they were shown, if the caller
    knows it.

    Raises:
        RoutineChangedError: it isn't that version any more.
        NotFoundError: no such team, expert or routine, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await _locked_routine(change, expert_id, routine_id)
        _refuse_if_changed_since(version, row)
        await change.tx.expertroutine.delete(where={"id": row.id})
        await change.record(
            "TEAM_EXPERT_ROUTINE_REMOVED",
            expert_id,
            routineId=routine_id,
            **({_ROSTER_KEY: row.key} if row.key else {}),
        )
    await forget_failures(row)


async def install_roster_routines(expert_id: str, template_id: str) -> list[str]:
    """Give the expert those of its template's routines it doesn't have, switched off,
    but for those somebody removed from it. The titles of those that failed: all of
    them, or none.

    Holds the expert's row, as every change to its routines does, so none is removed or
    added by another setup in between."""
    missing: list[prisma.models.ExpertRoutine] = []
    try:
        async with transaction() as tx:
            await query_raw_with_schema(
                'SELECT 1 FROM {schema_prefix}"Expert" WHERE "id" = $1 FOR UPDATE',
                expert_id,
                client=tx,
            )
            rows = await tx.expertroutine.find_many(
                where={"expertId": {"in": [expert_id, template_id]}},
                order=[{"createdAt": "asc"}, {"id": "asc"}],
            )
            settled = {row.key for row in rows if row.expertId == expert_id}
            settled |= await _removed_roster_routines(tx, expert_id)
            missing += [
                row
                for row in rows
                if row.expertId == template_id and row.key not in settled
            ]
            now = datetime.now(UTC)
            for place, offer in enumerate(missing):
                data: ExpertRoutineCreateInput = {
                    "expertId": expert_id,
                    # Listed in the roster's order, which one step's rows don't keep.
                    "createdAt": now + timedelta(milliseconds=place),
                    "key": offer.key,
                    "title": offer.title,
                    "prompt": offer.prompt,
                    "crons": offer.crons,
                    "asks": offer.asks,
                    "sessionMode": ExpertRoutineSession.FRESH,
                    "source": ExpertRoutineSource.TEMPLATE,
                }
                await tx.expertroutine.create(data=data)
    except Exception:
        # The expert is still worth having without its offers.
        logger.exception(f"Failed to install the routines of team expert #{expert_id}")
        return [offer.title for offer in missing] or [ITS_ROUTINES]
    return []


async def _removed_roster_routines(tx: Prisma, expert_id: str) -> set[str]:
    """The keys of the roster's routines that somebody removed from the expert."""
    rows = await tx.auditlog.find_many(
        where={
            "entityType": "Expert",
            "entityId": expert_id,
            "action": "TEAM_EXPERT_ROUTINE_REMOVED",
        }
    )
    details = [row.afterJson for row in rows if isinstance(row.afterJson, dict)]
    return {str(d[_ROSTER_KEY]) for d in details if d.get(_ROSTER_KEY)}


_ROSTER_KEY = "rosterKey"


async def _locked_routine(
    change: TeamExpertChange, expert_id: str, routine_id: str
) -> prisma.models.ExpertRoutine:
    """The routine of the team's expert, which stays as it is read until the change
    is done: a new roster, which writes the row alone, waits too."""
    await change.lock_expert(expert_id)
    await query_raw_with_schema(
        'SELECT 1 FROM {schema_prefix}"ExpertRoutine" '
        'WHERE "id" = $1 AND "expertId" = $2 FOR UPDATE',
        routine_id,
        expert_id,
        client=change.tx,
    )
    row = await change.tx.expertroutine.find_first(
        where={"id": routine_id, "expertId": expert_id}
    )
    if row is None:
        raise RoutineNotFoundError(ROUTINE_NOT_FOUND)
    return row


def _is_saved(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    wanted: ChangeTeamExpertRoutineRequest,
    timezone: str,
) -> bool:
    """Whether the routine is as *wanted* leaves it, for the caller too."""
    try:
        stored = _as_stored(change, row, wanted, timezone)
    except ValueError:
        return False
    # As the change leaves it: on, it is the caller's; off, nobody else's, and one that
    # is off keeps who was responsible as it was paused.
    nobodys = row.responsibleUserId is None and not TeamExpertRoutine.of(row).enabled
    theirs = nobodys or row.responsibleUserId == change.user_id
    return (
        bool(stored)
        and row.model_dump(include=set(stored)) == stored
        and (wanted.only_renames or (theirs and not row.asks))
    )


def _as_stored(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    wanted: ChangeTeamExpertRoutineRequest,
    timezone: str,
) -> ExpertRoutineUpdateInput:
    """What *wanted* names, as the routine's row keeps it: a change writes this, and the
    same one sent again is known by it."""
    data: ExpertRoutineUpdateInput = {}
    if wanted.title is not None:
        data["title"] = wanted.title
    if wanted.prompt is not None:
        data["prompt"] = wanted.prompt
    if wanted.crons is not None:
        seed = change.standing.team_id
        data["crons"] = _times(wanted.crons, seed, row.key or row.id, timezone)
        data["timezone"] = timezone
        data["runAt"] = None
    if wanted.run_at is not None:
        data["crons"] = []
        data["timezone"] = None
        # The column keeps milliseconds.
        at = wanted.run_at
        data["runAt"] = at.replace(microsecond=at.microsecond // 1000 * 1000)
    return data


def _refuse_if_changed_since(
    version: str | None, row: prisma.models.ExpertRoutine
) -> None:
    """Refuse what was decided on another *version* of the locked routine. None says
    nothing about it."""
    if version not in (None, TeamExpertRoutine.of(row).version):
        raise RoutineChangedError()


async def _write(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    data: ExpertRoutineUpdateInput,
) -> prisma.models.ExpertRoutine:
    updated = await change.tx.expertroutine.update(where={"id": row.id}, data=data)
    if updated is None:
        raise RoutineNotFoundError(ROUTINE_NOT_FOUND)
    return updated


def _seen_by(
    standing: TeamExpertStanding, row: prisma.models.ExpertRoutine
) -> TeamExpertRoutine:
    """Without its connections for someone outside the team, who isn't told which the
    expert has either."""
    routine = TeamExpertRoutine.of(row)
    if standing.access is ExpertAccess.VIEW:
        return routine.model_copy(update={"connection_ids": None})
    return routine


async def _given(
    client: Prisma, standing: TeamExpertStanding, expert_id: str, timezone: str
) -> dict[str, str]:
    """The expert's connections by id, each with the name it has for somebody in
    *timezone*."""
    grants = await client.expertcredential.find_many(where={"expertId": expert_id})
    place = ConnectionPlace(
        organization_id=standing.organization_id, team_id=standing.team_id
    )
    return connection_names(
        await granted_rows(place, [g.credentialId for g in grants], client),
        timezone,
    )


async def _notice(
    change: TeamExpertChange, row: prisma.models.ExpertRoutine, timezone: str
) -> str:
    """What whoever is responsible for the routine from now on, and is in *timezone*,
    should know."""
    expert = await change.expert(str(row.expertId))
    notices = await _notices(change.tx, change.standing, expert, [row], timezone)
    return notices[row.id]


async def _notices(
    client: Prisma,
    standing: TeamExpertStanding,
    expert: prisma.models.Expert,
    rows: list[prisma.models.ExpertRoutine],
    timezone: str,
) -> dict[str, str]:
    """The same for each of the expert's routines, by its id, for somebody in *timezone*
    who can become responsible for it."""
    if not standing.may_manage or not rows:
        return {}
    given = await _given(client, standing, expert.id, timezone)
    organization = await client.organization.find_unique_or_raise(
        where={"id": standing.organization_id}
    )
    return {row.id: _what_to_know(row, given, expert, organization) for row in rows}


def _what_to_know(
    row: prisma.models.ExpertRoutine,
    given: dict[str, str],
    expert: prisma.models.Expert,
    organization: prisma.models.Organization,
) -> str:
    # The frontend shows one sentence to a line. It knows where one begins by its
    # first word (`splitNotice` in services/experts/routine-notice.ts): give it any
    # other than It, Before, After, An and Its.
    called = Counter(given[id] for id in row.connectionIds if id in given)
    uses = [
        name if times == 1 else f"{times} connections called {name}"
        for name, times in called.items()
    ]
    opens = addresses_in(row.prompt)
    return (
        f"It runs on your usage in {organization.name}, and everyone in the team who "
        f"can work with {expert.name} can read its runs. It reads and writes its "
        "result, and sends or changes nothing. "
        + (
            f"It may use {', '.join(uses)}. Before it uses these connections it may "
            "search the web and open pages. After that it can ask each one anything, "
            "also with what it read in the others. Its connections that search or look "
            "things up on the web, open pages or ask a model are closed from then on, "
            "like the web itself."
            if uses
            else "It may use no connection."
        )
        + (f" Its instructions let it open {', '.join(opens)}." if opens else "")
    )


async def _timezone(user_id: str) -> str:
    user = await get_user_by_id(user_id)
    return get_user_timezone_or_utc(user.timezone if user else None)


def _times(crons: list[str], team_id: str, key: str, timezone: str) -> list[str]:
    """*crons* with the minute picked where one leaves it open, each checked."""
    spread = spread_crons(crons, seed=f"{team_id}:{key}")
    if _too_often([validate_cron(cron, timezone) for cron in spread]):
        raise ValueError(TOO_OFTEN)
    return spread


def _too_often(times: list[CronTrigger]) -> bool:
    """Whether two runs come closer than the shortest interval, in the eight days, a
    week and the night after it, that begin with the first run of each of *times*. Two
    that meet only later are kept apart as they are claimed (`team_routine_runs`)."""
    now = datetime.now(UTC)
    runs: list[datetime] = []
    for each in times:
        last, at = None, each.get_next_fire_time(None, now)
        until = (at or now) + timedelta(days=8)
        while at is not None and at < until:
            if last is not None and at - last < SHORTEST_INTERVAL:
                return True
            runs.append(at)
            last, at = at, each.get_next_fire_time(at, at)
    runs.sort()
    return any(b - a < SHORTEST_INTERVAL for a, b in pairwise(runs))


def _future(at: datetime) -> datetime:
    if at <= datetime.now(UTC):
        raise RoutineTimePassedError()
    return at
