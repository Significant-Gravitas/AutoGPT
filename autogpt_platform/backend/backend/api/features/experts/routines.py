"""Standing work done unattended: the lifecycle of ExpertRoutine.

A routine is a prompt on a cadence that fires as a copilot turn.
``schedule_followup`` is the primitive underneath; this module owns the durable
record around it — the cadence, the thread, how far it may reach, and whether
it is switched on. An expert owns routines, and so does the account itself:
Otto is the platform's default assistant rather than a row in ``Expert``, so
its standing work hangs off the owner directly.

Four rules run through everything here:

* **A seeded routine arrives off.** Hiring copies the template's proposals with
  no scheduler job at all, so a routine nobody asked for costs nothing and
  fires nothing. Off is the absence of a job, not a paused one.
* **A seeded routine reaches nothing.** Until its owner says otherwise, a
  ``TEMPLATE`` routine's fire-time turn is refused every tool that carries a
  credential outward, so it can read, think, and write to its own thread and no
  further. That is the rule ``PreloadSeed.cron`` states for preloads, made
  enforceable.
* **An owner's own routine is not a template.** A routine dictated in the
  owner's chat has no third party in its prompt, so it runs with the reach
  ``schedule_followup`` has always had. Muting it would buy nothing: the same
  words typed into the same chat already run unmuted.
* **Switching one on resolves it.** The template ships a proposal; the owner's
  answers become the prompt and the cadence that actually run, and from then on
  the row is theirs.

The scheduler side — the jobs themselves, the ``H`` minute, and the writes a
firing turn makes back to the row — lives in ``routine_jobs``.
"""

import logging
from datetime import datetime, timezone

import prisma
import prisma.enums
import prisma.models
import prisma.types
from prisma.errors import UniqueViolationError
from pydantic import ValidationError

from backend.api.features.experts.models import MAX_ROUTINE_CRONS, ExpertRoutine
from backend.api.features.experts.routine_jobs import (
    LOST_FILTER,
    create_routine_schedules,
    delete_routine_schedules,
    listed_jobs_permissions,
    spread_crons,
    stored_filter,
)
from backend.api.features.experts.routine_scope import (
    personal_owner_where,
    personal_routine_scope,
    saved_personal_org,
    validate_personal_session,
)
from backend.copilot.credential_selection import CredentialPin, CredentialPins
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.scheduled_chats.forget import forget_routine
from backend.data.expert_access import owned_rows_where
from backend.data.keyed_writes import created_once
from backend.data.scoped_writes import checked_writes, refuse_without_access
from backend.data.user import get_user_by_id
from backend.util.clients import get_scheduler_client
from backend.util.cron import validate_cron
from backend.util.exceptions import (
    NotFoundError,
    RoutineChangingError,
    RoutineNotFoundError,
    RoutineUnansweredAsksError,
)
from backend.util.timezone_utils import get_user_timezone_or_utc

logger = logging.getLogger(__name__)

# Passes a delete makes at a routine whose jobs keep changing under it.
_DELETE_ATTEMPTS = 3
_ENABLE_ATTEMPTS = 3


async def to_model(row: prisma.models.ExpertRoutine) -> ExpertRoutine:
    org_id = await saved_personal_org(row)
    team_id = None
    if org_id is not None and row.userId is not None:
        _, team_id = await personal_routine_scope(row.userId, org_id)
    return ExpertRoutine(
        user_id=row.userId,
        organization_id=org_id,
        team_id=team_id,
        id=row.id,
        expert_id=row.expertId,
        key=row.key,
        title=row.title,
        prompt=row.prompt,
        crons=row.crons,
        run_at=row.runAt,
        asks=row.asks,
        # ``str``, not ``.value``: the generated type says StrEnum but Prisma
        # hydrates a row with a plain string, so ``.value`` type-checks and then
        # raises. StrEnum subclasses str, so this is right for both.
        session_mode=str(row.sessionMode),
        session_id=row.sessionId,
        source=str(row.source),
        # A spent one-shot is not on. Its row outlives its job so it can still
        # be listed and counted, and without this it would keep describing
        # itself as scheduled long after the only thing it did was happen.
        enabled=row.enabledAt is not None and row.firedAt is None,
        customized=row.customizedAt is not None,
        grants_credentials=row.grantsCredentials,
        credential_pins=_credential_pins(row.credentialPins),
        schedule_ids=list(row.scheduleIds),
    )


UNREADABLE_PIN = CredentialPin(
    id="unreadable-pin", title="a saved account choice that could not be read"
)
"""Stands in for a stored pin that no longer parses. No account has its id, so
the provider's steps fail naming the lost pin instead of running unpinned on
whichever account comes first, the silent switch a pin exists to prevent."""


def _credential_pins(raw: object) -> CredentialPins:
    """Read the stored pins. An entry that no longer parses still pins its
    provider, to ``UNREADABLE_PIN``: the routine loads and its other steps
    run, while that provider's steps stop until the owner picks an account
    again."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.error("Ignoring unreadable credential pins %r", type(raw).__name__)
        return {}
    pins: CredentialPins = {}
    for provider, value in raw.items():
        try:
            pins[str(provider)] = CredentialPin.model_validate(value)
        except ValidationError:
            logger.warning("Unreadable credential pin for %s; its steps stop", provider)
            pins[str(provider)] = UNREADABLE_PIN
    return pins


async def get_routine(
    routine_id: str,
    *,
    user_id: str | None = None,
    expert_id: str | None = None,
    organization_id: str | None = None,
) -> ExpertRoutine | None:
    """Load one routine by id: trusted worker provenance, or an explicitly
    scoped owner's record.

    Unscoped (no ``user_id``) on purpose for the fire path: the caller is the
    scheduler dispatching a job it already persisted, and the job's own
    ``user_id`` is what every ownership check downstream runs against. A
    caller acting for a user passes the owner and organization, which goes
    through ``_owned_routine``.
    """
    if user_id is not None:
        try:
            row = await _owned_routine(user_id, expert_id, routine_id, organization_id)
        except RoutineNotFoundError:
            return None
    else:
        row = await prisma.models.ExpertRoutine.prisma().find_unique(
            where={"id": routine_id}
        )
    return await to_model(row) if row is not None else None


async def install_routines(
    expert_id: str, template_routines: list[prisma.models.ExpertRoutine]
) -> list[str]:
    """Copy a template's routine proposals onto a new hire, all switched off.

    Deliberately creates no scheduler jobs: a cadence that fires unattended
    from the day of hire is a much bigger promise than a skill, and nobody has
    made it yet. The rows exist so the expert can offer them on its first turn.
    Returns the titles that failed to install.
    """
    failed: list[str] = []
    for routine in template_routines:
        data: prisma.types.ExpertRoutineCreateInput = {
            "expertId": expert_id,
            "key": routine.key,
            "title": routine.title,
            "prompt": routine.prompt,
            "crons": routine.crons,
            "asks": routine.asks,
            "sessionMode": routine.sessionMode,
            # Spelled out rather than left to the column default: this is the
            # line that decides a hired routine reaches nothing, and a default
            # is a thing somebody edits without reading what it was holding up.
            "source": prisma.enums.ExpertRoutineSource.TEMPLATE,
        }
        try:
            await prisma.models.ExpertRoutine.prisma().create(data=data)
        except UniqueViolationError:
            # Another setup of the same hire got there first: it is installed.
            logger.info(f"Expert #{expert_id} has routine {routine.key!r} already")
        except Exception:
            # Honest partial hire, same as a failed preload: the expert is
            # still worth having without one of its offers.
            logger.exception(
                f"Failed to install routine {routine.key!r} on expert #{expert_id}"
            )
            failed.append(routine.title)
    return failed


async def list_routines(
    user_id: str, expert_id: str | None = None, *, organization_id: str | None = None
) -> list[ExpertRoutine]:
    """One owner's routines: an expert's, or the account's own when *expert_id*
    is None."""
    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where=await _owner_where(user_id, expert_id, organization_id),
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    return [await to_model(row) for row in rows]


async def enable_routine(
    user_id: str,
    expert_id: str | None,
    routine_id: str,
    *,
    prompt: str | None = None,
    crons: list[str] | None = None,
    run_at: datetime | None = None,
    session_mode: str | None = None,
    pinned_session_id: str | None = None,
    grants_credentials: bool | None = None,
    credential_pins: CredentialPins | None = None,
    organization_id: str | None = None,
    permissions: CopilotPermissions | None = None,
) -> ExpertRoutine:
    """Switch a routine on, resolving the proposal into what actually runs.

    *prompt*, *crons* and *run_at* are the owner's answers. Passing any of them
    marks the row customized, which takes it out of reach of every later roster
    edit — from here on what this routine does is the owner's, not the
    template's.

    *session_mode* rewrites the row, not just its ``sessionId``: a row whose
    mode still read THREAD while its id pointed at a real chat fired correctly
    by luck and described itself wrongly everywhere else — in the tool's
    confirmation, in the context block, and in any UI reading the row.

    *permissions* is the filter of the turn switching it on, which every fire
    runs under; without one, jobs it replaces pass theirs on, and with no jobs
    the filter stored on the row applies. Whichever wins is stored again.

    Creates one scheduler job per cron, or exactly one for a ``run_at``. A
    partial failure leaves nothing behind: a routine that fires at 08:30 but
    not at 13:00 is a quieter lie than one that does not fire at all.

    A change that lands between reading the row and writing it, such as an
    edit in chat, is never written over: the switch starts again from the row
    as it now stands, and gives up with ``RoutineChangingError`` when it keeps
    changing.
    """
    for _ in range(_ENABLE_ATTEMPTS):
        row = await _owned_routine(user_id, expert_id, routine_id, organization_id)
        updated = await _enable_as_read(
            user_id,
            expert_id,
            row,
            prompt=prompt,
            crons=crons,
            run_at=run_at,
            session_mode=session_mode,
            pinned_session_id=pinned_session_id,
            grants_credentials=grants_credentials,
            credential_pins=credential_pins,
            permissions=permissions,
        )
        if updated is not None:
            return await to_model(updated)
    raise RoutineChangingError(routine_id)


async def _enable_as_read(
    user_id: str,
    expert_id: str | None,
    row: prisma.models.ExpertRoutine,
    *,
    prompt: str | None,
    crons: list[str] | None,
    run_at: datetime | None,
    session_mode: str | None,
    pinned_session_id: str | None,
    grants_credentials: bool | None,
    credential_pins: CredentialPins | None,
    permissions: CopilotPermissions | None,
) -> prisma.models.ExpertRoutine | None:
    """One try of `enable_routine`, from *row* as read. None, with the jobs it
    made dropped, when the row changed or went meanwhile."""
    resolved_prompt = prompt or row.prompt
    customized = prompt is not None or crons is not None or run_at is not None
    # ``customizedAt``, not just this call: the asks are answered once, and the
    # answers live in the row from then on. Reading only the current call meant
    # a routine that was set up, run, and switched off could never be switched
    # back on — its questions are still listed, and the owner has no way to
    # answer them a second time.
    if row.asks and not customized and row.customizedAt is None:
        raise RoutineUnansweredAsksError(
            f"'{row.title}' needs answers before it can run: " + "; ".join(row.asks)
        )

    user = await get_user_by_id(user_id)
    user_timezone = get_user_timezone_or_utc(user.timezone if user else None)

    # Naming either one switches the routine to that shape, so an owner can
    # turn "every morning" into "once, tomorrow" without deleting anything.
    # Naming neither keeps whatever the row already holds.
    if crons is not None and run_at is not None:
        raise ValueError("Give a cadence or a single time, not both.")
    if crons is not None:
        source_crons, resolved_run_at = crons, None
    elif run_at is not None:
        source_crons, resolved_run_at = [], run_at
    else:
        source_crons, resolved_run_at = list(row.crons), row.runAt

    # Resolved on every path, so an ``H`` that reaches here from the template
    # or straight back from the model never gets as far as APScheduler, which
    # has no idea what it means.
    _check_cron_count(source_crons)
    resolved_crons = spread_crons(source_crons, seed=f"{user_id}:{row.key or row.id}")
    if bool(resolved_crons) == (resolved_run_at is not None):
        raise ValueError(
            "A routine runs either on a cadence or once at a time, not both "
            "and not neither."
        )
    for cron in resolved_crons:
        validate_cron(cron, user_timezone)
    # A spent one-shot switched on again needs a new time: re-arming it at the
    # old one would either fire immediately or never, and neither is a thing
    # the owner asked for.
    if resolved_run_at is not None and resolved_run_at <= datetime.now(timezone.utc):
        raise ValueError("That time has already passed; give a future one.")

    mode = _session_mode(session_mode or str(row.sessionMode))
    # Only PINNED names a session up front. THREAD leaves it null for the first
    # fire to mint; FRESH leaves it null for good.
    pinned = (
        (pinned_session_id or row.sessionId)
        if mode == prisma.enums.ExpertRoutineSession.PINNED
        else None
    )
    if mode == prisma.enums.ExpertRoutineSession.PINNED and not pinned:
        # The scheduler reads a null session as "fire into a fresh chat", so
        # without this the row would say PINNED and behave like FRESH. The tool
        # always supplies one; this closes the RPC path, which does not.
        raise ValueError("A PINNED routine needs the chat it should fire into.")
    saved_org = await saved_personal_org(row)
    if saved_org is not None:
        await personal_routine_scope(user_id, saved_org, "create")
        await validate_personal_session(user_id, saved_org, pinned)
    # A THREAD routine that stays one keeps the thread its first fire minted,
    # through a new cadence or prompt: its jobs name no chat, since each fire
    # reads the row's, so the row is what has to keep it.
    thread = (
        row.sessionId
        if mode == prisma.enums.ExpertRoutineSession.THREAD
        and row.sessionMode == prisma.enums.ExpertRoutineSession.THREAD
        else None
    )
    # Its jobs are made before its check, under none of the scope's locks. A
    # plain check first, with no lock: of the scope the call names, then of
    # the routine's own (an expert's routine has none), so a caller whose
    # access is already gone makes no job. One lost after this is caught by
    # the check around the row's write, and the jobs are dropped.
    await refuse_without_access(user_id, saved_org, None, "create")
    schedule_ids, resolved_permissions = await create_routine_schedules(
        user_id=user_id,
        expert_id=expert_id,
        row=row,
        prompt=resolved_prompt,
        crons=resolved_crons,
        run_at=resolved_run_at,
        session_id=pinned,
        user_timezone=user_timezone,
        replaces=list(row.scheduleIds),
        permissions=permissions,
    )
    now = datetime.now(timezone.utc)
    data: prisma.types.ExpertRoutineUpdateManyMutationInput = {
        "prompt": resolved_prompt,
        "crons": resolved_crons,
        "runAt": resolved_run_at,
        "scheduleIds": schedule_ids,
        "sessionMode": mode,
        "sessionId": pinned or thread,
        "enabledAt": now,
        # Re-arming a spent one-shot makes it pending again; leaving the old
        # stamp would enable a row that still reads as already run.
        "firedAt": None,
        "permissions": stored_filter(resolved_permissions),
    }
    # ``None`` means "leave the grant as it is", which is what an owner
    # adjusting a cadence expects. Only an explicit answer moves it, in either
    # direction, so a rewording never quietly widens what a routine can touch.
    if grants_credentials is not None:
        data["grantsCredentials"] = grants_credentials
    # Same rule for the accounts it runs on: ``None`` keeps the ones chosen
    # when it was set up.
    if credential_pins is not None:
        data["credentialPins"] = _pins_json(credential_pins)
    if customized:
        data["customizedAt"] = now
    try:
        # Checked where it writes (`checked_writes`): a refusal here, the
        # caller's access gone since, drops the jobs below like any failure.
        async with checked_writes(user_id, saved_org, None, "create"):
            # Every switch rewrites the job list, every edit stamps
            # ``customizedAt``, and a first run saves its chat.
            written = await prisma.models.ExpertRoutine.prisma().update_many(
                where={
                    "id": row.id,
                    "scheduleIds": {"equals": list(row.scheduleIds)},
                    "customizedAt": row.customizedAt,
                    "sessionId": row.sessionId,
                },
                data=data,
            )
            updated = (
                await prisma.models.ExpertRoutine.prisma().find_unique(
                    where={"id": row.id}
                )
                if written
                else None
            )
    except Exception:
        # The jobs exist and nothing records them, so they would fire forever
        # with no row able to name or remove them. Undo them and leave the
        # caller in the state they started in.
        await _drop_schedules(user_id, schedule_ids)
        raise
    if updated is None:
        await _drop_schedules(user_id, schedule_ids)
        return None
    # Switching on a routine that was already on is how a cadence gets changed,
    # and its old jobs are still armed. Cleared last, and only once the row
    # names the new ones: a failure here leaves an extra run to explain, while
    # clearing first would leave a routine that says it is running and is not.
    await delete_routine_schedules(user_id, row)
    return updated


def _pins_json(pins: CredentialPins) -> prisma.Json:
    return prisma.Json({provider: pin.model_dump() for provider, pin in pins.items()})


def _session_mode(value: str) -> prisma.enums.ExpertRoutineSession:
    """Parse a mode name, defaulting to THREAD rather than raising.

    The value arrives as a model argument, and a typo should give the routine
    its own thread — the safe, memory-keeping default — rather than fail a call
    the owner has already agreed to.
    """
    try:
        return prisma.enums.ExpertRoutineSession(value.upper())
    except ValueError:
        logger.warning("Unknown routine session mode %r; using THREAD", value)
        return prisma.enums.ExpertRoutineSession.THREAD


async def create_routine(
    user_id: str,
    expert_id: str | None,
    *,
    title: str,
    prompt: str,
    crons: list[str] | None = None,
    run_at: datetime | None = None,
    session_mode: str | None = None,
    session_id: str | None = None,
    grants_credentials: bool = True,
    credential_pins: CredentialPins | None = None,
    organization_id: str | None = None,
    routine_id: str | None = None,
) -> ExpertRoutine:
    """Record standing work worked out with the owner in conversation
    (`_create_routine`).

    *routine_id*, minted by the caller once per routine, is the new routine's
    id: a resend of this call, made when its answer was lost, finds the
    routine its first send made and answers with it (`created_once`). That is
    looked up once the owner and the user's access are checked, as for a first
    send, and before a time that has passed since, or the cron count, could
    refuse it."""
    await _owned_owner(user_id, expert_id)
    saved_org = None
    if expert_id is None:
        saved_org, _ = await personal_routine_scope(user_id, organization_id, "create")

    async def made() -> ExpertRoutine | None:
        owner: prisma.types.ExpertRoutineWhereInput = (
            {"userId": user_id, "expertId": None}
            if expert_id is None
            else {"expertId": expert_id, "Expert": {"is": owned_rows_where(user_id)}}
        )
        row = await prisma.models.ExpertRoutine.prisma().find_first(
            where={"id": routine_id, "title": title.strip(), **owner}
        )
        return await to_model(row) if row else None

    async def make() -> ExpertRoutine:
        return await _create_routine(
            user_id,
            expert_id,
            title=title,
            prompt=prompt,
            crons=crons,
            run_at=run_at,
            session_mode=session_mode,
            session_id=session_id,
            grants_credentials=grants_credentials,
            credential_pins=credential_pins,
            saved_org=saved_org,
            routine_id=routine_id,
        )

    return await created_once(routine_id, made, make)


async def _create_routine(
    user_id: str,
    expert_id: str | None,
    *,
    title: str,
    prompt: str,
    crons: list[str] | None,
    run_at: datetime | None,
    session_mode: str | None,
    session_id: str | None,
    grants_credentials: bool,
    credential_pins: CredentialPins | None,
    saved_org: str | None,
    routine_id: str | None,
) -> ExpertRoutine:
    """Record standing work worked out with the owner in conversation, for
    *expert_id*, which the user owns, or, with none, in the user's
    organization *saved_org* (`create_routine` checks both).

    ``key`` stays null: this came from a conversation rather than a roster, so
    nothing syncs it and no roster edit can ever reach it. It is created OFF for
    the same reason a seeded one is — agreeing what a routine should say is not
    agreeing that it should start running, and enabling is a second step the
    owner can still stop.

    ``customizedAt`` is stamped at birth: there was no proposal to resolve, so
    the row is the owner's from its first moment. ``source`` is OWNER for the
    same reason, and that is what lets it run with the reach an ordinary
    follow-up has: the prompt is the owner's own words, typed into their own
    chat. *grants_credentials* still defaults true rather than being assumed,
    so an owner who wants a routine that only reads and drafts can say so.
    """
    if not title.strip() or not prompt.strip():
        raise ValueError("A routine needs a title and a prompt.")
    if bool(crons) == (run_at is not None):
        raise ValueError(
            "A routine runs either on a cadence or once at a time, not both "
            "and not neither."
        )
    if run_at is not None and run_at <= datetime.now(timezone.utc):
        raise ValueError("That time has already passed; give a future one.")
    _check_cron_count(crons or [])
    mode = _session_mode(session_mode or "THREAD")
    data: prisma.types.ExpertRoutineCreateInput = {
        "title": title.strip(),
        "prompt": prompt.strip(),
        "crons": crons or [],
        "runAt": run_at,
        "sessionMode": mode,
        "sessionId": (
            session_id if mode == prisma.enums.ExpertRoutineSession.PINNED else None
        ),
        "source": prisma.enums.ExpertRoutineSource.OWNER,
        "grantsCredentials": grants_credentials,
        "customizedAt": datetime.now(timezone.utc),
    }
    if credential_pins:
        data["credentialPins"] = _pins_json(credential_pins)
    if routine_id is not None:
        data["id"] = routine_id
    if expert_id is None:
        data["userId"] = user_id
        data["organizationId"] = saved_org
        if saved_org is not None:
            await validate_personal_session(user_id, saved_org, data["sessionId"])
    else:
        data["expertId"] = expert_id
    created = await prisma.models.ExpertRoutine.prisma().create(data=data)
    return await to_model(created)


async def disable_routine(
    user_id: str,
    expert_id: str | None,
    routine_id: str,
    *,
    organization_id: str | None = None,
) -> ExpertRoutine:
    """Switch a routine off, deleting its jobs but keeping the row.

    The resolved prompt and cadence survive, so switching it back on later
    restores what the owner set up rather than reverting to the proposal.

    The row is written first, checked where it writes (`checked_writes`), and
    its jobs deleted after, under none of the scope's locks: a refusal leaves
    the routine on, jobs and all. Deleting them is best effort; a job that
    outlives it finds the routine off when it fires, and is removed then.
    """
    row = await _owned_routine(user_id, expert_id, routine_id, organization_id)
    saved_org = await saved_personal_org(row)
    if saved_org is not None:
        await personal_routine_scope(user_id, saved_org, "create")
    row, filter_lost = await _keep_job_filter(
        user_id, expert_id, routine_id, row, organization_id
    )
    data: prisma.types.ExpertRoutineUpdateInput = {
        "scheduleIds": [],
        "enabledAt": None,
        "pausedByExpertArchive": False,
    }
    if filter_lost:
        # Written whatever the row holds: it only makes the routine stricter,
        # refusing a switch-on from the app rather than running one with no
        # filter. The row is written before any job goes, so a switch-off
        # that fails here leaves the jobs, and their filter, for a retry.
        data["permissions"] = prisma.Json(LOST_FILTER)
    async with checked_writes(user_id, saved_org, None, "create"):
        updated = await prisma.models.ExpertRoutine.prisma().update(
            where={"id": row.id}, data=data
        )
    if updated is None:
        raise RoutineNotFoundError(routine_id)
    # `delete_routine_schedules` logs a job it can't delete and goes on; this
    # catches what fails before that, such as the scheduler being unreachable.
    try:
        await delete_routine_schedules(user_id, row)
    except Exception:
        logger.warning(
            "Could not delete the jobs of switched-off routine %s; each is "
            "removed when it fires",
            row.id,
            exc_info=True,
        )
    # Switched off is no longer paused for failing: its jobs are gone. The
    # routine is off whatever this does, so a failure is logged, not raised;
    # a streak left behind ends on its first run once switched back on.
    try:
        await forget_routine(user_id, row.id)
    except Exception:
        logger.warning(
            "Could not clear the failure streak of switched-off routine %s",
            row.id,
            exc_info=True,
        )
    return await to_model(updated)


async def _keep_job_filter(
    user_id: str,
    expert_id: str | None,
    routine_id: str,
    row: prisma.models.ExpertRoutine,
    organization_id: str | None,
) -> tuple[prisma.models.ExpertRoutine, bool]:
    """Copy the filter of a routine switched on before the row kept one from
    its jobs onto the row, before switching it off deletes them. Returns the
    row as last read, and whether the filter was lost.

    The jobs hold the only copy, and switching back on from the app passes
    none. The copy is saved only while the row still names the jobs it came
    from: a switch-on landing in between stored its own, newer filter, and a
    job dropping itself changes the list, so the row is read again.

    Only a row that never stored a filter needs this: a switch-on with none
    stores ``NO_FILTER``. Switching off always goes ahead. When the copy can't
    be made, because the scheduler can't be listed or the row keeps changing,
    the filter is lost, and the caller stores ``LOST_FILTER`` with the
    switch-off so a later switch-on that brings no filter of its own is
    refused rather than run with none. One that brings a filter replaces the
    marker.
    """
    # Set once a copy misses: the filter was on the jobs read, so a row read
    # again with no jobs left (they dropped themselves) has lost it.
    missed = False
    for _ in range(_DELETE_ATTEMPTS):
        if row.permissions is not None:
            return row, False
        if not row.scheduleIds:
            return row, missed
        try:
            found, kept = await listed_jobs_permissions(user_id, list(row.scheduleIds))
        except Exception:
            logger.warning(
                "Could not list the jobs of routine %s for their tool filter; "
                "switching it off with the filter marked lost",
                row.id,
                exc_info=True,
            )
            return row, True
        if kept is None:
            # Jobs still scheduled with no filter ran with none. None left means
            # the filter went with jobs that removed themselves before the row
            # dropped their ids.
            return row, not found
        if await _save_filter_if_unchanged(
            row, prisma.Json(kept.model_dump(mode="json"))
        ):
            return row, False
        missed = True
        row = await _owned_routine(user_id, expert_id, routine_id, organization_id)
    if row.permissions is not None:
        return row, False
    logger.warning(
        "Routine %s kept changing while its tool filter was saved; "
        "switching it off with the filter marked lost",
        row.id,
    )
    return row, True


async def _save_filter_if_unchanged(
    row: prisma.models.ExpertRoutine, permissions: prisma.Json
) -> bool:
    """Store *permissions* on the row while it still names the jobs read.

    Prisma's Python client can't match a NULL Json column, which is what a
    row switched on before it stored a filter holds, so the job list stands
    in for it: every switch-on writes its new jobs and its filter in one
    update, so a row that still names the jobs read still holds the filter
    read.
    """
    saved = await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": row.id, "scheduleIds": {"equals": list(row.scheduleIds)}},
        data={"permissions": permissions},
    )
    return saved > 0


async def get_owned_routine(
    user_id: str,
    expert_id: str | None,
    routine_id: str,
    *,
    organization_id: str | None = None,
) -> ExpertRoutine:
    """One of the owner's routines; ``RoutineNotFoundError`` for anyone else's."""
    return await to_model(
        await _owned_routine(user_id, expert_id, routine_id, organization_id)
    )


async def delete_routine(
    user_id: str,
    expert_id: str | None,
    routine_id: str,
    *,
    organization_id: str | None = None,
) -> None:
    """Remove a routine for good: its jobs first, then the row.

    Unlike switching it off, no row is left for the fire-time lookup to
    reconcile a job against, so a job that can't be deleted stops the delete
    instead; trying again finishes it. A switch landing mid-delete rewrites
    the row's jobs, so the row goes only while it still names the jobs just
    removed; otherwise the next pass removes the new ones.
    """
    for _ in range(_DELETE_ATTEMPTS):
        row = await _owned_routine(user_id, expert_id, routine_id, organization_id)
        saved_org, team_id = await saved_personal_org(row), None
        if saved_org is not None:
            _, team_id = await personal_routine_scope(user_id, saved_org, "delete")
        scheduler = get_scheduler_client()
        for schedule_id in row.scheduleIds:
            try:
                await scheduler.delete_schedule(schedule_id, user_id=user_id)
            except NotFoundError:
                pass  # already gone, which is what the delete wants
        # Checked again where the row goes: access can end while its jobs do.
        async with checked_writes(user_id, saved_org, team_id, "delete"):
            removed = await prisma.models.ExpertRoutine.prisma().delete_many(
                where={"id": row.id, "scheduleIds": {"equals": list(row.scheduleIds)}}
            )
        if removed:
            break
    else:
        raise RoutineChangingError(routine_id)
    try:
        await forget_routine(user_id, row.id)
    except Exception:
        logger.warning(
            "Could not clear the failure streak of deleted routine %s",
            row.id,
            exc_info=True,
        )


async def _drop_schedules(user_id: str, schedule_ids: list[str]) -> None:
    """Remove jobs that were created for a row write that never landed."""
    scheduler = get_scheduler_client()
    for schedule_id in schedule_ids:
        try:
            await scheduler.delete_schedule(schedule_id, user_id=user_id)
        except Exception as e:
            logger.warning(
                f"Leaked routine schedule #{schedule_id} after a failed "
                f"enable write: {type(e).__name__}: {e}"
            )


async def _owner_where(
    user_id: str, expert_id: str | None, organization_id: str | None = None
) -> prisma.types.ExpertRoutineWhereInput:
    """The one place that says what "yours" means for a routine.

    An expert's routines are reached through the expert, so the owner check is
    the join and an archived or template expert has none. The account's own are
    reached directly, and ``expertId: None`` is load-bearing: without it this
    would also match every routine belonging to every expert the user owns.
    """
    if expert_id is None:
        return await personal_owner_where(user_id, organization_id)
    return {
        "expertId": expert_id,
        "Expert": {
            "is": {
                **owned_rows_where(user_id),
                "isTemplate": False,
                "isArchived": False,
            }
        },
    }


async def _owned_owner(user_id: str, expert_id: str | None) -> None:
    """The ownership check ``_owned_routine`` gets for free from its where
    clause, for the create path that has no routine to look up yet.

    The account is always its own owner, so only the expert case can fail.
    """
    if expert_id is None:
        return
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        }
    )
    if expert is None:
        raise RoutineNotFoundError(expert_id)


async def _owned_routine(
    user_id: str,
    expert_id: str | None,
    routine_id: str,
    organization_id: str | None = None,
) -> prisma.models.ExpertRoutine:
    row = await prisma.models.ExpertRoutine.prisma().find_first(
        # Scoped rather than trusting the caller's ids: this is the only
        # ownership check between a routine id and somebody else's standing
        # work.
        where={
            "id": routine_id,
            **await _owner_where(user_id, expert_id, organization_id),
        }
    )
    if row is None:
        raise RoutineNotFoundError(routine_id)
    return row


def _check_cron_count(crons: list[str]) -> None:
    if len(crons) > MAX_ROUTINE_CRONS:
        raise ValueError(
            f"A routine can have at most {MAX_ROUTINE_CRONS} repeat times."
        )
