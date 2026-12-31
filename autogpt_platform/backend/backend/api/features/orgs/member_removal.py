"""Removing a member from an organization, or from one of its teams, and
their part of it with them."""

import asyncio
import functools
import logging
import random
import time
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Literal, ParamSpec

import prisma.models
from pydantic import BaseModel, Field

from backend.api.features.account_deletion.scheduled_work import (
    stop_member_work_in_org,
)
from backend.api.utils.exceptions import CodedHTTPException
from backend.data import tenancy
from backend.data.account_erasure.org_segment import delete_org_segment
from backend.data.account_erasure.shared_agents import (
    NobodyTakesOverError,
    assert_somebody_takes_over,
    hand_over_in_org,
)
from backend.util.exceptions import OrganizationBusyError, RemovalUnfinishedError

from . import db as org_db
from . import general_team, team_db
from .member_runs import stop_member_runs

logger = logging.getLogger(__name__)
P = ParamSpec("P")

ONLY_ONE_IN_TEAM = "only_one_in_team"


class TeamNotLeft(BaseModel):
    """The body when somebody can't leave a team, or be removed from it, as nobody could
    take over what others use of theirs there."""

    detail: str
    code: Literal["only_one_in_team"] | None = Field(
        default=None,
        description="Absent when something changed meanwhile, and trying again may work.",
    )


# How long the step that ends a suspended membership, or the one that gives it
# back, keeps asking again while the organization is busy, each try waiting at
# most `tenancy.CHANGE_LOCK_TIMEOUT` for its locks.
FINISHING_BUSY_LIMIT = timedelta(seconds=30)
# The pause before each new try, in seconds, drawn at random: the writes
# queued behind the last try get through first.
FINISHING_BUSY_PAUSE = (0.5, 1.0)


async def remove_org_member(org_id: str, user_id: str, requesting_user_id: str) -> None:
    """Remove a member, and their part of the organization, as closing their
    account would: their schedules, Otto turns and runs there stop, what
    others there use goes to someone there, and the rest of what they had
    there is deleted, their memory and learned skills included. What they
    have elsewhere stays.

    Their membership is suspended first, so nothing new of theirs starts or
    is made there meanwhile. A removal that fails, or is cancelled, gives the
    membership back (`_give_back`), and running it again finishes it; the
    last step refuses while anything of theirs is left there.
    """
    await org_db.start_org_member_removal(org_id, user_id, requesting_user_id)
    try:
        await _clear_their_part(user_id, org_id)
        await org_db.assert_no_owned_schedules(
            org_id, user_id, await org_db.member_team_ids(org_id, user_id)
        )
        await _until_not_busy(
            org_db.finalize_org_member_removal, org_id, user_id, requesting_user_id
        )
    except BaseException as cause:
        await _give_back(
            cause,
            functools.partial(
                org_db.restore_org_member, org_id, user_id, requesting_user_id
            ),
            functools.partial(_left_suspended, org_id, user_id),
        )
        raise


async def remove_team_member(
    ws_id: str,
    user_id: str,
    *,
    org_id: str | None = None,
    requesting_user_id: str | None = None,
) -> None:
    """Remove a member from a team, and their part of it, as
    `remove_org_member` does for an organization. Refuses to remove the
    last admin, which would leave the team unmanageable, and anyone from the
    organization's default team, which everyone in it is in
    (`general_team`)."""
    await _remove_team_membership(
        ws_id,
        user_id,
        org_id,
        default_refusal=general_team.removal_refusal,
        requesting_user_id=requesting_user_id or user_id,
        require_manage_permission=requesting_user_id is not None,
        last_admin_message=(
            "Cannot remove the team's last admin. "
            "Promote another member to admin first."
        ),
    )


async def leave_team(ws_id: str, user_id: str, org_id: str | None = None) -> None:
    """Leave a team, as `remove_team_member` would remove them from it."""
    await _remove_team_membership(
        ws_id,
        user_id,
        org_id,
        default_refusal=general_team.leave_refusal,
        requesting_user_id=user_id,
        require_manage_permission=False,
        last_admin_message=(
            "The team's last admin cannot leave. "
            "Promote another member to admin first."
        ),
    )


async def _remove_team_membership(
    ws_id: str,
    user_id: str,
    org_id: str | None,
    *,
    default_refusal: Callable[[str, bool], str],
    requesting_user_id: str,
    require_manage_permission: bool,
    last_admin_message: str,
) -> None:
    resolved_org_id = await team_db.start_team_member_removal(
        ws_id,
        user_id,
        org_id,
        default_refusal,
        requesting_user_id,
        require_manage_permission,
        last_admin_message,
    )
    try:
        await _clear_their_part(user_id, resolved_org_id, ws_id)
        await org_db.assert_no_owned_schedules(
            resolved_org_id, user_id, [ws_id], team_id=ws_id
        )
        await _until_not_busy(
            team_db.finalize_team_member_removal,
            ws_id,
            user_id,
            resolved_org_id,
            requesting_user_id,
            require_manage_permission,
        )
    except BaseException as cause:
        await _give_back(
            cause,
            functools.partial(
                team_db.restore_team_member,
                ws_id,
                resolved_org_id,
                user_id,
                requesting_user_id,
            ),
            functools.partial(_left_suspended, resolved_org_id, user_id, team_id=ws_id),
        )
        if isinstance(cause, NobodyTakesOverError):
            raise await _nobody_takes_over(
                ws_id, cause.workflows, leaves=requesting_user_id == user_id
            ) from cause
        raise


async def _nobody_takes_over(
    team_id: str, workflows: int, *, leaves: bool
) -> CodedHTTPException:
    """The refusal of `NobodyTakesOverError`, to them or to whoever removes them.
    Somebody else may still be listed in the team, suspended in the organization."""
    team = await prisma.models.Team.prisma().find_unique_or_raise(where={"id": team_id})
    theirs = "the workflow" if workflows == 1 else f"the {workflows} workflows"
    made = "you made here" if leaves else "they made there"
    then = ", then leave" if leaves else ""
    return CodedHTTPException(
        409,
        detail=(
            f"Nobody else in {team.name} can take over {theirs} {made} that other "
            f"people still use. Add someone to the team first{then}."
        ),
        code=ONLY_ONE_IN_TEAM,
    )


async def _give_back(
    cause: BaseException,
    restore: Callable[[], Awaitable[None]],
    left_suspended: Callable[[str], None],
) -> None:
    """Give back the membership a removal suspended, once the removal failed
    or was cancelled (*cause*), asking again while the organization is busy
    (`_until_not_busy`).

    A cancellation doesn't stop it: in a task of its own, it goes on, and a
    removal cancelled again meanwhile waits for it, then goes on being
    cancelled. A membership that isn't given back is left suspended, which
    is logged (*left_suspended*). After a failure, one the organization
    stayed busy for answers `RemovalUnfinishedError`, since asking again
    can't finish a removal from a suspended membership; after a
    cancellation, the removal is cancelled as it was."""

    async def give_back() -> None:
        try:
            await _until_not_busy(restore)
        except OrganizationBusyError:
            left_suspended(
                f"it stayed busy for {FINISHING_BUSY_LIMIT.total_seconds():g}s"
            )
            raise
        except BaseException as failure:
            left_suspended(type(failure).__name__)
            raise

    giving_back = asyncio.create_task(give_back())
    try:
        await asyncio.shield(giving_back)
    except BaseException as failure:
        if not giving_back.done():
            await asyncio.wait({giving_back})
            if not giving_back.cancelled():
                # Read, so a failure it logged already (*left_suspended*)
                # isn't reported again as never retrieved.
                giving_back.exception()
            raise
        if isinstance(cause, asyncio.CancelledError):
            return
        if isinstance(failure, OrganizationBusyError):
            raise RemovalUnfinishedError() from failure
        raise


async def _until_not_busy(
    step: Callable[P, Awaitable[None]], *args: P.args, **kwargs: P.kwargs
) -> None:
    """Run *step*, which ends or gives back a membership already suspended,
    asking again while the organization is busy (`OrganizationBusyError`),
    within ``FINISHING_BUSY_LIMIT``: a new try starts only when its whole wait
    fits in what is left.

    Each try waits for its locks only as long as any change does, then rolls
    back whole, and the next waits a short pause first, so the writes queued
    behind it go on meanwhile. Unlike the step that starts a removal, which is
    refused at once because nothing is committed yet, these can't be left to
    the person to retry: the removal has cleared the member's part, and a
    removal starts only from an active membership."""
    deadline = time.monotonic() + FINISHING_BUSY_LIMIT.total_seconds()
    while True:
        try:
            return await step(*args, **kwargs)
        except OrganizationBusyError:
            pause = random.uniform(*FINISHING_BUSY_PAUSE)
            next_try_ends = (
                time.monotonic() + pause + tenancy.CHANGE_LOCK_TIMEOUT.total_seconds()
            )
            if next_try_ends > deadline:
                raise
            await asyncio.sleep(pause)


def _left_suspended(
    org_id: str, user_id: str, why: str, *, team_id: str | None = None
) -> None:
    """Record a removal that failed, or was cancelled, and couldn't give the
    membership back (*why*): it stays suspended, which nothing else records,
    and a removal won't start from it."""
    logger.error(
        "Removing user %s from organization %s%s didn't finish, and the "
        "membership couldn't be given back (%s): it is left suspended",
        user_id,
        org_id,
        f" (team {team_id})" if team_id else "",
        why,
    )


async def _clear_their_part(
    user_id: str, org_id: str, team_id: str | None = None
) -> None:
    """Stop their work in the organization (or the team), hand over what
    others there use, and delete the rest.

    Whether somebody can take that over is decided first, so that a refusal has stopped
    nothing. Only the organization's owner is ever refused, in a team where nobody else
    can take it: from anybody else, and from everybody removed from the organization,
    the owner takes it. With the membership suspended, nothing new of theirs is made
    meanwhile. Whoever would take it may still go before the hand-over, which then
    refuses as the first step does; what was stopped stays stopped."""
    if team_id is not None:
        await assert_somebody_takes_over(user_id, org_id, team_id)
    await stop_member_work_in_org(user_id, org_id, team_id)
    await stop_member_runs(org_id, user_id, team_id)
    await hand_over_in_org(user_id, org_id, team_id)
    await delete_org_segment(user_id, org_id, team_id)
