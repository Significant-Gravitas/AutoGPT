"""Removing a member from an organization, or from one of its teams, and
their part of it with them."""

import time
from collections.abc import Awaitable, Callable
from datetime import timedelta

from backend.api.features.account_deletion.scheduled_work import (
    stop_member_work_in_org,
)
from backend.data.account_erasure.org_segment import delete_org_segment
from backend.data.account_erasure.shared_agents import hand_over_in_org
from backend.util.exceptions import OrganizationBusyError

from . import db as org_db
from . import team_db
from .member_runs import stop_member_runs

# How long the step that ends a suspended membership, or the one that gives it
# back, is asked again while the organization is busy: the 30 s it could wait
# for its locks before each wait was bounded (`tenancy.CHANGE_LOCK_TIMEOUT`).
FINISHING_BUSY_LIMIT = timedelta(seconds=30)


async def remove_org_member(org_id: str, user_id: str, requesting_user_id: str) -> None:
    """Remove a member, and their part of the organization, as closing their
    account would: their schedules, Otto turns and runs there stop, what
    others there use goes to someone there, and the rest of what they had
    there is deleted, their memory and learned skills included. What they
    have elsewhere stays.

    Their membership is suspended first, so nothing new of theirs starts or
    is made there meanwhile. A removal that fails gives the membership back,
    and running it again finishes it; the last step refuses while anything
    of theirs is left there.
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
    except Exception:
        await _until_not_busy(
            org_db.restore_org_member, org_id, user_id, requesting_user_id
        )
        raise
    await org_db.revoke_member_keys(org_id, user_id)


async def remove_team_member(
    ws_id: str,
    user_id: str,
    *,
    org_id: str | None = None,
    requesting_user_id: str | None = None,
) -> None:
    """Remove a member from a team, and their part of it, as
    `remove_org_member` does for an organization. Refuses to remove the
    last admin, which would leave the team unmanageable."""
    await _remove_team_membership(
        ws_id,
        user_id,
        org_id,
        reject_default=False,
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
        reject_default=True,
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
    reject_default: bool,
    requesting_user_id: str,
    require_manage_permission: bool,
    last_admin_message: str,
) -> None:
    resolved_org_id = await team_db.start_team_member_removal(
        ws_id,
        user_id,
        org_id,
        reject_default,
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
    except Exception:
        await _until_not_busy(
            team_db.restore_team_member,
            ws_id,
            resolved_org_id,
            user_id,
            requesting_user_id,
        )
        raise


async def _until_not_busy(step: Callable[..., Awaitable[None]], *args: object) -> None:
    """Run *step*, which ends or gives back a membership already suspended,
    asking again while the organization is busy (`OrganizationBusyError`), for
    ``FINISHING_BUSY_LIMIT`` at most.

    Each try waits for its locks only as long as any change does, then rolls
    back whole, so the writes queued behind it go on meanwhile. Unlike the
    step that starts a removal, which is refused at once because nothing is
    committed yet, these can't be left to the person to retry: the removal
    has cleared the member's part, and a removal starts only from an active
    membership."""
    deadline = time.monotonic() + FINISHING_BUSY_LIMIT.total_seconds()
    while True:
        try:
            return await step(*args)
        except OrganizationBusyError:
            if time.monotonic() >= deadline:
                raise


async def _clear_their_part(
    user_id: str, org_id: str, team_id: str | None = None
) -> None:
    """Stop their work in the organization (or the team), hand over what
    others there use, and delete the rest."""
    await stop_member_work_in_org(user_id, org_id, team_id)
    await stop_member_runs(org_id, user_id, team_id)
    await hand_over_in_org(user_id, org_id, team_id)
    await delete_org_segment(user_id, org_id, team_id)
