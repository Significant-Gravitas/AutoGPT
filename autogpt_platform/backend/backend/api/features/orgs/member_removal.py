"""Removing a member from an organization, and their part of it with them."""

from backend.api.features.account_deletion.scheduled_work import (
    stop_member_work_in_org,
)
from backend.data.account_erasure.org_segment import delete_org_segment
from backend.data.account_erasure.shared_agents import hand_over_in_org

from . import db as org_db
from .member_runs import stop_member_runs


async def remove_org_member(org_id: str, user_id: str, requesting_user_id: str) -> None:
    """Remove a member, and their part of the organization, as closing their
    account would: their schedules, Otto turns and runs there stop, what
    others there use goes to someone there, and the rest of what they had
    there is deleted. What they have elsewhere stays.

    Their membership is suspended first, so nothing new of theirs starts or
    is made there meanwhile. A removal that fails gives the membership back,
    and running it again finishes it; the last step refuses while anything
    of theirs is left there.
    """
    await org_db.start_org_member_removal(org_id, user_id, requesting_user_id)
    try:
        await stop_member_work_in_org(user_id, org_id)
        await stop_member_runs(org_id, user_id)
        await hand_over_in_org(user_id, org_id)
        await delete_org_segment(user_id, org_id)
        await org_db.assert_no_owned_schedules(
            org_id, user_id, await org_db.member_team_ids(org_id, user_id)
        )
        await org_db.finalize_org_member_removal(org_id, user_id, requesting_user_id)
    except Exception:
        await org_db.restore_org_member(org_id, user_id, requesting_user_id)
        raise
    await org_db.revoke_member_keys(org_id, user_id)
