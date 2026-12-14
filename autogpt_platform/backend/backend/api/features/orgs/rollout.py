"""The gates on organizations: whether an account may use them, and whether
it may create or convert one itself."""

from fastapi import HTTPException

from backend.data.org_access import (
    has_org_access,
    has_org_access_now,
    has_own_org_access,
)
from backend.util.feature_flag import (
    Flag,
    _env_flag_override,
    evaluate_feature_flag,
    is_feature_enabled,
)


async def require_org_collaboration(
    user_id: str, *, recheck_refusal: bool = False
) -> None:
    if not await org_collaboration_enabled(user_id, recheck_refusal=recheck_refusal):
        raise HTTPException(
            status_code=403,
            detail="Organization collaboration is not enabled for this account",
        )


async def org_collaboration_enabled(
    user_id: str, *, recheck_refusal: bool = False
) -> bool:
    """Whether *user_id* may use organizations.

    An explicit ``FORCE_FLAG_SHOW_ORG_SETTINGS`` decides for every account on
    an installation (the flag read applies it). Otherwise an admin turns
    organizations on (the account's own grant, or a switched-on team
    organization it belongs to or is invited to), and the rollout flag decides
    the rest.

    With *recheck_refusal*, a no is asked again of the database before it
    stands, for an invitee answering an invitation: the cached answer may be
    older than the invitation.
    """
    if await org_access_granted(user_id):
        return True
    if await is_feature_enabled(Flag.SHOW_ORG_SETTINGS, user_id, default=False):
        return True
    return recheck_refusal and await org_access_granted_now(user_id)


async def org_collaboration_answer(user_id: str) -> tuple[bool, bool]:
    """``(enabled, authoritative)``: whether *user_id* may use organizations,
    as `org_collaboration_enabled` reads it without its recheck, and whether
    that answer is a real one. A no is authoritative unless the rollout flag
    gave no answer and its default stood in (`evaluate_feature_flag`)."""
    if await org_access_granted(user_id):
        return True, True
    return await evaluate_feature_flag(Flag.SHOW_ORG_SETTINGS, user_id, default=False)


async def org_access_granted(user_id: str) -> bool:
    """An admin's grant applies unless an env override decides for everyone."""
    if _env_flag_override(Flag.SHOW_ORG_SETTINGS) is not None:
        return False
    return await has_org_access(user_id)


async def org_access_granted_now(user_id: str) -> bool:
    """:func:`org_access_granted`, read from the database, not the cache."""
    if _env_flag_override(Flag.SHOW_ORG_SETTINGS) is not None:
        return False
    return await has_org_access_now(user_id)


async def require_org_creation(user_id: str) -> None:
    if not await org_creation_enabled(user_id):
        raise HTTPException(
            status_code=403,
            detail=(
                "Creating organizations is not enabled for this account. Being "
                "a member of someone else's organization doesn't enable it."
            ),
        )


async def org_creation_enabled(user_id: str) -> bool:
    """Whether *user_id* may create a team organization, or convert its
    personal one, on its own account.

    Its own grant counts, as do the installation override forced on and the
    rollout flag for the account. Access inherited through someone else's team
    organization doesn't: an invitee may join that organization, not start one.
    """
    if await own_org_access_granted(user_id):
        return True
    return await is_feature_enabled(Flag.SHOW_ORG_SETTINGS, user_id, default=False)


async def own_org_access_granted(user_id: str) -> bool:
    """The account's own grant, unless an env override decides for everyone."""
    if _env_flag_override(Flag.SHOW_ORG_SETTINGS) is not None:
        return False
    return await has_own_org_access(user_id)
