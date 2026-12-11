"""The gate on creating organizations: whether an account may create or
convert one itself."""

from fastapi import HTTPException

from backend.util.feature_flag import Flag, evaluate_feature_flag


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

    An explicit ``FORCE_FLAG_SHOW_ORG_SETTINGS`` decides for every account on
    an installation (the flag read applies it); otherwise the rollout flag
    decides for the account. A read PostHog couldn't answer, or answered
    without the account's details, is a no.
    """
    enabled, authoritative = await evaluate_feature_flag(
        Flag.SHOW_ORG_SETTINGS, user_id
    )
    return enabled and authoritative
