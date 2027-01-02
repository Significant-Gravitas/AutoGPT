"""The gates on organizations: whether an account may use them, and whether
it may create one itself."""

from typing import Literal

from fastapi import HTTPException

from backend.data.org_access import (
    has_org_access,
    has_org_access_now,
    has_own_org_access,
)
from backend.util.feature_flag import (
    Flag,
    _env_flag_override,
    _flag_backend_configured,
    evaluate_feature_flag,
)

# The one refusal both the route checks and the request boundary give.
COLLABORATION_REFUSED = "Organization collaboration is not enabled for this account"


CREATION_REFUSED = (
    "Creating organizations is not enabled for this account. Being a member of "
    "someone else's organization doesn't enable it."
)


async def require_org_collaboration(
    user_id: str, *, recheck_refusal: bool = False
) -> None:
    if not await org_collaboration_enabled(user_id, recheck_refusal=recheck_refusal):
        raise HTTPException(status_code=403, detail=COLLABORATION_REFUSED)


async def org_collaboration_enabled(
    user_id: str, *, recheck_refusal: bool = False
) -> bool:
    """Whether *user_id* may use organizations.

    An explicit ``FORCE_FLAG_SHOW_ORG_SETTINGS`` decides for every account on
    an installation (the flag read applies it), before any grant is read.
    Otherwise an admin turns organizations on (the account's own grant, or a
    switched-on team organization it belongs to or is invited to), and the
    rollout flag decides the rest. A flag read PostHog couldn't answer, or
    answered without the account's details, is a no.

    With *recheck_refusal*, a no is asked again of the database before it
    stands, for an invitee answering an invitation: the cached answer may be
    older than the invitation.
    """
    if await org_access_granted(user_id):
        return True
    if await _flag_on(user_id):
        return True
    return recheck_refusal and await org_access_granted_now(user_id)


async def team_expert_chats_enabled(user_id: str) -> bool:
    """Whether *user_id* may chat with the experts their teams own. Asked where a
    chat starts, for each message and before each of its turns. Only this decides it.

    Only where approvals are enforced for them (`copilot/gate`), which "shadow"
    isn't: how much such an expert may do without asking is its managers' to say,
    and without approvals it would ask nothing. A flag read PostHog couldn't
    answer, or answered without the account's details, is a no."""
    return await team_expert_chats_answer(user_id) == "on"


# "unread" is a no for lack of an answer, which asking again may change; "off" holds
# until somebody changes it, as where no flag service is set up, which nobody can ask.
TeamExpertChats = Literal["on", "off", "unread"]


async def team_expert_chats_answer(user_id: str) -> TeamExpertChats:
    """What `team_expert_chats_enabled` goes by."""
    enabled, authoritative = await org_collaboration_answer(user_id)
    if enabled and authoritative:
        enabled, authoritative = await evaluate_feature_flag(
            Flag.COPILOT_AUTO_MODE, user_id
        )
    if not authoritative:
        return "unread" if _flag_backend_configured() else "off"
    return "on" if enabled else "off"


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


async def require_org_creation(user_id: str) -> bool:
    """Refuse an account that may not create a team organization. True when
    only an admin's grant lets it, which may be taken back before the
    organization is written: ``create_org`` then asks for the grant again."""
    if await _flag_on(user_id):
        return False
    if not await own_org_access_granted(user_id):
        raise HTTPException(status_code=403, detail=CREATION_REFUSED)
    return True


async def org_creation_enabled(user_id: str) -> bool:
    """Whether *user_id* may create a team organization on its own account.

    Its own grant counts, as do the installation override forced on and the
    rollout flag for the account. Access inherited through someone else's team
    organization doesn't: an invitee may join that organization, not start one.
    """
    if await own_org_access_granted(user_id):
        return True
    return await _flag_on(user_id)


async def own_org_access_granted(user_id: str) -> bool:
    """The account's own grant, unless an env override decides for everyone."""
    if _env_flag_override(Flag.SHOW_ORG_SETTINGS) is not None:
        return False
    return await has_own_org_access(user_id)


def organizations_forced_off() -> bool:
    """The installation keeps organizations off for everyone, whatever an
    admin gave an account."""
    return _env_flag_override(Flag.SHOW_ORG_SETTINGS) is False


async def _flag_on(user_id: str) -> bool:
    """The rollout flag (`_is_on_for`)."""
    return await _is_on_for(Flag.SHOW_ORG_SETTINGS, user_id)


async def _is_on_for(flag: Flag, user_id: str) -> bool:
    """On only when PostHog answered for this account, or an env override
    decided."""
    enabled, authoritative = await evaluate_feature_flag(flag, user_id)
    return enabled and authoritative
