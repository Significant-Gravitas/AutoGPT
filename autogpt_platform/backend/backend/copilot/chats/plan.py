"""The plan check every chat entry point makes before a turn starts.

A chat on the platform's models passes the paywall of the organization it
runs in, which refuses one whose plan has ended too. A chat that needs no
plan of its own, on the person's own AI connection or an onboarding
interview, is still refused while that organization's plan has ended: it is
read-only whatever the chat. Every entry point asks here, so a new one can't
leave the plan out; ``plan_test.py`` holds the chat routes and the chat
service to it.

The organization a chat runs in decides, whichever one the request names: a
new chat with a hired expert runs in the organization the expert was hired
into, so that one's plan decides, as it does for every message after it.

The chat is the app's own surface, so an ended plan's refusal names the
organization's owner to an active member who can't renew it, as the banner
does. A refusal here is a typed one (``refusals.py``), which the web answers
as before.
"""

from fastapi import HTTPException

from backend.copilot.chats.refusals import RefusalCode, plan_refusal, refused
from backend.copilot.config import CopilotLlmAuthProvider
from backend.data.entitlement import enforce_entitlement, refuse_if_org_plan_ended
from backend.integrations.codex.access import enforce_codex_access_http
from backend.util.exceptions import UserPaywalledError


async def admit_chat_turn(
    user_id: str,
    org_id: str | None,
    *,
    route: CopilotLlmAuthProvider | None,
    action: str,
    interview: bool = False,
    on_screen: str | None = None,
) -> None:
    """Refuse a chat turn the plan doesn't allow, with the paywall's 402 or
    the plan-ended refusal (403 where the person may not act in the
    organization at all), or 503 when the plan can't be read.

    *org_id* is the organization the chat runs in. *interview* marks an
    onboarding interview, which needs no plan. *on_screen* is the
    organization the request names, which the refusal names the chat's
    against when they differ.
    """
    try:
        if route == "platform" and not interview:
            # The organization's paywall refuses an ended plan itself.
            await enforce_entitlement(
                user_id, org_id, name_the_owner=True, on_screen=on_screen
            )
            return
        await refuse_if_org_plan_ended(
            user_id, org_id, action=action, name_the_owner=True, on_screen=on_screen
        )
    except UserPaywalledError as refusal:
        raise plan_refusal(refusal) from refusal
    except HTTPException as error:
        raise refused(_plan_code(error.status_code), error) from error


async def admit_chat_action(
    user_id: str, org_id: str | None, *, on_screen: str | None
) -> None:
    """Refuse a paid action on a chat that starts no turn itself, such as its
    desktop or a turn set for the budget reset (admitted again when it
    fires): the plan of the organization the chat runs in (*org_id*) decides,
    as for a turn. *on_screen* as in :func:`admit_chat_turn`.

    For AutoGPT's own chat only: no outside app reaches these actions, so its
    refusals are the paywall's own (``UserPaywalledError``), untyped, as the
    web answers them."""
    await enforce_entitlement(user_id, org_id, name_the_owner=True, on_screen=on_screen)


async def require_chatgpt_plan(user_id: str) -> None:
    """Refuse a chat on the person's ChatGPT connection when their plan
    doesn't include ChatGPT (402), or can't be read (503)."""
    try:
        await enforce_codex_access_http(user_id)
    except HTTPException as error:
        raise refused(_plan_code(error.status_code), error) from error


def _plan_code(status_code: int) -> RefusalCode:
    """The code of a plan check's HTTP refusal, by its status: a plan that
    doesn't allow it, a place the person may not work in, or a plan that
    can't be read now."""
    if status_code == 402:
        return "plan_required"
    if status_code == 403:
        return "organization_not_available"
    return "temporarily_unavailable"
