"""The plan check every chat entry point makes before a turn starts.

A chat on the platform's models passes the paywall: the person's own plan
when it names no organization or a personal one, and a team organization's
plan in that organization, which refuses one that has ended too. A chat that
needs no plan of its own, on the person's own AI connection or an onboarding
interview, passes with no organization, and is refused in a team
organization whose plan has ended: it is read-only whatever the chat. Every
entry point asks here, so a new one can't leave the plan out;
``admission_test.py`` holds the chat routes to it.

The chat is the app's own surface, so an ended plan's refusal names the
organization's owner to an active member who can't renew it.
"""

from backend.copilot.config import CopilotLlmAuthProvider
from backend.data.entitlement import enforce_entitlement, refuse_if_org_plan_ended


async def admit_chat_turn(
    user_id: str,
    org_id: str | None,
    *,
    route: CopilotLlmAuthProvider | None,
    action: str,
    interview: bool = False,
    expert: bool = False,
) -> None:
    """Refuse a chat turn the plan doesn't allow, with the paywall's 402 or
    the plan-ended refusal.

    *org_id* is the organization the chat runs in. *interview* marks an
    onboarding interview, which needs no plan. *expert* marks a private
    expert's new chat, whose paywall reads the person's own plan while the
    chat runs in the organization the expert was hired into.
    """
    if route == "platform" and not interview:
        await enforce_entitlement(
            user_id, None if expert else org_id, name_the_owner=True
        )
        if not expert:
            # The organization's paywall refuses an ended plan itself.
            return
    await refuse_if_org_plan_ended(user_id, org_id, action=action, name_the_owner=True)
