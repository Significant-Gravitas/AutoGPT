"""A routine of a team's expert runs only where approvals are enforced for whoever is
responsible for it (`team_expert_chats_enabled`), since nobody is there to ask. So nobody
becomes responsible for one without them, and one that is on says why it doesn't run.

What a person reads about it is here, and never speaks of approvals: nobody who reads it
can switch them on."""

from typing import Literal

from backend.api.features.orgs.rollout import TeamExpertChats, team_expert_chats_answer
from backend.util.exceptions import ApprovalsOffError, ApprovalsUnreadError

# Why somebody can't become responsible for a routine.
ApprovalsRefusal = Literal["approvals_off", "approvals_unread"]


def cant_run(expert: str) -> str:
    return f"{expert} can't run routines for you yet."


def couldnt_check(expert: str) -> str:
    return (
        f"We couldn't check whether {expert} can run routines for you. Try again in a "
        "moment."
    )


def cant_run_for(expert: str, responsible: str | None) -> str:
    """On Home, for a manager who could take it over. *responsible* is a name."""
    if not responsible:
        return f"{expert} can't run routines yet for whoever is responsible for it."
    return f"{expert} can't run routines for {responsible} yet."


def never_ran(expert: str) -> str:
    """In the expert's runs, which the whole team reads."""
    return (
        f"It didn't run: {expert} couldn't run routines for whoever was responsible "
        "for it."
    )


async def approvals_of(user_id: str) -> TeamExpertChats:
    """Whether runs start for *user_id*. Also "off" where organizations are off for
    them."""
    return await team_expert_chats_answer(user_id)


def refusal_of(approvals: TeamExpertChats) -> ApprovalsRefusal | None:
    if approvals == "on":
        return None
    return "approvals_off" if approvals == "off" else "approvals_unread"


def words_of(refusal: ApprovalsRefusal, expert: str) -> str:
    return cant_run(expert) if refusal == "approvals_off" else couldnt_check(expert)


def refuse_without(approvals: TeamExpertChats, expert: str) -> None:
    """Keep somebody with these *approvals* from becoming responsible for a routine of
    the expert with that name.

    Raises:
        ApprovalsOffError: none of its runs would start.
        ApprovalsUnreadError: whether they would couldn't be read.
    """
    if approvals == "off":
        raise ApprovalsOffError(cant_run(expert))
    if approvals == "unread":
        raise ApprovalsUnreadError(couldnt_check(expert))
