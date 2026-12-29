"""Start the task a new hire was approved for, in the same confirm.

A hire or new expert Otto proposes for a task the user already described
carries that task (``handoff_title`` / ``handoff_task`` on ``hire_expert`` and
``raise_expert``), and its card asks Hire (or Create) and start, or Not now.
Without this the approval only hired: the model then asked in prose whether
to hand the task over, and the user had to type a second answer to something
they had just approved (SECRT-3138, SECRT-3401 for created experts).

Confirming the hand-off id hires and then runs the task as a normal
``delegate_to_expert`` from this chat (``open_delegation_thread`` and
``run_delegated_turn``), so the thread, its permissions, mode and result
contract are exactly a delegation's, and a paused teammate is refused the
same way. The user's click on the card is the approval for both; the hand-off
is not put to them again.

The hire stands whatever happens to the task, and what is reported is only
what is known: started, queued for a task slot, refused (no retry: the
refusal says why), or, when the send raised, whether it provably never left.
``TurnNotDispatched`` means nothing reached the queue: ``run_delegated_turn``
has removed the empty thread and a retry is safe, through one path only: the
card's Try again (``handoff.retry``), never Otto re-sending it as well. Any other error, a publish
that raised included, may have delivered the task, so it is reported
unconfirmed with its thread and never sent a second time.
"""

import logging
import uuid
from typing import Literal

from backend.api.features.experts.models import Expert
from backend.copilot.local_child_session import (
    LocalRuntimeUnavailable,
    missing_folders_note,
)
from backend.copilot.model import ChatSession
from backend.copilot.sdk.session_waiter import TurnNotDispatched

from .delegate_to_expert import (
    open_delegation_thread,
    paused_refusal,
    run_delegated_turn,
)
from .expert_change_messages import joined_verb
from .expert_delegation import (
    chain_refusal,
    handles,
    is_first_task,
    resolve_target_expert,
    unconfirmed_send,
)
from .models import (
    ExpertChangeAppliedResponse,
    ExpertHandoffOutcome,
    ExpertHandoffTask,
    SubSessionStatusResponse,
)
from .run_sub_session import _sub_session_link

logger = logging.getLogger(__name__)

# With nothing waited for, "running" only means the turn is on the queue: a
# worker can still refuse it at pickup, so the hand-off claims "sent", never
# "started".
_SENT = frozenset({"running", "completed"})


class _NotStarted(Exception):
    """The task did not reach the new hire; carries the model-facing reason
    and whether trying the delegation again can help."""

    def __init__(self, reason: str, *, retry: bool) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry = retry


async def hand_off_to_new_hire(
    user_id: str,
    session: ChatSession,
    applied: ExpertChangeAppliedResponse,
    task: ExpertHandoffTask,
) -> ExpertChangeAppliedResponse:
    """Start *task* with the expert *applied* just hired."""
    expert = applied.expert
    try:
        target = await _target(user_id, session, expert.id)
        # A re-hire comes back with the chats it already had.
        first_task = await is_first_task(user_id, target.id)
        thread = await open_delegation_thread(user_id, session, target)
    except _NotStarted as e:
        return _report(
            session, applied, task, "failed", None, reason=e.reason, retry=e.retry
        )
    except LocalRuntimeUnavailable as e:
        # The new hire's thread has to open on this chat's computer; it never
        # opens in the cloud instead.
        return _report(
            session, applied, task, "failed", None, reason=str(e), retry=e.retry
        )
    except Exception:
        logger.warning("Hand-off to a new hire could not open", exc_info=True)
        return _report(
            session,
            applied,
            task,
            "failed",
            None,
            reason="It could not be sent.",
            retry=True,
        )
    task_id = str(uuid.uuid4())
    try:
        sent = await run_delegated_turn(
            user_id=user_id,
            session=session,
            target=target,
            inner_session_id=thread,
            prompt=task.brief,
            opened_here=True,
            wait_for_result=0,
            first_task=first_task,
            task_id=task_id,
        )
    except TurnNotDispatched:
        logger.warning("Hand-off to a new hire was not sent", exc_info=True)
        return _report(
            session,
            applied,
            task,
            "failed",
            None,
            reason="It could not be sent.",
            retry=True,
        )
    except Exception:
        # A safety net: a send that may have gone out comes back as "unconfirmed". The
        # hire is done by now, so nothing here may make it look as if it wasn't.
        logger.warning("Hand-off to a new hire is unconfirmed", exc_info=True)
        return _report(
            session, applied, task, "unconfirmed", thread, target, task_id=task_id
        )
    if not isinstance(sent, SubSessionStatusResponse) or sent.status == "error":
        # A refusal (tree budget or depth, a full set of task slots) says
        # itself what has to change first.
        return _report(session, applied, task, "failed", None, reason=sent.message)
    if sent.status == "unconfirmed":
        status = "unconfirmed"
    else:
        status = "sent" if sent.status in _SENT else "queued"
    report = _report(
        session, applied, task, status, sent.sub_session_id, target, task_id=task_id
    )
    report.message += await missing_folders_note(user_id, session, thread)
    return report


def with_hire_only(
    applied: ExpertChangeAppliedResponse, task: ExpertHandoffTask
) -> ExpertChangeAppliedResponse:
    """The plain id was confirmed for a hire or new expert proposed with a
    task: the user asked in chat to add them without starting it (the card
    itself offers only Hire/Create and start, or Not now)."""
    only = "hire only" if _kind(applied) == "hire" else "create only"
    return applied.model_copy(
        update={
            "message": (
                f"{applied.message} The user chose {only}, without handing "
                f"over {task.title}: don't hand it over, and don't ask about it "
                "unless they bring it up."
            )
        }
    )


def _kind(applied: ExpertChangeAppliedResponse) -> Literal["hire", "raise"]:
    return "raise" if applied.kind == "raise" else "hire"


async def _target(user_id: str, session: ChatSession, expert_id: str) -> Expert:
    """The hire, if it can take delegated work, by ``delegate_to_expert``'s
    rules."""
    target = await resolve_target_expert(user_id, expert_id, session)
    if target is None or target.is_archived:
        raise _NotStarted("They are not on the team right now.", retry=False)
    if (paused := paused_refusal(target)) is not None:
        raise _NotStarted(paused, retry=False)
    if (refusal := await chain_refusal(user_id, session, target)) is not None:
        raise _NotStarted(refusal, retry=False)
    return target


def _report(
    session: ChatSession,
    applied: ExpertChangeAppliedResponse,
    task: ExpertHandoffTask,
    status: Literal["sent", "queued", "unconfirmed", "failed"],
    thread: str | None,
    target: Expert | None = None,
    *,
    reason: str = "",
    retry: bool = False,
    task_id: str | None = None,
) -> ExpertChangeAppliedResponse:
    expert = applied.expert
    kind = _kind(applied)
    # The thread is in the expert's place, whatever this chat's is.
    link = (
        _sub_session_link(thread, target.organization_id, target.team_id)
        if target
        else None
    )
    if status == "failed":
        message = _failed_message(kind, expert.name, task, reason, retry)
    else:
        asks = handles(thread, task_id)
        message = _sent_message(status, kind, expert.name, task, asks, link)
    return applied.model_copy(
        update={
            "message": message,
            "handoff": ExpertHandoffOutcome(
                title=task.title,
                status=status,
                sub_session_id=thread,
                link=link,
                retry=status == "failed" and retry,
            ),
        }
    )


def _sent_message(
    status: Literal["sent", "queued", "unconfirmed"],
    kind: Literal["hire", "raise"],
    name: str,
    task: ExpertHandoffTask,
    asks: str,
    link: str | None,
) -> str:
    where = f"their own chat at {link}"
    joined = joined_verb(kind)
    if status == "unconfirmed":
        return f"{name} is {joined}. {unconfirmed_send(task.title, where, asks)}"
    state = (
        f"{task.title} was sent to {where}"
        if status == "sent"
        else f"{task.title} is waiting in {where} for one of the user's task "
        "slots to free"
    )
    installing = (
        " Their workflows and skills finish installing in the background."
        if kind == "hire"
        else ""
    )
    return (
        f"{name} is {joined} and {state}. Tell the user in one short line that "
        f"it is with {name} and where to follow along. Don't ask whether to hand "
        "it over: they chose that on the card. Nothing sends their result back "
        "to this chat: read it with tool:get_sub_session_result "
        f"{asks} when you need it.{installing}"
    )


def _failed_message(
    kind: Literal["hire", "raise"],
    name: str,
    task: ExpertHandoffTask,
    reason: str,
    retry: bool,
) -> str:
    lead = (
        f"{name} is {joined_verb(kind)} and on the team, but {task.title} did "
        f"not reach them: {reason} "
    )
    # The card links no chat for a task that didn't start.
    nowhere = f"Never tell the user to open or look for a chat with {name}."
    if not retry:
        return (
            f"{lead}Tell the user why in one short line, and don't ask them "
            f"again whether to hand it over. {nowhere}"
        )
    # One retry path: the card's Try again. Otto re-sending it too could
    # start the task twice.
    return (
        f"{lead}Nothing reached them, so it can be sent again: tell the user "
        "in one short line that it didn't start and that Try again on the card "
        f"sends it. Don't hand it over yourself, so it can't start twice. {nowhere}"
    )
