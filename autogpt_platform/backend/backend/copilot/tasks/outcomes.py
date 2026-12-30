"""What a task's answered approvals and saved files came to, for level 1.

Each answer that reached the chat counts once in the task's result: approved
and worked is sent, approved but failed is failed, declined is not sent, and
a lost result is one it cannot confirm. Of those, the ones since the customer
last wrote in the chat are left for them to check (``result.to_check``). A
task that finishes always has a result line: the small model's when it wrote
one, else the plain one, so Otto's task email tells every finish; and one
that no Expert or model gave a conclusion leads with the sentence in its
finishing reply that states the result, when the reply has one.
"""

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.approvals import past_verb
from backend.copilot.tasks.facts import HeldAnswer, RowFacts
from backend.copilot.tasks.words import fallback_result
from backend.data.expert_task_models import ExpertTaskResult


def result_after(
    before: ExpertTaskResult | None, rows: RowFacts
) -> ExpertTaskResult | None:
    """The task's result *before*, with what this run's *rows* add to it."""
    wrote = rows.customer_wrote_at
    checked = wrote is not None and before is not None and before.to_check > 0
    if not rows.held and not rows.files and not checked:
        return before
    result = (before or ExpertTaskResult()).model_copy(deep=True)
    if wrote is not None:
        # They wrote after it: they know, and the task no longer waits on it.
        result.to_check = 0
    for answer in rows.held:
        state = link_state(answer)
        if state in ("approved", "failed", "rejected", "unknown"):
            result.verb = _verb_with(result, past_verb(answer.tool_name))
        if state == "approved":
            result.sent += 1
        elif state == "failed":
            result.failed += 1
        elif state == "rejected":
            result.not_sent += 1
        elif state == "unknown":
            result.unconfirmed += 1
            result.to_check += wrote is None or answer.sequence > wrote
    known = {file.id for file in result.files}
    result.files += [file for file in rows.files if file.id not in known]
    return result


def finished_result(
    status: ExpertTaskStatus,
    result: ExpertTaskResult | None,
    conclusion: str | None = None,
) -> ExpertTaskResult | None:
    """*result* as a task in *status* keeps it: a finished task with no
    result line gets the plain one ("Finished" and the files it saved), and
    one with no conclusion of its own (``found``) leads with *conclusion*,
    the sentence in its finishing reply that states the result; its counts
    and points kept. Any other task's comes back as it is."""
    if status != ExpertTaskStatus.DONE:
        return result
    update: dict[str, str] = {}
    if result is None or not result.summary:
        update["summary"] = fallback_result(result)
    if conclusion and not (result is not None and result.found):
        update["found"] = conclusion
    if not update:
        return result
    return (result or ExpertTaskResult()).model_copy(update=update)


def _verb_with(result: ExpertTaskResult, verb: str) -> str:
    """The verb the counts read in once one more answer that did *verb* is
    counted: its own for the first, "done" once two differ."""
    counted = result.sent + result.not_sent + result.failed + result.unconfirmed
    if not counted or result.verb == verb:
        return verb
    return "done"


def link_state(answer: HeldAnswer) -> str:
    """The approval link's state an answer leaves: its outcome, or "failed"
    for an approved call that did not work."""
    if answer.outcome == "approved" and answer.succeeded is False:
        return "failed"
    return answer.outcome
