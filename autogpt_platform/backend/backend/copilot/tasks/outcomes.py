"""What a task's answered approvals and saved files came to, for level 1.

Each answer that reached the chat counts once in the task's result: approved
and worked is sent, approved but failed is failed, declined is not sent, and
a lost result is one it cannot confirm. Of those, the ones since the customer
last wrote in the chat are left for them to check (``result.to_check``).
"""

from backend.copilot.tasks.facts import HeldAnswer, RowFacts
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


def link_state(answer: HeldAnswer) -> str:
    """The approval link's state an answer leaves: its outcome, or "failed"
    for an approved call that did not work."""
    if answer.outcome == "approved" and answer.succeeded is False:
        return "failed"
    return answer.outcome
