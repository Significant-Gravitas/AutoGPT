"""Which approval links an answer answers (``expert_task_links.answers_link``):
an answer that names no call (an MCP tool's card) answers the links of its
review proposed before it and still waiting, never one proposed after it,
which holds the card parked again, nor one an earlier answer closed."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from backend.data.expert_task_links import answers_link, proposed_before
from backend.data.expert_task_models import ExpertTaskLink

NOW = datetime(2026, 12, 5, 9, tzinfo=UTC)


def _link(call_id: str, sequence: int | None, state: str = "waiting"):
    data: dict[str, Any] = {"tool": "post_update"}
    if sequence is not None:
        data["sequence"] = sequence
    return ExpertTaskLink(
        id=f"link-{call_id}",
        task_id="task-1",
        kind="approval",
        ref_id="review-1",
        tool_call_id=call_id,
        state=state,
        data=data,
        created_at=NOW,
        updated_at=NOW,
    )


@pytest.mark.parametrize(
    "link, answers",
    [
        (_link("call-1", 1), True),
        (_link("call-2", 5), False),
        (_link("call-1", 1, state="approved"), False),
        (_link("call-1", None), True),
    ],
    ids=["proposed before", "proposed after", "answered before", "no sequence"],
)
def test_an_answer_naming_no_call_answers_the_links_proposed_before_it(link, answers):
    assert answers_link(link, "review-1", "", answered_at=3) is answers


def test_an_answer_naming_a_call_answers_that_call_s_link_only():
    assert answers_link(_link("call-2", 5), "review-1", "call-2", answered_at=3)
    assert not answers_link(_link("call-1", 1), "review-1", "call-2", answered_at=3)
    assert not answers_link(_link("call-1", 1), "review-2", "", answered_at=3)


def test_a_link_with_no_sequence_goes_by_when_its_card_was_parked_again():
    link = _link("call-1", None)

    assert proposed_before(link, 3, parked_at=NOW + timedelta(seconds=1))
    assert not proposed_before(link, 3, parked_at=NOW - timedelta(seconds=1))
    assert proposed_before(_link("call-1", 1), 0, parked_at=None)
