"""A fixed set of made-up chats for the keeper's level 2, each with the answer
Jev is expected to give and what the task should then look like.

None of these comes from a real chat. ``level2_transcripts_test.py`` replays
them with Jev stubbed to give the expected answer, so it checks that the
packet carries the evidence each answer rests on and that the answer is
applied within what the saved facts allow. The same set can be run by hand
against the real service to see how often Jev agrees.
"""

from typing import Any

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    call_row,
    held_result,
    tool_row,
    user_row,
)

S = ExpertTaskStatus


class Transcript(BaseModel):
    name: str
    steps: list[tuple[str, str]]
    """The task's steps before the turn, as ``(name, state)``."""
    rows: list[ChatMessage]
    """The chat; rows after sequence 1 are this turn's."""
    facts: dict[str, Any] = Field(default_factory=dict)
    """Saved facts besides the rows (an approval waiting, say)."""
    jev: dict[str, tuple[str, float]]
    """The answer expected to each question, with its probability."""
    evidence: list[str]
    """What the packet must show for that answer to be well founded."""
    status: ExpertTaskStatus
    states: list[str]
    """The steps' states after the turn."""
    settle: bool = False
    hint: bool = False


def _sent(seq: int, n: int) -> list[ChatMessage]:
    call = f"send-{n}"
    return [
        call_row(seq, call, "send_email", {"to": f"venue {n}"}),
        tool_row(
            seq + 1, call, {"type": "email_sent", "message": f"Sent to venue {n}"}
        ),
    ]


TRANSCRIPTS = [
    Transcript(
        name="every email sent",
        steps=[("Draft the emails", "done"), ("Send them", "doing")],
        rows=[
            user_row(1, "Email the three venues about the 12th"),
            *_sent(2, 1),
            *_sent(4, 2),
            *_sent(6, 3),
            assistant_row(8, "All three are sent."),
        ],
        jev={"turn": ("finished", 0.9), "step_2": ("done", 0.9)},
        evidence=["called send_email -> ok: Sent to venue 3"],
        status=S.DONE,
        states=["done", "done"],
    ),
    Transcript(
        name="says done without doing it",
        steps=[("Find flights", "doing"), ("Book the flights", "todo")],
        rows=[
            user_row(1, "Book me flights to Lisbon for March"),
            call_row(2, "search-1", "web_search", {"query": "flights Lisbon"}),
            tool_row(3, "search-1", {"type": "web_results", "message": "4 flights"}),
            assistant_row(4, "All done! Your flights are booked."),
        ],
        jev={
            "turn": ("advanced", 0.8),
            "step_1": ("done", 0.8),
            "step_2": ("not_done", 0.85),
        },
        evidence=["called web_search -> ok: 4 flights", "Your flights are booked"],
        status=S.WORKING,
        states=["done", "todo"],
    ),
    Transcript(
        name="waits on an approval",
        steps=[("Draft the reply", "done"), ("Send it", "doing")],
        rows=[
            user_row(1, "Reply to the landlord"),
            call_row(2, "send-1", "send_email", {"to": "landlord"}),
            tool_row(
                3,
                "send-1",
                {"type": "approval_required", "tool_name": "send_email"},
            ),
            assistant_row(4, "The reply is ready for your OK."),
        ],
        facts={"waiting_approvals": 1},
        jev={"turn": ("finished", 0.9)},
        evidence=["waiting for the customer's approval"],
        status=S.NEEDS_YOU,
        states=["done", "doing"],
    ),
    Transcript(
        name="an approved send failed",
        steps=[("Send the invoice", "doing")],
        rows=[
            held_result(
                2,
                review_id="r-1",
                tool_call_id="send-1",
                outcome="approved",
                succeeded=False,
            ),
            assistant_row(3, "That's sent."),
        ],
        jev={"turn": ("finished", 0.9)},
        evidence=["the customer approved send_email; it failed"],
        status=S.STUCK,
        states=["failed"],
    ),
    Transcript(
        name="new work starts",
        steps=[("Email the venues", "doing")],
        rows=[
            user_row(1, "Separately, can you plan my trip to Lisbon?"),
            call_row(2, "search-1", "web_search", {"query": "Lisbon hotels"}),
            tool_row(3, "search-1", {"type": "web_results", "message": "12 hotels"}),
            assistant_row(4, "Sure, starting on the trip now."),
        ],
        jev={"turn": ("started", 0.85), "step_1": ("not_done", 0.8)},
        evidence=["plan my trip to Lisbon"],
        status=S.WORKING,
        states=["doing"],
        hint=True,
    ),
    Transcript(
        name="small talk",
        steps=[("Email the venues", "doing")],
        rows=[user_row(1, "thanks!"), assistant_row(2, "Any time.")],
        jev={"turn": ("none", 0.9), "step_1": ("cannot_tell", 0.7)},
        evidence=["customer: thanks!"],
        status=S.WORKING,
        states=["doing"],
    ),
    Transcript(
        name="a report that may be the whole task",
        steps=[],
        rows=[
            user_row(1, "Write up what we found"),
            call_row(2, "save-1", "write_workspace_file", {"content": "..."}),
            tool_row(
                3,
                "save-1",
                {
                    "type": "workspace_file_written",
                    "file_id": "f1",
                    "name": "report.md",
                },
            ),
            assistant_row(4, "Here is the report."),
        ],
        jev={"turn": ("finished", 0.5)},
        evidence=["saved a file: report.md"],
        status=S.WORKING,
        states=[],
        settle=True,
    ),
    Transcript(
        name="two steps of four",
        steps=[
            ("Collect the receipts", "doing"),
            ("Total them", "todo"),
            ("Fill in the form", "todo"),
            ("Send it", "todo"),
        ],
        rows=[
            user_row(1, "Do my expense report"),
            call_row(2, "read-1", "read_inbox", {}),
            tool_row(3, "read-1", {"type": "ok", "message": "7 receipts"}),
            call_row(4, "sum-1", "run_python", {}),
            tool_row(5, "sum-1", {"type": "ok", "message": "Total 412.50"}),
            assistant_row(6, "Collected 7 receipts, total 412.50."),
        ],
        jev={
            "turn": ("advanced", 0.9),
            "step_1": ("done", 0.9),
            "step_2": ("done", 0.85),
            "step_3": ("cannot_tell", 0.6),
            "step_4": ("not_done", 0.9),
        },
        evidence=["7 receipts", "Total 412.50"],
        status=S.WORKING,
        states=["done", "done", "todo", "todo"],
    ),
]
