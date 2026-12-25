from backend.copilot.model import ChatMessage

from .chat_evidence import build_chat_evidence
from .contract import LearningScope, SourceRevision

_SOURCE = SourceRevision(
    source_id="source-1",
    source_kind="chat_session",
    source_ref="session-1",
    scope=LearningScope(user_id="user-1", owner_key="user:user-1"),
    revision="3",
    epoch=0,
)


def test_a_note_for_the_owner_is_never_evidence():
    """A scheduled chat's note is the platform talking to its owner. Learnt
    from, "usage limit reached" would read as something about the user."""
    messages = [
        ChatMessage(role="user", content="brief me", sequence=0),
        ChatMessage(
            role="assistant",
            content="Skipped: daily usage limit reached",
            sequence=1,
            metadata={"kind": "scheduled_chat_notice", "hidden_from_model": True},
        ),
        ChatMessage(role="user", content="brief me again", sequence=2),
        ChatMessage(role="assistant", content="here is your brief", sequence=3),
    ]

    bundle = build_chat_evidence(_SOURCE, messages, last_sequence=3, max_chars=10_000)

    assert [span.ref for span in bundle.spans] == ["msg:0", "msg:2", "msg:3"]


def test_a_report_from_another_chat_is_not_evidence_from_the_user():
    """The reviewer takes the user's confirmation as proof that work succeeded."""
    report = {"from_session_id": "bit", "from_name": "Bit", "title": "Bit finished"}
    messages = [
        ChatMessage(role="user", content="hand it to Bit", sequence=0),
        ChatMessage(
            role="user",
            content="Bit finished: it worked.",
            sequence=1,
            metadata={"report": report},
        ),
    ]

    bundle = build_chat_evidence(_SOURCE, messages, last_sequence=1, max_chars=10_000)

    assert [span.role for span in bundle.spans] == ["user", "report"]
