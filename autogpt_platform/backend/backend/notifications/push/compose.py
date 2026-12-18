"""The text of each push notification, built from data a caller has loaded.

No I/O: every function here is pure, so the copy can be tested as a table.
"""

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from backend.notifications.alert_causes import AwaitingReviewCause
from backend.notifications.push.models import PushMessage

BODY_LIMIT = 178

FAILED_BODY = "Something went wrong. Open the chat to try again."
APPROVAL_PRIVATE_BODY = "Something is waiting on your review"

_FENCED_CODE = re.compile(r"(```|~~~).*?(\1|\Z)", re.DOTALL)
# Model-written text is untrusted: no pattern may scan past a character that
# could start its next match, or a run of "[" or blank lines costs O(n²).
_IMAGE = re.compile(r"!\[[^\[\]]*\]\([^()]*\)")
_LINK = re.compile(r"\[([^\[\]]*)\]\([^()]*\)")
_TABLE_ROW = re.compile(r"^[ \t]*\|.*$", re.MULTILINE)
_RULE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.MULTILINE)
_LINE_MARKER = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*|>[ \t]*|[-*+][ \t]+|\d+[.)][ \t]+)+", re.MULTILINE
)
_INLINE_MARKUP = re.compile(r"[*_`]")
_WHITESPACE = re.compile(r"\s+")
# A preview shows only the start of a reply, so the later passes read no more
# than this many times the limit.
_SCAN_FACTOR = 20


class ReplyContext(BaseModel):
    session_id: str
    # The expert's name, or AUTOPILOT_NAME.
    sender_name: str
    status: Literal["completed", "failed"]
    # The last assistant message, raw markdown.
    reply_text: str | None
    # metadata.pending_question, when one is open.
    question_text: str | None
    # When that question was asked, which tells it apart from a later one
    # with the same words.
    question_asked_at: datetime | None = None


def plain_preview(markdown: str, limit: int = BODY_LIMIT) -> str:
    """Markdown as one line of plain text, at most `limit` characters."""
    text = _FENCED_CODE.sub(" ", markdown)[: limit * _SCAN_FACTOR]
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _TABLE_ROW.sub(" ", text)
    text = _RULE.sub(" ", text)
    text = _LINE_MARKER.sub("", text)
    text = _INLINE_MARKUP.sub("", text)
    text = _WHITESPACE.sub(" ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    last_space = cut.rfind(" ")
    if last_space > 0:
        cut = cut[:last_space]
    return f"{cut.rstrip()}…"


def compose_reply(context: ReplyContext) -> PushMessage | None:
    """The notification for a finished chat turn, or None when it has nothing
    to show."""
    if context.status == "failed":
        return _reply_message(context, FAILED_BODY, FAILED_BODY)
    if asks_question(context):
        question = plain_preview(context.question_text or "")
        return _reply_message(
            context, question, f"{context.sender_name} has a question"
        )
    reply = plain_preview(context.reply_text or "")
    if not reply:
        return None
    return _reply_message(context, reply, f"{context.sender_name} replied")


def asks_question(context: ReplyContext) -> bool:
    """Whether the turn ended on a question the person still has to answer,
    which is what its notification then shows."""
    if context.status == "failed":
        return False
    return bool(plain_preview(context.question_text or ""))


def compose_approval(
    cause: AwaitingReviewCause, cause_key: str, badge: int
) -> PushMessage:
    """The notification for outputs waiting on the user's review; it reads
    like the alert email for the same cause."""
    return PushMessage(
        kind="approval",
        title=cause.headline,
        body=cause.preheader,
        private_body=APPROVAL_PRIVATE_BODY,
        href=cause.cta_path,
        category="needs_you",
        collapse_id=cause_key,
        badge=badge,
        time_sensitive=True,
    )


def _reply_message(context: ReplyContext, body: str, private_body: str) -> PushMessage:
    return PushMessage(
        kind="reply",
        title=context.sender_name,
        body=body,
        private_body=private_body,
        href=f"/copilot?sessionId={context.session_id}",
        category="reply",
        thread_id=context.session_id,
    )
