"""A message on its way into a chat."""

from typing import Any

from backend.api.features.onboarding_dump.interview import typed_message_accepted
from backend.copilot.chats.models import ChatCaller, OutgoingMessage, SendOutcome
from backend.copilot.chats.refusals import ChatRefusal
from backend.copilot.model import ChatSessionInfo
from backend.copilot.onboarding_interview import InterviewTurnPlan
from backend.copilot.pending_message_helpers import queue_pending_for_http
from backend.copilot.permissions import CopilotPermissions


class SendAttempt:
    """What the send path has found out about one message so far, and how the
    send ended if it ended before its turn was scheduled."""

    def __init__(
        self,
        caller: ChatCaller,
        chat_id: str,
        request: OutgoingMessage,
        session: ChatSessionInfo,
        *,
        arrived_at: float,
        message: str,
        interview_plan: InterviewTurnPlan | None,
    ) -> None:
        self.caller = caller
        self.chat_id = chat_id
        # As sent, or as an onboarding interview narrowed it.
        self.request = request
        self.session = session
        # Wall-clock arrival, propagated to the executor so the turn-start
        # drain can order pending messages relative to this request (pending
        # pushed BEFORE this instant were typed earlier; pending pushed AFTER
        # are race-path follow-ups typed while the send was still processing).
        self.arrived_at = arrived_at
        # The text as stored: normalised, then with its attachments named.
        self.message = message
        # The text before the files block: the queue adds its own.
        self.follow_up_text = message
        self.interview_plan = interview_plan
        self.message_id: str | None = None
        # The sender's id for the send, claimed once; a kickoff has none.
        self.client_message_id: str | None = None
        self.message_metadata: dict[str, Any] | None = None
        # A kickoff's stored row: whether it has a reply; None if not stored.
        self.kickoff_has_reply: bool | None = None
        self.resume_kickoff = False
        self.organization_id: str | None = None
        self.team_id: str | None = None
        self.turn_in_flight = False
        self.stopped_turn_held = False
        self.file_ids: list[str] | None = None
        self.permissions: CopilotPermissions | None = None
        self.outcome: SendOutcome | None = None

    @property
    def platform_billed(self) -> bool:
        return self.session.metadata.llm_auth_provider == "platform"

    async def queue_follow_up(self) -> bool:
        """Add the message to the chat's running turn. False if the chat has
        no running turn to take it."""
        user_id = self.caller.user_id
        try:
            await queue_pending_for_http(
                session_id=self.chat_id,
                user_id=user_id,
                organization_id=self.session.organization_id,
                team_id=self.session.team_id,
                message=self.follow_up_text,
                context=self.request.context,
                file_ids=self.request.file_ids,
                folder_ids=self.request.folder_ids,
                expert_id=self.session.expert_id,
                client_message_id=self.client_message_id,
                # An outside app's stamp; a message sent in AutoGPT queues
                # with none.
                metadata=self.message_metadata if self.caller.client else None,
                # Queued, the message is in the interview all the same.
                on_queued=(
                    (lambda: typed_message_accepted(user_id))
                    if self.interview_plan is not None
                    else None
                ),
            )
        except ChatRefusal as refusal:
            # The turn ended before the message joined it: the message starts
            # the next one. Any other refusal, someone else's running turn
            # among them, is the send's answer.
            if refusal.code != "send_again":
                raise
            return False
        return True
