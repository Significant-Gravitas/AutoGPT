import asyncio
import logging

from backend.api.features.experts.models import EXPERT_NAME_MAX_LENGTH, CheckedExpert
from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._person import PersonUse
from backend.copilot.constants import AUTOPILOT_NAME, is_copilot_synthetic_id
from backend.copilot.expert_check import checked_expert
from backend.data.db_accessors import expert_check_db
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField
from backend.notifications.owner_email_body import (
    EXPERT_SENDER,
    WORKFLOW_SENDER,
    BodyFormat,
    InlineImage,
    image_sources,
)
from backend.notifications.owner_email_images import fetch_images
from backend.util.background import spawn_background_task
from backend.util.clients import get_notification_manager_client
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
)

logger = logging.getLogger(__name__)
_SENDER_LOOKUP_TIMEOUT_SECONDS = 2
_SENDER_LOOKUP_CANCEL_GRACE_SECONDS = 1


class SendEmailToMeBlock(Block):
    person_use = PersonUse.THEIR_ACCOUNT

    class Input(BlockSchemaInput):
        subject: str = SchemaField(
            description="Subject of the email", placeholder="Your weekly summary"
        )
        body: str = SchemaField(
            description=(
                "Body of the email, written in the chosen format. Images "
                "(![alt](workspace://<file_id>) or an https:// URL in Markdown, <img> "
                "in HTML) are attached to the email."
            ),
            placeholder="Here is what I found this week...",
        )
        body_format: BodyFormat = SchemaField(
            description=(
                "How the body is written: Markdown, plain text, or HTML (scripts, "
                "forms and styles are removed)"
            ),
            default=BodyFormat.MARKDOWN,
        )
        link: str = SchemaField(
            description="Optional web link to show as a button, e.g. to the full result",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(description="Status of the email sending operation")

    def __init__(self):
        super().__init__(
            id="38997608-a57a-4e11-971c-b83a5332e80b",
            description=(
                "Email yourself: sends a message to your own inbox, at your account's "
                "email address, from the platform, with no email account to sign in "
                "to. Use it for "
                '"email me" or "send it to myself": a result, a summary or a '
                "recurring digest. It can't send to anyone else; to email other "
                "people, use Gmail or SMTP."
            ),
            categories={BlockCategory.OUTPUT, BlockCategory.COMMUNICATION},
            input_schema=SendEmailToMeBlock.Input,
            output_schema=SendEmailToMeBlock.Output,
            test_input={"subject": "Test Email", "body": "This is a test email."},
            test_output=[("status", "Email sent to your account address")],
            test_mock={"send_to_owner": lambda *args, **kwargs: None},
            # The only recipient is the account owner: a self-DM, not a send to
            # someone outside the platform.
            capability_kind="service",
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    async def run(
        self,
        input_data: Input,
        *,
        user_id: str,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        try:
            sources = await asyncio.to_thread(
                image_sources, input_data.body, input_data.body_format
            )
            lookup = asyncio.create_task(_sender_name(user_id, execution_context))
            try:
                images = await fetch_images(sources, execution_context)
            except BaseException:
                lookup.cancel()
                await asyncio.gather(lookup, return_exceptions=True)
                raise
            sender_name = await lookup
            # A service call can consume the run's cancellation and still return.
            raise_a_dropped_cancel()
            await self.send_to_owner(
                user_id,
                input_data.subject,
                input_data.body,
                input_data.link or None,
                input_data.body_format,
                images,
                sender_name=sender_name,
            )
        except (ValueError, RuntimeError, TimeoutError) as e:
            yield "error", str(e)
            return
        yield "status", "Email sent to your account address"

    @staticmethod
    async def send_to_owner(
        user_id: str,
        subject: str,
        body: str,
        link: str | None,
        body_format: BodyFormat,
        images: list[InlineImage],
        sender_name: str | None,
    ) -> None:
        await get_notification_manager_client().send_owner_email(
            user_id, subject, body, link, body_format, images, sender_name=sender_name
        )


async def _sender_name(user_id: str, context: ExecutionContext) -> str | None:
    """Use the verified expert's name first. Otherwise a workflow takes
    precedence over chat, where an expert chat gets "your expert" and an
    ordinary chat gets Otto. With no source the renderer defaults to AutoGPT.

    Check the name length here too so an invalid name falls back before
    the notification service can reject the whole message.
    """
    fallback = None
    if context.graph_id and not is_copilot_synthetic_id(context.graph_id):
        fallback = WORKFLOW_SENDER
    elif context.session_id:
        fallback = EXPERT_SENDER if context.expert_id else AUTOPILOT_NAME
    if not context.expert_id:
        return fallback

    # A chat turn already checked its expert. A workflow runs outside that turn.
    check = checked_expert(user_id, context.expert_id)
    if check is None:
        check = await _lookup_expert(user_id, context.expert_id)
    if check is None or (check.organization_id, check.team_id) != (
        context.organization_id,
        context.team_id,
    ):
        return fallback
    name = check.expert.name.strip()
    return name if 0 < len(name) <= EXPERT_NAME_MAX_LENGTH else fallback


async def _lookup_expert(user_id: str, expert_id: str) -> CheckedExpert | None:
    """Bound the wait for a name even if the database call drops a cancel."""

    async def read() -> CheckedExpert | None:
        try:
            return await expert_check_db().check_private_expert(user_id, expert_id)
        except (ExpertNotFoundError, ExpertPrivateTenancyNotFoundError):
            logger.debug("The expert for an owner email is no longer available")
        except Exception:
            logger.warning(
                "Could not identify the expert for an owner email", exc_info=True
            )
        return None

    # Only this read can outlive the block. It cannot send an email.
    task = spawn_background_task(read(), name="owner-email-expert")
    try:
        done, _ = await asyncio.wait([task], timeout=_SENDER_LOOKUP_TIMEOUT_SECONDS)
        if done:
            return task.result()
        logger.warning("Timed out identifying the expert for an owner email")
        return None
    finally:
        if not task.done():
            task.cancel()
            # Give cleanup a turn, then stop a call that lost its first cancel.
            retry = task.get_loop().call_later(
                _SENDER_LOOKUP_CANCEL_GRACE_SECONDS, task.cancel
            )
            task.add_done_callback(lambda _: retry.cancel())
