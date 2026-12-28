"""Publish Deputy shifts, which shows them to staff."""

import logging
from asyncio import sleep, timeout
from typing import Literal

from pydantic import BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)
from backend.util.request import HTTPServerError

from ._api import (
    DeputyAPI,
    DeputyError,
    DeputyUnavailableError,
    refused,
)
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    DeputyCredentials,
    DeputyCredentialsInput,
    deputy_credentials_field,
)
from ._records import V2Record
from ._shifts import Shift, query_shifts

logger = logging.getLogger(__name__)

Notify = Literal["email_and_push", "sms", "sms_email_and_push", "none"]
_MODES: dict[Notify, str] = {
    "email_and_push": "PUBLISH_NOTIFICATION_EMAIL_PUSH",
    "sms": "PUBLISH_NOTIFICATION_SMS",
    "sms_email_and_push": "PUBLISH_NOTIFICATION_SMS_EMAIL_PUSH",
    "none": "PUBLISH_NOTIFICATION_NONE",
}
# Deputy publishes in the background; how long to wait between looks.
CHECK_AFTER_SECONDS = (1, 2, 4, 8)
# Slow replies must not cost the run its answer, since the shifts are out by then.
CHECK_FOR_SECONDS = 60


class PublishResult(BaseModel):
    published: list[int] = Field(default_factory=list)
    unconfirmed: list[int] = Field(default_factory=list)
    already_published: list[int] = Field(default_factory=list)


class DeputyPublishShiftsBlock(Block):
    """Show finished shifts to staff and tell them."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: DeputyCredentialsInput = deputy_credentials_field()
        shift_ids: list[int] = SchemaField(
            description="The shifts to publish, up to 100",
            min_length=1,
            max_length=100,
        )
        notify: Notify = SchemaField(
            default="email_and_push",
            description=(
                "How Deputy tells staff. Text messages can cost the business "
                "extra. none still makes the shifts visible"
            ),
            advanced=False,
        )

    class Output(BlockSchemaOutput):
        published_ids: list[int] = SchemaField(
            description="Shifts this run published and staff can now see. Deputy "
            "does not say whether each notification arrived"
        )
        unconfirmed_ids: list[int] = SchemaField(
            description=(
                "Shifts Deputy did not refuse but does not show as published "
                "yet. Check Deputy before publishing them again"
            )
        )
        already_published_ids: list[int] = SchemaField(
            description="Shifts left alone because staff could already see them, "
            "so nobody was notified again"
        )

    def __init__(self):
        super().__init__(
            id="aaedac8e-2826-463a-8d3f-0308de3990a3",
            description=(
                "Publish draft shifts in Deputy, as they are there at that "
                "moment: staff can see them from then on, open ones can be "
                "claimed, and Deputy notifies people the way you choose. If "
                "Deputy finds a problem, nothing is published."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyPublishShiftsBlock.Input,
            output_schema=DeputyPublishShiftsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "shift_ids": [714]},
            test_output=[
                ("published_ids", [714]),
                ("unconfirmed_ids", []),
                ("already_published_ids", []),
            ],
            test_mock={"publish": lambda *args: PublishResult(published=[714])},
            effect=BlockEffect.EXTERNAL,
            display_name="Publish Deputy Shifts",
        )

    @staticmethod
    async def publish(
        credentials: DeputyCredentials, shift_ids: list[int], notify: Notify
    ) -> PublishResult:
        api = DeputyAPI(credentials)
        shifts = await _find_shifts(api, list(dict.fromkeys(shift_ids)))
        drafts = [shift for shift in shifts if not shift.published]
        result = PublishResult(
            already_published=[shift.id for shift in shifts if shift.published]
        )
        if drafts:
            await _publish(api, drafts, notify)
            ids = [shift.id for shift in drafts]
            confirmed = await _confirmed(api, ids)
            result.published = [id for id in ids if id in confirmed]
            result.unconfirmed = [id for id in ids if id not in confirmed]
        return result

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        result = await self.publish(
            credentials, input_data.shift_ids, input_data.notify
        )
        yield "published_ids", result.published
        yield "unconfirmed_ids", result.unconfirmed
        yield "already_published_ids", result.already_published


async def _find_shifts(api: DeputyAPI, ids: list[int]) -> list[Shift]:
    shifts = [
        shift
        for shift in await query_shifts(api, [("Id", "in", ids)])
        if shift.id in ids
    ]
    found = {shift.id for shift in shifts}
    if missing := [str(id) for id in ids if id not in found]:
        raise ValueError(
            f"Deputy shows no shift {', '.join(missing)} to the connected person, "
            "so nothing was published. Look the shifts up with List Deputy Shifts."
        )
    return shifts


async def _publish(api: DeputyAPI, drafts: list[Shift], notify: Notify) -> None:
    """https://developer.deputy.com/reference/scheduleshiftv2controller_publish"""
    reply = await api.write(
        _PublishReply,
        "/management/v2/shifts:publish",
        {
            "shiftIds": [shift.id for shift in drafts],
            "notificationMode": _MODES[notify],
            # Only the shifts named, not all the locations this person manages.
            "isAllLocationsMode": False,
            # Deputy's own checks stay on.
            "force": False,
            "start": min(shift.date for shift in drafts),
            "end": max(shift.end[:10] or shift.date for shift in drafts),
        },
    )
    problems = reply.data.validation.errors
    if problems or not reply.success:
        reasons = "; ".join(problem.text() for problem in problems)
        raise DeputyError(refused(reasons or "the shifts were not published"), 400)


async def _confirmed(api: DeputyAPI, ids: list[int]) -> set[int]:
    """Which shifts show as published. Failing to look is no failure to
    publish, so whatever could not be seen is left unconfirmed."""
    done: set[int] = set()
    try:
        async with timeout(CHECK_FOR_SECONDS):
            for seconds in CHECK_AFTER_SECONDS:
                await sleep(seconds)
                shifts = await query_shifts(api, [("Id", "in", ids)])
                done = {shift.id for shift in shifts if shift.published}
                if done.issuperset(ids):
                    break
    except (DeputyError, DeputyUnavailableError, HTTPServerError, TimeoutError) as e:
        logger.warning(f"Deputy publish check failed: {type(e).__name__}")
    return done


class _Problem(V2Record):
    reason: str = ""
    employee_name: str = ""

    def text(self) -> str:
        return f"{self.employee_name}: {self.reason}".removeprefix(": ")


class _Validation(V2Record):
    errors: list[_Problem] = Field(default_factory=list)


class _PublishData(V2Record):
    validation: _Validation = Field(default_factory=_Validation)


class _PublishReply(V2Record):
    success: bool = True
    data: _PublishData = Field(default_factory=_PublishData)
