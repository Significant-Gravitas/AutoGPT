"""Qualify a CallRail call, or mark it as spam.

https://apidocs.callrail.com/#updating-a-call
"""

from decimal import Decimal
from typing import Any, Literal

from pydantic import model_validator

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._accounts import AccountInput, account_path
from ._api import CallRailAPI, CallRailError, record_id
from ._calls import TEST_CALL
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, CallRailCredentials
from ._records import Record

_CHECK_FIRST = "Check the call in CallRail before trying again."
_CALL_ID_FIELD = "The call's ID, from Find CallRail Calls"


class CallRailUpdateCallBlock(Block):
    """Add a note or tags, or set the lead status or value."""

    person_use = PersonUse.CANT_TELL

    class Input(AccountInput):
        call_id: str = SchemaField(description=_CALL_ID_FIELD)
        note: str = SchemaField(
            default="",
            description="Added below the call's note, unless it is already in it",
        )
        replace_note: bool = SchemaField(
            default=False,
            description="Put the note in place of the one already there",
            advanced=True,
        )
        tags: list[str] = SchemaField(
            default_factory=list,
            description="Tags to add. A name CallRail doesn't know yet becomes a new "
            "tag in that company",
        )
        replace_tags: bool = SchemaField(
            default=False,
            description="Put the tags in place of the ones already there",
            advanced=True,
        )
        lead_status: Literal["unchanged", "good_lead", "not_a_lead", "not_scored"] = (
            SchemaField(
                default="unchanged",
                description="How to score the call; not_scored clears the score. "
                "A caller already marked as a good lead on another call shows "
                "previously_marked_good_lead on this one",
            )
        )
        value: float | None = SchemaField(
            default=None,
            ge=0,
            le=1_000_000_000,
            description="What the call is worth, e.g. 250. Empty leaves it unchanged",
        )

        @model_validator(mode="after")
        def _changes_something(self):
            if self.replace_note and not self.note.strip():
                raise ValueError("Give the note to put in place of the old one.")
            if self.replace_tags and not self.tag_names():
                raise ValueError("Give the tags to put in place of the old ones.")
            if not (self.note.strip() or self.tag_names() or self.other_changes()):
                raise ValueError("Give a note, tags, a lead status or a value.")
            return self

        def tag_names(self) -> list[str]:
            names = (tag.strip() for tag in self.tags)
            return list(dict.fromkeys(name for name in names if name))

        def other_changes(self) -> dict[str, Any]:
            """Everything but the note, which can depend on the one there."""
            changes: dict[str, Any] = {}
            if tags := self.tag_names():
                changes |= {"tags": tags, "append_tags": not self.replace_tags}
            if self.lead_status != "unchanged":
                scored = self.lead_status != "not_scored"
                changes["lead_status"] = self.lead_status if scored else None
            if self.value is not None:
                changes["value"] = _amount(self.value)
            return changes

    class Output(BlockSchemaOutput):
        call_id: str = SchemaField(description="ID of the call")
        updated: list[str] = SchemaField(
            description="What was set: note, tags, lead_status or value. Empty when "
            "the note was already there and nothing else was given"
        )

    def __init__(self):
        super().__init__(
            id="1a47a9d4-6471-4da8-bc81-394b10f33379",
            description=(
                "Add a note or tags to a CallRail call, or set its lead status or "
                "value. Existing notes and tags are kept unless you choose to "
                "replace them. The API key needs Allow Writes turned on."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.CRM},
            input_schema=CallRailUpdateCallBlock.Input,
            output_schema=CallRailUpdateCallBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "call_id": TEST_CALL["id"],
                "tags": ["Quote"],
                "lead_status": "good_lead",
            },
            test_output=[
                ("call_id", TEST_CALL["id"]),
                ("updated", ["tags", "lead_status"]),
            ],
            test_mock={
                "update_call": lambda credentials, data: ["tags", "lead_status"]
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Update CallRail Call",
        )

    @staticmethod
    async def update_call(credentials: CallRailCredentials, data: Input) -> list[str]:
        call_id = record_id(data.call_id, "CAL", "call")
        changes = data.other_changes()
        api = CallRailAPI(credentials)
        path = f"{await account_path(api, data.account)}/calls/{call_id}.json"
        note = data.note.strip()
        if note and not data.replace_note:
            # CallRail puts the note it is sent in place of the old one.
            current = (await api.get(_Note, path, [("fields", "note")])).note
            note = "" if _has_lines(current, note) else _below(current, note)
        if note:
            changes = {"note": note, **changes}
        if not changes:
            return []
        try:
            await api.update(path, changes, if_unknown=_CHECK_FIRST)
        except CallRailError as error:
            if error.status_code == 400 and data.lead_status == "good_lead":
                raise CallRailError(_MAYBE_GOOD_ALREADY, 400) from None
            raise
        return [name for name in changes if name != "append_tags"]

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        updated = await self.update_call(credentials, input_data)
        yield "call_id", input_data.call_id.strip()
        yield "updated", updated


class CallRailMarkCallAsSpamBlock(Block):
    """Kept apart from the other changes because it can't be taken back here and
    changes what the caller hears."""

    person_use = PersonUse.CANT_TELL

    class Input(AccountInput):
        call_id: str = SchemaField(description=_CALL_ID_FIELD)

    class Output(BlockSchemaOutput):
        call_id: str = SchemaField(description="ID of the call marked as spam")

    def __init__(self):
        super().__init__(
            id="4d25cb5a-1c78-43e4-8805-0fd69077bc25",
            description=(
                "Mark a CallRail call as spam. CallRail then challenges this "
                "caller on later calls, and takes a call from the current billing "
                "cycle off the call log, reports and bill. It can't be undone "
                "from here. The API key needs Allow Writes turned on."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.CRM},
            input_schema=CallRailMarkCallAsSpamBlock.Input,
            output_schema=CallRailMarkCallAsSpamBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "call_id": TEST_CALL["id"],
            },
            test_output=[("call_id", TEST_CALL["id"])],
            test_mock={"mark_as_spam": lambda credentials, data: TEST_CALL["id"]},
            effect=BlockEffect.EXTERNAL,
            display_name="Mark CallRail Call as Spam",
        )

    @staticmethod
    async def mark_as_spam(credentials: CallRailCredentials, data: Input) -> str:
        call_id = record_id(data.call_id, "CAL", "call")
        api = CallRailAPI(credentials)
        path = f"{await account_path(api, data.account)}/calls/{call_id}.json"
        await api.update(path, {"spam": True}, if_unknown=_CHECK_FIRST)
        return call_id

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        yield "call_id", await self.mark_as_spam(credentials, input_data)


_MAYBE_GOOD_ALREADY = (
    "CallRail did not accept this change. If the caller was already marked as a "
    "good lead on an earlier call, CallRail won't mark this one too: leave "
    "lead_status unchanged. Otherwise check the other inputs."
)


class _Note(Record):
    note: str = ""


def _amount(value: float) -> str:
    amount = Decimal(str(value))
    if amount != round(amount, 2):
        raise ValueError(f"{value} has more than two decimal places.")
    return f"{amount:.2f}"


def _has_lines(current: str, note: str) -> bool:
    """Whether the note's lines are already there, one after the other, so that
    running twice doesn't add it twice."""
    return f"\n{_lines(note)}\n" in f"\n{_lines(current)}\n"


def _lines(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _below(current: str, note: str) -> str:
    return f"{current.rstrip()}\n\n{note}" if current.strip() else note
