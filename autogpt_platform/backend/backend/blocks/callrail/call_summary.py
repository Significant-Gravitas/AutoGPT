"""Count a period's calls by what brought them in."""

from typing import Literal

from pydantic import AliasChoices, BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._accounts import account_path
from ._api import CallRailAPI, Params
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, CallRailCredentials
from ._filters import CallFilterInput
from ._records import Record, Text

_FIELDS = [
    "total_calls",
    "answered_calls",
    "missed_calls",
    "first_time_callers",
    "average_duration",
    "leads",
]
_DATE_LENGTH = len("2026-11-02")


class CallCounts(Record):
    total_calls: int
    answered_calls: int | None = None
    missed_calls: int | None = None
    first_time_callers: int | None = None
    average_duration_seconds: int | None = Field(
        default=None,
        validation_alias=AliasChoices("average_duration_seconds", "average_duration"),
    )
    leads: int | None = None


class CallGroup(CallCounts):
    name: Text = Field(
        default="",
        validation_alias=AliasChoices("name", "key"),
        description="The source, campaign or other group; empty when CallRail has none",
    )


class CallSummary(BaseModel):
    totals: CallCounts
    groups: list[CallGroup]
    ungrouped_calls: int
    first_day: str
    last_day: str
    time_zone: str


_TEST_SUMMARY = CallSummary(
    totals=CallCounts(total_calls=160, answered_calls=136, missed_calls=24, leads=46),
    groups=[
        CallGroup(name="Google Ads", total_calls=130, missed_calls=20, leads=40),
        CallGroup(name="Billboard", total_calls=30, missed_calls=4, leads=6),
    ],
    ungrouped_calls=0,
    first_day="2026-11-01",
    last_day="2026-11-30",
    time_zone="America/Chicago",
)


class CallRailCallSummaryBlock(Block):
    """https://apidocs.callrail.com/#summarizing-call-data"""

    person_use = PersonUse.CANT_TELL

    class Input(CallFilterInput):
        group_by: Literal[
            "source",
            "campaign",
            "keywords",
            "landing_page",
            "referrer",
            "tracker",
            "company",
        ] = SchemaField(default="source", description="What to compare calls by")

        def params(self) -> Params:
            tracker = self.tracker()
            return [
                *self.shared_params(),
                ("group_by", self.group_by),
                ("fields", ",".join(_FIELDS)),
                # Said even for any, since CallRail doesn't say what it assumes.
                ("direction", "all" if self.direction == "any" else self.direction),
                *([("tracker_ids[]", tracker)] if tracker else []),
            ]

    class Output(BlockSchemaOutput):
        totals: CallCounts = SchemaField(
            description="All calls in the period. leads counts those marked as good"
        )
        groups: list[CallGroup] = SchemaField(
            description="The same counts for each group, most calls first"
        )
        ungrouped_calls: int = SchemaField(
            description="Calls in the totals that are in none of the groups"
        )
        first_day: str = SchemaField(description="First day counted")
        last_day: str = SchemaField(description="Last day counted")
        time_zone: str = SchemaField(description="The time zone the days are in")

    def __init__(self):
        super().__init__(
            id="493e0a97-8fba-432c-8925-c188dbcdef1c",
            description=(
                "Count a period's calls by marketing source, campaign, keyword or "
                "another group: answered, missed, first-time callers, average "
                "length and good leads. Shows which marketing makes customers call."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=CallRailCallSummaryBlock.Input,
            output_schema=CallRailCallSummaryBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-01",
                "end_date": "2026-11-30",
            },
            test_output=[
                ("totals", _TEST_SUMMARY.totals),
                ("groups", _TEST_SUMMARY.groups),
                ("ungrouped_calls", 0),
                ("first_day", "2026-11-01"),
                ("last_day", "2026-11-30"),
                ("time_zone", "America/Chicago"),
            ],
            test_mock={"summarize": lambda credentials, data: _TEST_SUMMARY},
            effect=BlockEffect.READ,
            display_name="CallRail Call Summary",
        )

    @staticmethod
    async def summarize(credentials: CallRailCredentials, data: Input) -> CallSummary:
        params = data.params()
        api = CallRailAPI(credentials)
        account = await account_path(api, data.account)
        reply = await api.get(_SummaryReply, f"{account}/calls/summary.json", params)
        grouped = sum(group.total_calls for group in reply.grouped_results)
        return CallSummary(
            totals=reply.total_results,
            groups=sorted(
                reply.grouped_results, key=lambda group: group.total_calls, reverse=True
            ),
            ungrouped_calls=max(0, reply.total_results.total_calls - grouped),
            first_day=reply.start_date[:_DATE_LENGTH],
            last_day=reply.end_date[:_DATE_LENGTH],
            time_zone=reply.time_zone,
        )

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        summary = await self.summarize(credentials, input_data)
        yield "totals", summary.totals
        yield "groups", summary.groups
        yield "ungrouped_calls", summary.ungrouped_calls
        yield "first_day", summary.first_day
        yield "last_day", summary.last_day
        yield "time_zone", summary.time_zone


class _SummaryReply(Record):
    start_date: str
    end_date: str
    time_zone: str
    total_results: CallCounts
    grouped_results: list[CallGroup] = Field(default_factory=list)
