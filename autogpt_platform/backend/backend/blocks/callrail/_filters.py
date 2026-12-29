"""Filters that the call list and the call summary share."""

from typing import Literal

from backend.sdk import SchemaField

from ._api import Params, record_id
from ._periods import PeriodInput


def company_field(what: str) -> str:
    return SchemaField(
        default="",
        description=f"Only this company's {what}, by ID from Find CallRail Companies",
    )


def company_param(company_id: str) -> Params:
    if not company_id.strip():
        return []
    return [("company_id", record_id(company_id, "COM", "company"))]


class CallFilterInput(PeriodInput):
    direction: Literal["any", "inbound", "outbound"] = SchemaField(
        default="any", description="inbound is customers calling you"
    )
    min_duration_seconds: int = SchemaField(
        default=0, ge=0, description="Only calls at least this long", advanced=True
    )
    company_id: str = company_field("calls")
    tracker_id: str = SchemaField(
        default="",
        description="Only calls to this tracker, by ID from Find CallRail Trackers",
    )

    def tracker(self) -> str:
        if not self.tracker_id.strip():
            return ""
        return record_id(self.tracker_id, "TRK", "tracker")

    def shared_params(self) -> Params:
        shortest = self.min_duration_seconds
        return [
            *self.period_params(),
            *company_param(self.company_id),
            *([("min_duration", str(shortest))] if shortest else []),
        ]
