"""A call as CallRail returns it, and as the blocks show it.

https://apidocs.callrail.com/#listing-all-calls
"""

from typing import Any

from pydantic import AliasChoices, Field, model_validator

from ._records import LEAD_FIELDS, Lead, Text

CALL_FIELDS = [
    *LEAD_FIELDS,
    "call_type",
    "campaign",
    "company_id",
    "first_call",
    "keywords",
    "landing_page_url",
    "medium",
    "source",
    "source_name",
    "tracker_id",
]
DETAIL_FIELDS = [
    *CALL_FIELDS,
    "call_highlights",
    "call_summary",
    "lead_explanation",
    "lead_score",
    "prior_calls",
    "sentiment",
]


class CallRailCall(Lead):
    start_time: str = ""
    direction: str = Field(default="", description="inbound or outbound")
    answered: bool | None = None
    voicemail: bool | None = Field(
        default=None, description="Whether the call ended with a voicemail"
    )
    call_type: str = Field(
        default="",
        description="e.g. answered, abandoned when the caller hung up first, "
        "voicemail_transcription or outbound",
    )
    duration_seconds: int | None = Field(
        default=None, validation_alias=AliasChoices("duration_seconds", "duration")
    )
    customer_city: str = ""
    customer_state: str = ""
    first_call: bool | None = Field(
        default=None, description="Whether it is this caller's first call"
    )
    tracking_phone_number: str = Field(default="", description="The number they dialed")
    tracker_id: str = ""
    tracker_name: str = Field(
        default="", validation_alias=AliasChoices("tracker_name", "source_name")
    )
    agent_email: str = Field(default="", description="The CallRail user who answered")
    has_recording: bool = False

    @model_validator(mode="before")
    @classmethod
    def _note_the_recording(cls, data: Any) -> Any:
        # The addresses themselves stay out: the player's opens the recording
        # with a key that is part of it.
        if isinstance(data, dict) and data.get("recording"):
            return {**data, "has_recording": True}
        return data


class CallRailCallDetails(CallRailCall):
    prior_calls: int | None = Field(
        default=None, description="Earlier calls from this customer to this company"
    )
    call_highlights: list[Text] = Field(default_factory=list)
    call_summary: Text = ""
    sentiment: Text = ""
    lead_score: Text = ""
    lead_explanation: Text = ""


TEST_CALL = {
    "id": "CAL8154748ae6bd4e278a7cddd38a662f4f",
    "start_time": "2026-11-02T11:27:48.119-06:00",
    "direction": "inbound",
    "answered": True,
    "voicemail": False,
    "call_type": "answered",
    "duration": 184,
    "customer_name": "Sam Patel",
    "customer_phone_number": "+13035550131",
    "customer_city": "Denver",
    "customer_state": "CO",
    "tracking_phone_number": "+13035550191",
    "source": "Google Ads",
    "source_name": "Google Ads number",
    "medium": "PPC",
    "campaign": "Spring tune-up",
    "first_call": True,
    "tags": ["Quote"],
    "value": 250,
    "company_id": "COM8154748ae6bd4e278a7cddd38a662f4f",
    "company_name": "Patel Plumbing",
    "tracker_id": "TRK8154748ae6bd4e278a7cddd38a662f4f",
}
