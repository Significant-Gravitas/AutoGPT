from typing import Annotated

from pydantic import StringConstraints

from backend.blocks._person import PersonUse
from backend.sdk import (
    APIKeyCredentials,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import (
    TEST_BUSINESS_ID,
    TEST_CREDENTIALS,
    TEST_INPUT,
    GradesBlockBase,
    GradesBusinessInput,
)

Email = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    ),
]


class GradesSendReviewRequestBlock(GradesBlockBase):
    """https://app.grades.com/openapi.json (POST /v1/companies/{company}/review-requests)"""

    person_use = PersonUse.CANT_TELL

    class Input(GradesBusinessInput):
        email: Email = SchemaField(description="Email address of the customer")
        name: str = SchemaField(
            default="",
            max_length=255,
            description="Name of the customer, used in the greeting",
        )
        external_ref: str = SchemaField(
            default="",
            max_length=100,
            description=(
                "A stable reference such as an order or job number. A request "
                "with the same reference is never sent twice."
            ),
        )
        delay_minutes: int = SchemaField(
            default=0,
            ge=0,
            le=43200,
            description="Minutes to wait before sending, up to 30 days",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        request_id: str = SchemaField(description="ID of the review request")
        status: str = SchemaField(
            description="Status of the request, such as pending or sent"
        )
        existing: bool = SchemaField(
            description=(
                "True when a request with this reference already exists, so no "
                "new request was created"
            )
        )
        note: str = SchemaField(
            description="Why the request waits instead of going out, when it does"
        )

    def __init__(self):
        super().__init__(
            id="344f2b47-2732-47dc-a3bf-4023c90d9349",
            description=(
                "Email one real customer of a business a request to leave a review. "
                "It uses the business's Grades.com review request campaign. Ask "
                "every customer the same way: never only the happy ones, and never "
                "offer anything in return for a review."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.COMMUNICATION},
            input_schema=self.Input,
            output_schema=self.Output,
            effect=BlockEffect.EXTERNAL,
            test_input={
                **TEST_INPUT,
                "business_id": TEST_BUSINESS_ID,
                "email": "sam@example.com",
                "external_ref": "order-1001",
            },
            test_credentials=TEST_CREDENTIALS,
            test_mock={
                "request": lambda *_, **__: {
                    "data": {"id": "rr_1", "status": "pending"},
                    "meta": {"existing": False},
                }
            },
            test_output=[
                ("request_id", "rr_1"),
                ("status", "pending"),
                ("existing", False),
            ],
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        data = await self.request(
            credentials,
            "POST",
            f"/companies/{input_data.business_id}/review-requests",
            body=_request_body(input_data),
        )
        request = data.get("data") or {}
        meta = data.get("meta") or {}
        yield "request_id", str(request.get("id") or "")
        yield "status", str(request.get("status") or "")
        yield "existing", bool(meta.get("existing"))
        held = request.get("held_message") or (meta.get("held") or {}).get("message")
        if held:
            yield "note", str(held)


def _request_body(input_data: GradesSendReviewRequestBlock.Input) -> dict:
    contact: dict[str, str] = {"email": input_data.email}
    if input_data.name.strip():
        contact["name"] = input_data.name.strip()
    # Email only: a text message needs the customer's recorded consent, which
    # this block cannot check.
    body: dict = {"contact": contact, "channels": ["email"]}
    if input_data.external_ref.strip():
        body["external_ref"] = input_data.external_ref.strip()
    if input_data.delay_minutes:
        body["delay_minutes"] = input_data.delay_minutes
    return body
