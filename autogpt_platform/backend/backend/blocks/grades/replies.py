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
    TEST_REVIEW_ID,
    GradesBlockBase,
    GradesBusinessInput,
    GradesId,
)


class GradesDraftReplyBlock(GradesBlockBase):
    """https://app.grades.com/openapi.json
    (POST /v1/companies/{company}/reviews/{review}/reply-draft)"""

    person_use = PersonUse.CANT_TELL

    class Input(GradesBusinessInput):
        review_id: GradesId = SchemaField(
            description="ID of the review, from the Grades.com Search Reviews block"
        )
        instructions: str = SchemaField(
            default="",
            max_length=1000,
            description="Optional wishes for the reply, such as what to mention or avoid",
        )

    class Output(BlockSchemaOutput):
        draft: str = SchemaField(
            description="The suggested reply. Nothing is saved or posted."
        )
        needs_review: bool = SchemaField(
            description="True when a person should check the draft before using it"
        )
        remaining_this_month: int = SchemaField(
            description="AI drafts left on the business's plan this month"
        )

    def __init__(self):
        super().__init__(
            id="7bc36778-9194-495d-a25f-213d16077609",
            description=(
                "Write a suggested reply to one review in the business's own voice. "
                "It only returns text: nothing is saved or posted. Each run uses "
                "one AI draft of the business's Grades.com plan for the month."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.AI},
            input_schema=self.Input,
            output_schema=self.Output,
            # Nothing is posted, but each run spends one of the plan's AI drafts.
            effect=BlockEffect.EXTERNAL_JUDGED,
            test_input={
                **TEST_INPUT,
                "business_id": TEST_BUSINESS_ID,
                "review_id": TEST_REVIEW_ID,
            },
            test_credentials=TEST_CREDENTIALS,
            test_mock={
                "request": lambda *_, **__: {
                    "data": {
                        "draft": "Thank you, Sam!",
                        "needs_review": False,
                        "remaining_this_month": 99,
                    }
                }
            },
            test_output=[
                ("draft", "Thank you, Sam!"),
                ("needs_review", False),
                ("remaining_this_month", 99),
            ],
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        wishes = input_data.instructions.strip()
        data = await self.request(
            credentials,
            "POST",
            f"/companies/{input_data.business_id}/reviews/{input_data.review_id}"
            "/reply-draft",
            body={"instructions": wishes} if wishes else {},
        )
        result = data.get("data") or {}
        if not result.get("draft"):
            raise ValueError("The draft is not ready yet. Try again in a minute.")
        yield "draft", str(result["draft"])
        yield "needs_review", bool(result.get("needs_review"))
        if result.get("remaining_this_month") is not None:
            yield "remaining_this_month", int(result["remaining_this_month"])
