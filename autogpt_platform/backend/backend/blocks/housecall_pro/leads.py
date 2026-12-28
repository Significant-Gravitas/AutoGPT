"""Add a lead to Housecall Pro."""

from pydantic import BaseModel, Field, field_validator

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

from ._api import HousecallProAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    HousecallProCredentials,
    HousecallProCredentialsInput,
    housecall_pro_credentials_field,
)
from ._records import PersonRecord, RecordId, Text
from .customers import not_blank


class HousecallProLead(BaseModel):
    id: str
    number: str = Field(default="", description="The lead's number in Housecall Pro")
    status: str = Field(default="", description="open, won or lost")
    customer_id: str = ""
    customer: str = Field(default="", description="The customer's name")
    lead_source: str = ""


class _LeadRecord(BaseModel):
    id: RecordId
    number: Text = ""
    status: Text = ""
    customer: PersonRecord | None = None
    lead_source: Text = ""

    def lead(self) -> HousecallProLead:
        return HousecallProLead(
            id=self.id,
            number=self.number,
            status=self.status,
            customer_id=self.customer.id if self.customer else "",
            customer=self.customer.name if self.customer else "",
            lead_source=self.lead_source,
        )


_TEST_LEAD = HousecallProLead(
    id="lea_1",
    number="77",
    status="open",
    customer_id="cus_1",
    customer="Sam Patel",
    lead_source="Website",
)


class HousecallProCreateLeadBlock(Block):
    """Add a lead for the office to follow up."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: HousecallProCredentialsInput = housecall_pro_credentials_field()
        customer_id: str = SchemaField(
            description=(
                "Customer ID from Find Housecall Pro Customers or Create "
                "Housecall Pro Customer"
            ),
            min_length=1,
        )
        note: str = SchemaField(
            description="What they need, such as 'Wants a quote for a new furnace'",
            min_length=1,
        )
        address_id: str = SchemaField(
            default="",
            description="ID of the service address the lead is about",
            advanced=False,
        )
        lead_source: str = SchemaField(
            default="",
            description=(
                "Where the lead came from, named as in Housecall Pro's own lead "
                "sources. It leaves out a name it does not have, without an error"
            ),
        )

        _required_not_blank = field_validator("customer_id", "note")(not_blank)

    class Output(BlockSchemaOutput):
        lead: HousecallProLead = SchemaField(description="The new lead")
        lead_id: str = SchemaField(description="ID of the new lead")

    def __init__(self):
        super().__init__(
            id="a22048bf-2031-40c4-8f7e-350a26cfb365",
            description=(
                "Add a lead to Housecall Pro for a customer who is already "
                "there, for the office to follow up. It schedules no work and "
                "sends no estimate. If the company gets API leads in its Job "
                "Inbox, Housecall Pro may text the customer an automatic reply; "
                "that can't be turned off here. Every run adds another lead."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProCreateLeadBlock.Input,
            output_schema=HousecallProCreateLeadBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "customer_id": "cus_1",
                "note": "Wants a quote for a new furnace",
                "lead_source": "Website",
            },
            test_output=[("lead", _TEST_LEAD), ("lead_id", _TEST_LEAD.id)],
            test_mock={"create_lead": lambda *args: _TEST_LEAD},
            effect=BlockEffect.EXTERNAL,
            display_name="Create Housecall Pro Lead",
        )

    @staticmethod
    async def create_lead(
        credentials: HousecallProCredentials, input_data: Input
    ) -> HousecallProLead:
        optional = {
            "address_id": input_data.address_id.strip(),
            "lead_source": input_data.lead_source.strip(),
        }
        record = await HousecallProAPI(credentials).write(
            _LeadRecord,
            "POST",
            "/leads",
            {
                "customer_id": input_data.customer_id.strip(),
                "note": input_data.note.strip(),
                **{key: value for key, value in optional.items() if value},
            },
        )
        return record.lead()

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        lead = await self.create_lead(credentials, input_data)
        yield "lead", lead
        yield "lead_id", lead.id
