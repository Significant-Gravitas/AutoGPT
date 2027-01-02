from datetime import date, datetime, timedelta, timezone
from typing import Literal
from uuid import UUID

from pydantic import AliasChoices, AwareDatetime, BaseModel, Field, RootModel

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    OAuth2Credentials,
    SchemaField,
)
from backend.util.exceptions import BlockInputError

from ._api import (
    COMPANY_SCOPE,
    PAYROLL_SCOPE,
    Company,
    connected_company,
    decode,
    environment,
    get,
    get_company,
)
from ._config import TEST_CREDENTIALS, TEST_INPUT, gusto


class GustoGetCompanyBlock(Block):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = gusto.credentials_field(
            required_scopes={COMPANY_SCOPE},
            description="Gusto connection for the company selected during sign-in.",
        )

    class Output(BlockSchemaOutput):
        company_id: str = SchemaField(description="The connected Gusto company's UUID.")
        name: str = SchemaField(description="The connected company's name.")

    def __init__(self):
        example = Company(
            uuid=UUID("7b1d0df1-6403-4a06-8768-c1dd7d24d27a"), name="Example LLC"
        )
        super().__init__(
            id="8c4bde24-e5d2-4583-8ab2-69c3f03f8dd9",
            display_name="Get Gusto Company",
            description="Get the name and ID of the company selected when connecting Gusto.",
            input_schema=self.Input,
            output_schema=self.Output,
            categories={BlockCategory.PRODUCTIVITY, BlockCategory.DATA},
            effect=BlockEffect.READ,
            test_input=TEST_INPUT,
            test_credentials=TEST_CREDENTIALS,
            test_mock={"fetch_company": lambda credentials: example},
            test_output=[("company_id", str(example.uuid)), ("name", example.name)],
        )

    async def run(
        self, input_data: Input, *, credentials: OAuth2Credentials, **kwargs
    ) -> BlockOutput:
        company = await self.fetch_company(credentials)
        yield "company_id", str(company.uuid)
        yield "name", company.name

    @staticmethod
    async def fetch_company(credentials: OAuth2Credentials) -> Company:
        return await get_company(
            environment(credentials),
            credentials.access_token,
            connected_company(credentials, COMPANY_SCOPE),
        )


UPCOMING_DAYS = 60
# Gusto rejects an end date more than three months ahead. The shortest three
# months, from February 1, are 89 days.
MAX_AHEAD_DAYS = 89
DEFAULT_LOOKBACK_DAYS = 183
MAX_RANGE_DAYS = 365
# Older than any payroll Gusto holds, and late enough to subtract the lookback.
EARLIEST_END_DATE = date(2000, 1, 1)


class PayPeriod(BaseModel):
    start_date: date | None = Field(
        default=None, description="First day of the pay period."
    )
    end_date: date | None = Field(
        default=None, description="Last day of the pay period."
    )


class Payroll(BaseModel):
    # Gusto sends the ID as both uuid and payroll_uuid; either is enough.
    uuid: UUID = Field(
        validation_alias=AliasChoices("uuid", "payroll_uuid"),
        description="The payroll's ID in Gusto.",
    )
    company_uuid: UUID
    pay_period: PayPeriod
    check_date: date = Field(description="The day employees are paid.")
    payroll_deadline: AwareDatetime | None = Field(
        default=None,
        description="When the payroll must be submitted for employees to be paid on the check date.",
    )
    processed: bool = Field(description="Whether the payroll has been submitted.")
    processed_date: date | None = Field(
        default=None, description="The day the payroll was submitted, if it was."
    )
    off_cycle: bool = Field(description="Whether this is an off-cycle payroll.")
    off_cycle_reason: str | None = Field(
        default=None,
        description="Why an off-cycle payroll was run, such as Bonus or Correction.",
    )


class GustoListPayrollsBlock(Block):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = gusto.credentials_field(
            required_scopes={PAYROLL_SCOPE},
            description="Gusto connection for the company whose payrolls to read.",
        )
        company_id: str = SchemaField(
            default="",
            description="Optional company ID from Get Gusto Company. If supplied, it must match the connection.",
        )
        start_date: date | None = SchemaField(
            default=None,
            advanced=False,
            description="Earliest pay period date to include (YYYY-MM-DD). Defaults to six months before the end date.",
        )
        end_date: date | None = SchemaField(
            default=None,
            advanced=False,
            description="Latest pay period date to include (YYYY-MM-DD). Defaults to 60 days from today, so upcoming payrolls are included; at most 89 days ahead.",
        )
        processing_status: Literal["all", "processed", "unprocessed"] = SchemaField(
            default="all",
            advanced=False,
            description="Which payrolls to include: processed (already submitted, usually past), unprocessed (not yet submitted, usually upcoming), or all.",
        )
        page: int = SchemaField(default=1, ge=1, description="Page number to retrieve.")
        per_page: int = SchemaField(
            default=100, ge=1, le=100, description="Number of payrolls per page."
        )

    class Output(BlockSchemaOutput):
        payrolls: list[Payroll] = SchemaField(
            description="Pay periods, deadlines, check dates and processing status for this page."
        )
        next_page: int | None = SchemaField(
            description="Next page number, or null after the last page."
        )

    def __init__(self):
        super().__init__(
            id="be0d4eb8-c1fb-4e25-bea7-120ff60c95b2",
            display_name="List Gusto Payrolls",
            description=(
                "List upcoming and past payrolls at the connected Gusto company: "
                "pay periods, check dates, submission deadlines and whether each "
                "was processed. Covers regular and off-cycle payrolls; no pay amounts."
            ),
            input_schema=self.Input,
            output_schema=self.Output,
            categories={BlockCategory.PRODUCTIVITY, BlockCategory.DATA},
            effect=BlockEffect.READ,
            test_input=TEST_INPUT,
            test_credentials=TEST_CREDENTIALS,
            test_mock={"fetch_payrolls": lambda inputs, credentials: ([], 1)},
            test_output=[("payrolls", []), ("next_page", None)],
        )

    async def run(
        self, input_data: Input, *, credentials: OAuth2Credentials, **kwargs
    ) -> BlockOutput:
        today = datetime.now(timezone.utc).date()
        end = input_data.end_date or today + timedelta(days=UPCOMING_DAYS)
        if end > today + timedelta(days=MAX_AHEAD_DAYS):
            raise BlockInputError(
                "Gusto looks at most three months ahead. Choose an end date "
                f"within {MAX_AHEAD_DAYS} days of today.",
                self.name,
                self.id,
            )
        if end < EARLIEST_END_DATE:
            raise BlockInputError(
                f"Choose an end date on or after {EARLIEST_END_DATE}.",
                self.name,
                self.id,
            )
        start = input_data.start_date or end - timedelta(days=DEFAULT_LOOKBACK_DAYS)
        if start > end:
            raise BlockInputError(
                "Choose a start date on or before the end date.", self.name, self.id
            )
        if (end - start).days > MAX_RANGE_DAYS:
            raise BlockInputError(
                "Gusto searches at most one year at a time. Narrow the dates.",
                self.name,
                self.id,
            )
        payrolls, pages = await self.fetch_payrolls(
            input_data.model_copy(update={"start_date": start, "end_date": end}),
            credentials,
        )
        yield "payrolls", payrolls
        yield "next_page", input_data.page + 1 if input_data.page < pages else None

    async def fetch_payrolls(
        self, inputs: Input, credentials: OAuth2Credentials
    ) -> tuple[list[Payroll], int]:
        company_id = connected_company(credentials, PAYROLL_SCOPE)
        if inputs.company_id:
            try:
                requested = UUID(inputs.company_id)
            except ValueError:
                raise BlockInputError(
                    "Enter the company ID from Get Gusto Company.", self.name, self.id
                ) from None
            if requested != company_id:
                raise BlockInputError(
                    "Select a Gusto connection for the requested company.",
                    self.name,
                    self.id,
                )
        params: dict[str, str | int] = {
            "processing_statuses": (
                "processed,unprocessed"
                if inputs.processing_status == "all"
                else inputs.processing_status
            ),
            "payroll_types": "regular,off_cycle",
            "page": inputs.page,
            "per": inputs.per_page,
        }
        if inputs.start_date:
            params["start_date"] = inputs.start_date.isoformat()
        if inputs.end_date:
            params["end_date"] = inputs.end_date.isoformat()
        response = await get(
            environment(credentials),
            credentials.access_token,
            f"companies/{company_id}/payrolls",
            params,
        )
        payrolls = decode(response, RootModel[list[Payroll]]).root
        if any(item.company_uuid != company_id for item in payrolls):
            raise ValueError("Gusto returned payrolls for a different company.")
        pages = response.headers.get("X-Total-Pages", "")
        if pages.isdecimal():
            return payrolls, int(pages)
        # Without the header, a full page is the only sign that more may follow.
        full = len(payrolls) == inputs.per_page
        return payrolls, inputs.page + 1 if full else inputs.page
