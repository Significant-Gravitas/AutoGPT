"""Open service requests and look up a client's jobs and invoices in Jobber."""

from pydantic import field_validator

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import JobberAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    JobberCredentials,
    JobberCredentialsInput,
    jobber_credentials_field,
)
from ._records import (
    INVOICE_FIELDS,
    JOB_FIELDS,
    PAGE_INFO,
    REQUEST_FIELDS,
    JobberInvoice,
    JobberJob,
    JobberRequest,
    Page,
    last_page,
    parse,
)
from .clients import ClientPageInput, PageOutput, client_field, not_blank

_CLIENT_ID = "Z2lkOi8vSm9iYmVyL0NsaWVudC8x"
_TEST_REQUEST = JobberRequest(
    id="Z2lkOi8vSm9iYmVyL1JlcXVlc3QvMQ==",
    title="Repair sprinkler line",
    status="new",
    url="https://secure.getjobber.com/requests/1",
)
_TEST_JOB = JobberJob(
    id="Z2lkOi8vSm9iYmVyL0pvYi8x",
    job_number=42,
    title="Spring sprinkler start-up",
    status="upcoming",
    start_at="2026-04-02T15:00:00Z",
    total=180.0,
    url="https://secure.getjobber.com/work_orders/1",
)
_TEST_INVOICE = JobberInvoice(
    id="Z2lkOi8vSm9iYmVyL0ludm9pY2UvMQ==",
    invoice_number="1042",
    subject="Sprinkler repair",
    status="past_due",
    issued_date="2026-03-02T00:00:00Z",
    due_date="2026-03-16T00:00:00Z",
    total=75.5,
    balance=40.0,
    url="https://secure.getjobber.com/invoices/1",
)


class JobberCreateRequestBlock(Block):
    """Open a service request for staff to follow up."""

    class Input(BlockSchemaInput):
        credentials: JobberCredentialsInput = jobber_credentials_field()
        client_id: str = SchemaField(
            description="Client ID from Find Jobber Clients or Create Jobber Client",
            min_length=1,
        )
        property_id: str = SchemaField(
            description=(
                "Property ID of the service address, from List Jobber Client "
                "Properties; needed when the client has more than one"
            ),
            default="",
        )
        title: str = SchemaField(
            description="What the client needs, e.g. 'Water heater leaking'",
            min_length=1,
            max_length=255,
        )

        _required_not_blank = field_validator("client_id", "title")(not_blank)

    class Output(BlockSchemaOutput):
        request: JobberRequest = SchemaField(description="The new request")
        request_id: str = SchemaField(description="ID of the new request")
        request_url: str = SchemaField(description="The request's page in Jobber")

    def __init__(self):
        super().__init__(
            id="2cf9636a-15c7-453d-bed7-59200f891a08",
            description=(
                "Open a service request in Jobber for the team to review. It "
                "schedules no work, sends no quote and sends nothing to the client."
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberCreateRequestBlock.Input,
            output_schema=JobberCreateRequestBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "client_id": _CLIENT_ID,
                "property_id": "Z2lkOi8vSm9iYmVyL1Byb3BlcnR5LzE=",
                "title": "Repair sprinkler line",
            },
            test_output=[
                ("request", _TEST_REQUEST),
                ("request_id", _TEST_REQUEST.id),
                ("request_url", _TEST_REQUEST.url),
            ],
            test_mock={"create_request": lambda credentials, request: _TEST_REQUEST},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Jobber Request",
        )

    @staticmethod
    async def create_request(
        credentials: JobberCredentials, request: dict[str, str]
    ) -> JobberRequest:
        payload = await JobberAPI(credentials.access_token).write(
            f"""mutation CreateRequest($input: RequestCreateInput!) {{
              requestCreate(input: $input) {{
                request {{ {REQUEST_FIELDS} }}
                userErrors {{ message path }}
              }}
            }}""",
            {"input": request},
            "requestCreate",
        )
        return parse(JobberRequest, payload.get("request"), write=True)

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        request = {
            "clientId": input_data.client_id.strip(),
            "title": input_data.title.strip(),
        }
        if property_id := input_data.property_id.strip():
            request["propertyId"] = property_id
        created = await self.create_request(credentials, request)
        yield "request", created
        yield "request_id", created.id
        yield "request_url", created.url


class JobberListClientJobsBlock(Block):
    """List a client's jobs, newest first."""

    class Input(ClientPageInput):
        pass

    class Output(PageOutput):
        jobs: list[JobberJob] = SchemaField(
            description="Jobs with number, status, schedule, total and link",
            default_factory=list,
        )

    def __init__(self):
        super().__init__(
            id="e90ef0c4-e5ff-4d26-b845-46d2b8eb1022",
            description=(
                "List a Jobber client's jobs, newest first, with status, "
                "schedule and total: to answer 'when are you coming?'"
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberListClientJobsBlock.Input,
            output_schema=JobberListClientJobsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "client_id": _CLIENT_ID},
            test_output=[("jobs", [_TEST_JOB])],
            test_mock={
                "list_jobs": lambda credentials, client_id, page: last_page([_TEST_JOB])
            },
            effect=BlockEffect.READ,
            display_name="List Jobber Client Jobs",
        )

    @staticmethod
    async def list_jobs(
        credentials: JobberCredentials, client_id: str, page: dict[str, object]
    ) -> Page[JobberJob]:
        data = await JobberAPI(credentials.access_token).read(
            f"""query ClientJobs($clientId: EncodedId!, $first: Int!, $after: String) {{
              client(id: $clientId) {{
                jobs(
                  first: $first, after: $after,
                  sort: [{{ key: JOB_NUMBER, direction: DESCENDING }}]
                ) {{
                  nodes {{ {JOB_FIELDS} }}
                  {PAGE_INFO}
                }}
              }}
            }}""",
            {"clientId": client_id, **page},
        )
        return parse(Page[JobberJob], client_field(data, "jobs"))

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_jobs(
            credentials, input_data.client_id.strip(), input_data.page()
        )
        yield "jobs", found.nodes
        if found.next_cursor:
            yield "next_cursor", found.next_cursor


class JobberListClientInvoicesBlock(Block):
    """List a client's invoices, newest first, with what is still owed on each."""

    class Input(ClientPageInput):
        pass

    class Output(PageOutput):
        invoices: list[JobberInvoice] = SchemaField(
            description="Invoices with number, status, dates, total, balance and link",
            default_factory=list,
        )

    def __init__(self):
        super().__init__(
            id="b2aa50c3-ae88-4df7-9fd9-faa5812f66a6",
            description=(
                "List a Jobber client's invoices, most recently created first, "
                "with status, due date and what is still owed on each: to "
                "answer billing questions or plan a reminder. The client's "
                "total balance is on Find Jobber Clients."
            ),
            categories={BlockCategory.CRM},
            input_schema=JobberListClientInvoicesBlock.Input,
            output_schema=JobberListClientInvoicesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "client_id": _CLIENT_ID},
            test_output=[("invoices", [_TEST_INVOICE])],
            test_mock={
                "list_invoices": lambda credentials, client_id, page: last_page(
                    [_TEST_INVOICE]
                )
            },
            effect=BlockEffect.READ,
            display_name="List Jobber Client Invoices",
        )

    @staticmethod
    async def list_invoices(
        credentials: JobberCredentials, client_id: str, page: dict[str, object]
    ) -> Page[JobberInvoice]:
        data = await JobberAPI(credentials.access_token).read(
            f"""query ClientInvoices($clientId: EncodedId!, $first: Int!, $after: String) {{
              client(id: $clientId) {{ id }}
              invoices(
                filter: {{ clientId: $clientId }},
                sort: [{{ key: CREATED_AT, direction: DESCENDING }}],
                first: $first, after: $after
              ) {{
                nodes {{ {INVOICE_FIELDS} }}
                {PAGE_INFO}
              }}
            }}""",
            {"clientId": client_id, **page},
        )
        # Checked first, so an unknown client is an error, not an empty list.
        client_field(data, "id")
        return parse(Page[JobberInvoice], data.get("invoices"))

    async def run(
        self, input_data: Input, *, credentials: JobberCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_invoices(
            credentials, input_data.client_id.strip(), input_data.page()
        )
        yield "invoices", found.nodes
        if found.next_cursor:
            yield "next_cursor", found.next_cursor
