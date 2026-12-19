import uuid
from typing import Any

from backend.blocks.zendesk._api import (
    MAX_PAGE_SIZE,
    SortField,
    SortOrder,
    TicketPriority,
    TicketStatus,
    ZendeskClient,
    ZendeskComment,
    ZendeskTicket,
)
from backend.blocks.zendesk._config import (
    CREDENTIALS_DESCRIPTION,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    ZendeskCredentials,
    ZendeskCredentialsInput,
    zendesk,
)
from backend.data.execution import ExecutionContext
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

_TEST_TICKET = ZendeskTicket(
    id=35436,
    subject="My invoice shows the March charge twice",
    status="open",
    priority="normal",
    requester_id=20978392,
)
_TEST_COMMENT = ZendeskComment(
    id=1274, body="I was charged twice in March.", public=True, author_id=20978392
)


class ZendeskSearchTicketsBlock(Block):
    """Find Zendesk tickets with a Zendesk search."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        query: str = SchemaField(
            description="Zendesk search terms, e.g. 'status:open refund'; empty "
            "finds every ticket",
            default="",
        )
        limit: int = SchemaField(
            description=f"Most tickets to return (1-{MAX_PAGE_SIZE})", default=25
        )
        sort_by: SortField = SchemaField(
            description="Field to sort by", default="updated_at", advanced=True
        )
        sort_order: SortOrder = SchemaField(
            description="Newest or largest first (desc) or last (asc)",
            default="desc",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        tickets: list[ZendeskTicket] = SchemaField(
            description="Matching tickets", default_factory=list
        )
        total: int = SchemaField(description="How many tickets match in all")

    def __init__(self):
        super().__init__(
            id="6ae6bf33-90f0-4507-999c-c956bbdc3e6d",
            description=(
                "Search a Zendesk account's tickets with Zendesk's search "
                "syntax, such as status:open, and words from the ticket."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskSearchTicketsBlock.Input,
            output_schema=ZendeskSearchTicketsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "query": "status:open"},
            test_output=[("tickets", [_TEST_TICKET]), ("total", 1)],
            test_mock={
                "search": lambda credentials, query, limit, sort_by, sort_order: (
                    [_TEST_TICKET],
                    1,
                )
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def search(
        credentials: ZendeskCredentials,
        query: str,
        limit: int,
        sort_by: SortField,
        sort_order: SortOrder,
    ) -> tuple[list[ZendeskTicket], int]:
        return await ZendeskClient(credentials).search_tickets(
            query, limit, sort_by, sort_order
        )

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        tickets, total = await self.search(
            credentials,
            input_data.query,
            _page_size(input_data.limit),
            input_data.sort_by,
            input_data.sort_order,
        )
        yield "tickets", tickets
        yield "total", total


class ZendeskListViewTicketsBlock(Block):
    """List the tickets in one Zendesk view, such as a team's queue."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        view_id: int = SchemaField(
            description="The view's id: the number at the end of its address in "
            "Zendesk (/agent/filters/<id>)"
        )
        limit: int = SchemaField(
            description=f"Most tickets to return (1-{MAX_PAGE_SIZE})", default=25
        )

    class Output(BlockSchemaOutput):
        tickets: list[ZendeskTicket] = SchemaField(
            description="Tickets in the view, in the view's order",
            default_factory=list,
        )

    def __init__(self):
        super().__init__(
            id="31270748-980f-46fc-80f6-201c180dc73d",
            description=(
                "List the tickets in a Zendesk view, such as 'Unassigned "
                "tickets' or a team's queue."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskListViewTicketsBlock.Input,
            output_schema=ZendeskListViewTicketsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "view_id": 360001234},
            test_output=[("tickets", [_TEST_TICKET])],
            test_mock={"list_view": lambda credentials, view_id, limit: [_TEST_TICKET]},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_view(
        credentials: ZendeskCredentials, view_id: int, limit: int
    ) -> list[ZendeskTicket]:
        return await ZendeskClient(credentials).list_view_tickets(view_id, limit)

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        yield "tickets", await self.list_view(
            credentials, input_data.view_id, _page_size(input_data.limit)
        )


class ZendeskGetTicketBlock(Block):
    """Read one Zendesk ticket and its conversation."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        ticket_id: int = SchemaField(description="The ticket's number")

    class Output(BlockSchemaOutput):
        ticket: ZendeskTicket = SchemaField(description="The ticket")
        comments: list[ZendeskComment] = SchemaField(
            description=f"Its latest {MAX_PAGE_SIZE} replies and notes, oldest "
            "first; public is false for an internal note",
            default_factory=list,
        )

    def __init__(self):
        super().__init__(
            id="9da9291d-ca72-4ea4-9e5d-048bb6f1aa44",
            description=(
                "Get a Zendesk ticket with its replies and internal notes, "
                "and the requester's ID."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskGetTicketBlock.Input,
            output_schema=ZendeskGetTicketBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "ticket_id": 35436},
            test_output=[("ticket", _TEST_TICKET), ("comments", [_TEST_COMMENT])],
            test_mock={
                "fetch": lambda credentials, ticket_id: (
                    _TEST_TICKET,
                    [_TEST_COMMENT],
                )
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def fetch(
        credentials: ZendeskCredentials, ticket_id: int
    ) -> tuple[ZendeskTicket, list[ZendeskComment]]:
        client = ZendeskClient(credentials)
        ticket = await client.get_ticket(ticket_id)
        return ticket, await client.list_comments(ticket_id)

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        ticket, comments = await self.fetch(credentials, input_data.ticket_id)
        yield "ticket", ticket
        yield "comments", comments


class ZendeskCreateTicketBlock(Block):
    """Open a Zendesk ticket for a customer."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        subject: str = SchemaField(description="The ticket's subject")
        body: str = SchemaField(
            description="The first message on the ticket, which the requester sees"
        )
        requester_email: str = SchemaField(
            description="Who the ticket is for; Zendesk adds them as a user if "
            "they are new. Empty makes you the requester",
            default="",
        )
        requester_name: str = SchemaField(
            description="The requester's name, used when Zendesk adds them; "
            "empty uses the part of the email before the @",
            default="",
            advanced=True,
        )
        priority: TicketPriority | None = SchemaField(
            description="The ticket's priority", default=None
        )
        tags: list[str] = SchemaField(
            description="Tags to put on the ticket", default_factory=list
        )

    class Output(BlockSchemaOutput):
        ticket_id: int = SchemaField(description="The new ticket's number")
        ticket: ZendeskTicket = SchemaField(description="The new ticket")

    def __init__(self):
        super().__init__(
            id="a95b052e-03cb-4c2c-a5d5-f34ce8bbd52b",
            description=(
                "Create a Zendesk ticket with a subject and first message, for "
                "a requester by email, whom the account's triggers may email."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskCreateTicketBlock.Input,
            output_schema=ZendeskCreateTicketBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "subject": "My invoice shows the March charge twice",
                "body": "I was charged twice in March.",
                "requester_email": "jo@example.com",
            },
            test_output=[("ticket_id", _TEST_TICKET.id), ("ticket", _TEST_TICKET)],
            test_mock={
                "create": lambda credentials, ticket, idempotency_key: _TEST_TICKET
            },
            effect=BlockEffect.EXTERNAL,
        )

    @staticmethod
    async def create(
        credentials: ZendeskCredentials, ticket: dict[str, Any], idempotency_key: str
    ) -> ZendeskTicket:
        return await ZendeskClient(credentials).create_ticket(ticket, idempotency_key)

    async def run(
        self,
        input_data: Input,
        *,
        credentials: ZendeskCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        ticket = await self.create(
            credentials, new_ticket_body(input_data), run_key(execution_context)
        )
        yield "ticket_id", ticket.id
        yield "ticket", ticket


def run_key(execution_context: ExecutionContext) -> str:
    """One key per block run: the same node run sent again (a retry, or the
    executor running it once more) reuses it; another run never does."""
    return f"autogpt-{execution_context.node_exec_id or uuid.uuid4().hex}"


def new_ticket_body(data: ZendeskCreateTicketBlock.Input) -> dict[str, Any]:
    """The create-ticket request; the first comment is the ticket's description."""
    body: dict[str, Any] = {"subject": data.subject, "comment": {"body": data.body}}
    email = data.requester_email.strip()
    if email:
        # Zendesk needs a name to add a new requester, and changes no existing user.
        name = data.requester_name.strip() or email.split("@", 1)[0]
        body["requester"] = {"name": name, "email": email}
    if data.priority:
        body["priority"] = data.priority
    if data.tags:
        body["tags"] = data.tags
    return body


class ZendeskUpdateTicketBlock(Block):
    """Change a Zendesk ticket's status, priority or assignee."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        ticket_id: int = SchemaField(description="The ticket's number")
        status: TicketStatus | None = SchemaField(
            description="New status; empty leaves it as it is", default=None
        )
        priority: TicketPriority | None = SchemaField(
            description="New priority; empty leaves it as it is", default=None
        )
        assignee_id: int | None = SchemaField(
            description="User id of the Zendesk agent to assign; empty leaves it as it is",
            default=None,
        )

    class Output(BlockSchemaOutput):
        ticket: ZendeskTicket = SchemaField(description="The ticket after the change")

    def __init__(self):
        super().__init__(
            id="32f67a21-dc9c-48e3-b59c-b7fcec5d3694",
            description=(
                "Set a Zendesk ticket's status, priority or assignee. The "
                "account's triggers may email the requester when it is solved."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskUpdateTicketBlock.Input,
            output_schema=ZendeskUpdateTicketBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "ticket_id": 35436,
                "priority": "normal",
            },
            test_output=[("ticket", _TEST_TICKET)],
            test_mock={"update": lambda credentials, ticket_id, changes: _TEST_TICKET},
            # Decided by its status input: copilot/gate/effects.py, _INPUT_DECIDED.
        )

    @staticmethod
    async def update(
        credentials: ZendeskCredentials, ticket_id: int, changes: dict[str, Any]
    ) -> ZendeskTicket:
        return await ZendeskClient(credentials).update_ticket(ticket_id, changes)

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        changes = {
            field: value
            for field, value in (
                ("status", input_data.status),
                ("priority", input_data.priority),
                ("assignee_id", input_data.assignee_id),
            )
            if value is not None
        }
        if not changes:
            raise ValueError("Set a status, priority or assignee to change.")
        yield "ticket", await self.update(credentials, input_data.ticket_id, changes)


def _page_size(limit: int) -> int:
    return max(1, min(limit, MAX_PAGE_SIZE))
