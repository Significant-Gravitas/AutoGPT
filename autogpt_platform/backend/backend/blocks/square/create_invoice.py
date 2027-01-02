"""Draft a Square invoice."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)
from backend.util.request import HTTPServerError

from ._api import SquareAPI, SquareError, SquareUnavailableError, path_id, run_key
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SquareCredentials,
    SquareCredentialsInput,
    square_credentials_field,
)
from ._customers import SquareCustomer
from ._dates import utc_now
from ._invoices import InvoiceReply, SquareInvoice
from ._locations import SquareLocation, find_location, location_field
from ._orders import SquareInvoiceLineInput, order_body
from .invoices import TEST_DRAFT

PaymentMethod = Literal[
    "card", "bank_account", "square_gift_card", "cash_app_pay", "buy_now_pay_later"
]
Delivery = Literal["email", "share_link"]
_DELIVERY = {"email": "EMAIL", "share_link": "SHARE_MANUALLY"}


class SquareCreateInvoiceBlock(Block):
    """Draft an invoice; nothing reaches the customer until it is published."""

    class Input(BlockSchemaInput):
        credentials: SquareCredentialsInput = square_credentials_field()
        customer_id: str = SchemaField(
            description="Who is billed, from Find or Create Square Customer",
            min_length=1,
        )
        lines: list[SquareInvoiceLineInput] = SchemaField(
            description="What is billed", min_length=1
        )
        due_date: date = SchemaField(description="When payment is due")
        title: str = SchemaField(
            default="", description="Title of the invoice, e.g. 'Kitchen repaint'"
        )
        message: str = SchemaField(
            default="", description="Message to the customer, printed on the invoice"
        )
        tax_percent: float = SchemaField(
            default=0,
            ge=0,
            le=100,
            description=(
                "Tax added to every line, e.g. 8.25. Square adds none by itself, "
                "even for items that are taxed at the till"
            ),
        )
        delivery: Delivery = SchemaField(
            default="email",
            description=(
                "What publishing does. email: Square emails the customer; "
                "share_link: Square only makes a payment link for you to send"
            ),
        )
        payment_methods: list[PaymentMethod] = SchemaField(
            default_factory=lambda: ["card"],
            description="How the customer may pay online; some work only in some countries",
            min_length=1,
            advanced=True,
        )
        location: str = location_field()

    class Output(BlockSchemaOutput):
        invoice_id: str = SchemaField(
            description="The draft's ID, for Publish Square Invoice"
        )
        total: str = SchemaField(description="The invoice total, tax included")
        currency: str = SchemaField(description="The location's currency")
        invoice: SquareInvoice = SchemaField(description="The draft invoice")

    def __init__(self):
        super().__init__(
            id="47e85187-494a-4e10-9989-eff20fb2f481",
            description=(
                "Draft a Square invoice for a customer from saved items or your own "
                "lines. It is not sent until it is published."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareCreateInvoiceBlock.Input,
            output_schema=SquareCreateInvoiceBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "customer_id": TEST_DRAFT.customer_id,
                "lines": [{"name": "Painting", "quantity": 6, "unit_price": 75}],
                "due_date": TEST_DRAFT.due_date,
            },
            test_output=[
                ("invoice_id", TEST_DRAFT.id),
                ("total", TEST_DRAFT.total),
                ("currency", TEST_DRAFT.currency),
                ("invoice", TEST_DRAFT),
            ],
            test_mock={"create": lambda credentials, data, run_id: TEST_DRAFT},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Square Invoice",
        )

    @staticmethod
    async def create(
        credentials: SquareCredentials, data: Input, run_id: str
    ) -> SquareInvoice:
        api = SquareAPI(credentials)
        location = await find_location(api, data.location)
        # Checked before the order is made, since a refused invoice leaves its
        # order behind.
        _check_location(location, data.due_date)
        order = order_body(
            location, data.customer_id.strip(), data.lines, data.tax_percent
        )
        customer = await _customer(api, data.customer_id)
        if data.delivery == "email" and not customer.email_address.strip():
            raise ValueError(
                "This customer has no email address in Square, so Square can't "
                "email them an invoice. Add one in Square, or set delivery to "
                "share_link."
            )
        made = await api.write(
            _OrderReply,
            "/v2/orders",
            {"order": order},
            run_key(credentials, run_id, "order"),
        )
        try:
            reply = await api.write(
                InvoiceReply,
                "/v2/invoices",
                {"invoice": _invoice(data, location, made.order.id)},
                run_key(credentials, run_id, "invoice"),
            )
        except (SquareError, SquareUnavailableError, HTTPServerError) as e:
            raise _left_behind(e, made.order.id) from e
        return SquareInvoice.from_record(reply.invoice, utc_now())

    async def run(
        self,
        input_data: Input,
        *,
        credentials: SquareCredentials,
        node_exec_id: str = "",
        **kwargs,
    ) -> BlockOutput:
        invoice = await self.create(credentials, input_data, node_exec_id)
        yield "invoice_id", invoice.id
        yield "total", invoice.total
        yield "currency", invoice.currency
        yield "invoice", invoice


class _OrderId(BaseModel):
    id: str = Field(min_length=1)


class _OrderReply(BaseModel):
    order: _OrderId


class _CustomerReply(BaseModel):
    customer: SquareCustomer


def _check_location(location: SquareLocation, due: date) -> None:
    if location.status != "ACTIVE":
        raise ValueError(
            f"{location.name} is closed in Square, so it can't send invoices."
        )
    if due < utc_now().astimezone(location.zone).date():
        raise ValueError(f"The due date, {due}, has already passed.")


async def _customer(api: SquareAPI, customer_id: str) -> SquareCustomer:
    try:
        reply = await api.get(_CustomerReply, f"/v2/customers/{path_id(customer_id)}")
    except SquareError as e:
        if e.status_code != 404:
            raise
        raise SquareError(
            "Square has no customer with that ID in this account. Find them with "
            "Find Square Customers first.",
            404,
            e.code,
        ) from e
    return reply.customer


def _invoice(
    data: SquareCreateInvoiceBlock.Input, location: SquareLocation, order_id: str
) -> dict[str, object]:
    invoice: dict[str, object] = {
        "location_id": location.id,
        "order_id": order_id,
        "primary_recipient": {"customer_id": data.customer_id.strip()},
        "payment_requests": [
            {"request_type": "BALANCE", "due_date": data.due_date.isoformat()}
        ],
        "delivery_method": _DELIVERY[data.delivery],
        "accepted_payment_methods": {method: True for method in data.payment_methods},
    }
    if data.title.strip():
        invoice["title"] = data.title.strip()
    if data.message.strip():
        invoice["description"] = data.message.strip()
    return invoice


def _left_behind(
    error: SquareError | SquareUnavailableError | HTTPServerError, order_id: str
) -> SquareError | SquareUnavailableError | HTTPServerError:
    """The same kind of error, saying what the failed run made in Square."""
    message = f"{error} Before this, Square made an order for the invoice, {order_id}."
    if isinstance(error, SquareError) and not error.outcome_unknown:
        message += (
            " No invoice was made. The order is still open and unpaid there; it "
            "bills no one, and running this again makes another."
        )
        return SquareError(message, error.status_code, error.code)
    message += (
        " Square may have made the draft for it too: look for this customer's "
        "drafts with Find Square Invoices, and use the one with that order_id "
        "instead of running this again."
    )
    if isinstance(error, SquareError):
        return SquareError(message, error.status_code, error.code, True)
    if isinstance(error, HTTPServerError):
        return HTTPServerError(message, error.status_code)
    return SquareUnavailableError(message)
