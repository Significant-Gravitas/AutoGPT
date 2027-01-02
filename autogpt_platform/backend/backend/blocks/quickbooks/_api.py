"""Client for the QuickBooks Online Accounting API (v3).

Reference: https://developer.intuit.com/app/developer/qbo/docs/api/accounting/all-entities/invoice
Paths, the query grammar and field names follow Intuit's own SDKs
(github.com/intuit/QuickBooks-V3-Java-SDK, QuickBooks-V3-PHP-SDK) and the XSD
schemas they ship.
"""

from typing import Any, Literal, TypeVar

from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import HTTPClientError, HTTPServerError, Response

from ._query import select

PRODUCTION_URL = "https://quickbooks.api.intuit.com"
SANDBOX_URL = "https://sandbox-quickbooks.api.intuit.com"
# The oldest minor version Intuit still serves, and its PHP SDK's default.
MINOR_VERSION = "75"
# Throttling and 5xx are retried; without a cap a sustained one never ends.
MAX_ATTEMPTS = 3
# Reconnecting is what fixes a connection that lost its company id.
NO_COMPANY_STATUS = 401

Environment = Literal["production", "sandbox"]


class QuickBooksError(HTTPClientError, ValueError):
    """A 4xx from QuickBooks, worded for the user. Keeps the shared HTTP error
    contract (and its status) so a rejected token still gets the reconnect card,
    and is a ValueError so a block run reports it as the user's to fix, not as
    a platform fault."""


class _Entity(BaseModel):
    """Parses QuickBooks' PascalCase JSON into snake_case fields; built by name in
    code and tests."""

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)


class QuickBooksLine(_Entity):
    description: str = Field(default="", validation_alias=AliasPath("Description"))
    amount: float = Field(default=0.0, validation_alias=AliasPath("Amount"))
    detail_type: str = Field(default="", validation_alias=AliasPath("DetailType"))
    item_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            AliasPath("SalesItemLineDetail", "ItemRef", "value"),
            AliasPath("ItemBasedExpenseLineDetail", "ItemRef", "value"),
        ),
    )
    item_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            AliasPath("SalesItemLineDetail", "ItemRef", "name"),
            AliasPath("ItemBasedExpenseLineDetail", "ItemRef", "name"),
        ),
    )
    quantity: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            AliasPath("SalesItemLineDetail", "Qty"),
            AliasPath("ItemBasedExpenseLineDetail", "Qty"),
        ),
    )
    unit_price: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            AliasPath("SalesItemLineDetail", "UnitPrice"),
            AliasPath("ItemBasedExpenseLineDetail", "UnitPrice"),
        ),
    )
    account_name: str | None = Field(
        default=None,
        description="Expense account of a bill line, e.g. 'Office Supplies'",
        validation_alias=AliasPath(
            "AccountBasedExpenseLineDetail", "AccountRef", "name"
        ),
    )


class _Transaction(_Entity):
    id: str = Field(validation_alias=AliasPath("Id"))
    doc_number: str = Field(default="", validation_alias=AliasPath("DocNumber"))
    txn_date: str | None = Field(default=None, validation_alias=AliasPath("TxnDate"))
    total: float = Field(default=0.0, validation_alias=AliasPath("TotalAmt"))
    currency: str = Field(
        default="", validation_alias=AliasPath("CurrencyRef", "value")
    )
    exchange_rate: float = Field(
        default=1.0,
        description="Home-currency units per unit of this currency",
        validation_alias=AliasPath("ExchangeRate"),
    )


class _Billable(_Transaction):
    due_date: str | None = Field(default=None, validation_alias=AliasPath("DueDate"))
    balance: float = Field(
        default=0.0,
        description="Amount still owed; 0 when paid in full",
        validation_alias=AliasPath("Balance"),
    )
    lines: list[QuickBooksLine] = Field(
        default_factory=list, validation_alias=AliasPath("Line")
    )

    @field_validator("lines")
    @classmethod
    def _without_subtotals(cls, lines: list[QuickBooksLine]) -> list[QuickBooksLine]:
        # QuickBooks appends a subtotal line; summing it would count twice.
        return [line for line in lines if line.detail_type != "SubTotalLineDetail"]


class QuickBooksInvoice(_Billable):
    customer_id: str = Field(
        default="", validation_alias=AliasPath("CustomerRef", "value")
    )
    customer_name: str = Field(
        default="", validation_alias=AliasPath("CustomerRef", "name")
    )
    email_status: str = Field(
        default="",
        description="NotSet, NeedToSend or EmailSent",
        validation_alias=AliasPath("EmailStatus"),
    )
    bill_email: str = Field(
        default="", validation_alias=AliasPath("BillEmail", "Address")
    )


class QuickBooksBill(_Billable):
    vendor_id: str = Field(default="", validation_alias=AliasPath("VendorRef", "value"))
    vendor_name: str = Field(
        default="", validation_alias=AliasPath("VendorRef", "name")
    )


class QuickBooksLinkedTxn(_Entity):
    txn_id: str = Field(validation_alias=AliasPath("TxnId"))
    txn_type: str = Field(
        default="",
        description="Invoice, CreditMemo, ...",
        validation_alias=AliasPath("TxnType"),
    )


class QuickBooksPaymentLine(_Entity):
    amount: float = Field(default=0.0, validation_alias=AliasPath("Amount"))
    linked: list[QuickBooksLinkedTxn] = Field(
        default_factory=list, validation_alias=AliasPath("LinkedTxn")
    )


class QuickBooksPayment(_Transaction):
    customer_id: str = Field(
        default="", validation_alias=AliasPath("CustomerRef", "value")
    )
    customer_name: str = Field(
        default="", validation_alias=AliasPath("CustomerRef", "name")
    )
    unapplied: float = Field(
        default=0.0,
        description="Part of the payment not yet applied to an invoice",
        validation_alias=AliasPath("UnappliedAmt"),
    )
    reference: str = Field(
        default="",
        description="The payer's reference, e.g. a check number",
        validation_alias=AliasPath("PaymentRefNum"),
    )
    applied: list[QuickBooksPaymentLine] = Field(
        default_factory=list,
        description="What the payment paid: an amount per invoice or credit",
        validation_alias=AliasPath("Line"),
    )


class _Contact(_Entity):
    id: str = Field(validation_alias=AliasPath("Id"))
    display_name: str = Field(validation_alias=AliasPath("DisplayName"))
    company_name: str = Field(default="", validation_alias=AliasPath("CompanyName"))
    email: str = Field(
        default="", validation_alias=AliasPath("PrimaryEmailAddr", "Address")
    )
    phone: str = Field(
        default="", validation_alias=AliasPath("PrimaryPhone", "FreeFormNumber")
    )
    balance: float = Field(
        default=0.0,
        description="Open balance with this contact, in its currency",
        validation_alias=AliasPath("Balance"),
    )
    currency: str = Field(
        default="",
        description="The contact's currency, e.g. 'USD'",
        validation_alias=AliasPath("CurrencyRef", "value"),
    )
    active: bool = Field(default=True, validation_alias=AliasPath("Active"))


class QuickBooksCustomer(_Contact):
    pass


class QuickBooksVendor(_Contact):
    pass


class QuickBooksItem(_Entity):
    """A product or service, which every invoice line names."""

    id: str = Field(validation_alias=AliasPath("Id"))
    name: str = Field(validation_alias=AliasPath("Name"))
    description: str = Field(default="", validation_alias=AliasPath("Description"))
    type: str = Field(
        default="",
        description="Service, Inventory, NonInventory, ...",
        validation_alias=AliasPath("Type"),
    )
    unit_price: float = Field(default=0.0, validation_alias=AliasPath("UnitPrice"))
    active: bool = Field(default=True, validation_alias=AliasPath("Active"))


EntityModel = TypeVar("EntityModel", bound=_Entity)


def raise_for_quickbooks_error(response: Response) -> None:
    if response.ok:
        return
    message = _error_message(response.status, response.content)
    # The reply itself rides on `body`, where a caller reads a structured error
    # code; only QuickBooks' own fault text goes into the message.
    if response.status >= 500:
        raise HTTPServerError(message, response.status, body=response.content)
    raise QuickBooksError(message, response.status, body=response.content)


class QuickBooksClient:
    def __init__(self, credentials: OAuth2Credentials):
        try:
            company = _Company.model_validate(credentials.metadata)
        except ValidationError:
            raise QuickBooksError(
                "This QuickBooks connection does not say which company it is for. "
                "Connect QuickBooks again.",
                NO_COMPANY_STATUS,
            ) from None
        base = SANDBOX_URL if company.environment == "sandbox" else PRODUCTION_URL
        self._company_url = f"{base}/v3/company/{company.realm_id}"
        self._realm_id = company.realm_id
        self._headers = {
            "Authorization": f"Bearer {credentials.access_token.get_secret_value()}",
            "Accept": "application/json",
        }
        self._requests = self.raw_requests()
        # Creates and sends go out once: a 5xx after QuickBooks made the
        # invoice (or mailed it) would otherwise make or mail a second one.
        self._once = self.raw_requests(attempts=1)

    @staticmethod
    def raw_requests(attempts: int = MAX_ATTEMPTS) -> Requests:
        return Requests(raise_for_status=False, retry_max_attempts=attempts)

    async def query(
        self,
        model: type[EntityModel],
        entity: str,
        where: list[str],
        order_by: str,
        limit: int,
    ) -> list[EntityModel]:
        statement = select(entity, where, order_by, limit)
        # A POSTed query is still a read, so it is retried; the PHP SDK sends
        # every query this way, which also keeps long ones out of the URL.
        data = await self._call(
            "POST",
            "/query",
            retry=True,
            body=statement,
            content_type="application/text",
        )
        rows = _QueryReply.model_validate(data).query_response.rows(entity)
        row_list: type[list[EntityModel]] = list[model]
        return TypeAdapter(row_list).validate_python(rows)

    async def read(
        self, model: type[EntityModel], entity: str, entity_id: str
    ) -> EntityModel:
        data = await self._call("GET", f"/{entity.lower()}/{_path_id(entity_id)}")
        return model.model_validate(_EntityReply.model_validate(data).entity(entity))

    async def get(self, path: str, params: dict[str, str] | None = None) -> Any:
        """A read of a company resource that is not one entity by id, such as
        /preferences or /exchangerate."""
        return await self._call("GET", path, params=params)

    async def create_invoice(self, invoice: dict[str, Any]) -> QuickBooksInvoice:
        data = await self._call("POST", "/invoice", retry=False, json=invoice)
        return QuickBooksInvoice.model_validate(
            _EntityReply.model_validate(data).entity("Invoice")
        )

    async def send_invoice(self, invoice_id: str, send_to: str) -> QuickBooksInvoice:
        data = await self._call(
            "POST",
            f"/invoice/{_path_id(invoice_id)}/send",
            retry=False,
            params={"sendTo": send_to} if send_to else None,
            content_type="application/octet-stream",
        )
        return QuickBooksInvoice.model_validate(
            _EntityReply.model_validate(data).entity("Invoice")
        )

    async def company_name(self) -> str:
        # Read only at sign-in, for the label: once, so a failing QuickBooks
        # can't hold up the sign-in's callback with retries.
        data = await self._call("GET", f"/companyinfo/{self._realm_id}", retry=False)
        info = _EntityReply.model_validate(data).entity("CompanyInfo")
        return _CompanyInfo.model_validate(info).company_name

    async def _call(
        self,
        method: str,
        path: str,
        *,
        retry: bool = True,
        params: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        body: str | None = None,
        content_type: str | None = None,
    ) -> Any:
        transport = self._requests if retry else self._once
        headers = dict(self._headers)
        if content_type:
            headers["Content-Type"] = content_type
        response = await transport.request(
            method,
            f"{self._company_url}{path}",
            headers=headers,
            params={**(params or {}), "minorversion": MINOR_VERSION},
            json=json,
            data=body,
        )
        raise_for_quickbooks_error(response)
        return response.json()


def _path_id(entity_id: str) -> str:
    digits = entity_id.strip()
    # isdigit() alone also takes other scripts' digits, such as "١٣٠".
    if not (digits.isascii() and digits.isdigit()):
        raise ValueError(f"A QuickBooks id is a number, e.g. '130', not {entity_id!r}.")
    return digits


def _error_message(status: int, body: bytes) -> str:
    if status == 401:
        return "QuickBooks signed this connection out. Connect QuickBooks again."
    if status == 403:
        return (
            "QuickBooks refused this request. The signed-in user may not have "
            "access to this company's books, or its subscription may have lapsed."
        )
    if status == 429:
        # Intuit answers 429 both to bursts and, until the month ends, to an
        # app past its tier's monthly allowance of reads.
        return (
            "QuickBooks is limiting requests. Wait a minute, then try again. If "
            "it keeps refusing, this platform's QuickBooks app may have used up "
            "Intuit's monthly allowance of reads."
        )
    detail = _detail(body)
    return (
        f"QuickBooks error {status}: {detail}"
        if detail
        else f"QuickBooks error {status}"
    )


def _detail(body: bytes) -> str:
    """QuickBooks' own fault messages; any other body is left out, since it is
    text nobody vetted for what it could echo."""
    try:
        errors = _FaultReply.model_validate_json(body).fault.errors
    except ValidationError:
        return ""
    return "; ".join(
        ": ".join(part for part in (error.message, error.detail) if part)
        for error in errors
    )[:300]


class _Company(BaseModel):
    realm_id: str = Field(min_length=1)
    environment: Environment = "production"


class _CompanyInfo(_Entity):
    company_name: str = Field(validation_alias=AliasPath("CompanyName"))


class _EntityReply(BaseModel):
    """`{"<Entity>": {...}, "time": ...}`: the reply to a read or a write."""

    model_config = ConfigDict(extra="allow")

    def entity(self, name: str) -> Any:
        # None for a reply without it, which the entity model then refuses.
        return (self.model_extra or {}).get(name)


class _QueryPage(BaseModel):
    model_config = ConfigDict(extra="allow")

    def rows(self, entity: str) -> list[Any]:
        # QuickBooks leaves the entity's key out when nothing matched.
        return (self.model_extra or {}).get(entity, [])


class _QueryReply(BaseModel):
    query_response: _QueryPage = Field(validation_alias="QueryResponse")


class _FaultError(BaseModel):
    message: str = Field(
        default="", validation_alias=AliasChoices("Message", "message")
    )
    detail: str = Field(default="", validation_alias=AliasChoices("Detail", "detail"))


class _Fault(BaseModel):
    errors: list[_FaultError] = Field(validation_alias=AliasChoices("Error", "error"))


class _FaultReply(BaseModel):
    # Intuit's SDKs read `Fault`; the lowercase form is taken too, in case one uses it.
    fault: _Fault = Field(validation_alias=AliasChoices("Fault", "fault"))
