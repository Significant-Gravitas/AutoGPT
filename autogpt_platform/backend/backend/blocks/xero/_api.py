"""Client for the Xero Accounting API (api.xro/2.0).

Reference: https://developer.xero.com/documentation/api/accounting/overview
Every call names the organisation by the tenant id its connection was made
for; one Xero sign-in can reach several organisations with the same token.
"""

import asyncio
import re
import uuid
from asyncio import sleep
from datetime import date, datetime, timezone
from time import monotonic
from typing import Annotated, Any, TypeVar
from zoneinfo import ZoneInfo

import aiohttp
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)
from tzlocal.windows_tz import win_tz

from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import HTTPClientError, HTTPServerError, Response

API_URL = "https://api.xero.com/api.xro/2.0"
CONNECTIONS_URL = "https://api.xero.com/connections"
# Sends in all, the first one included. `send` says what is sent again.
MAX_ATTEMPTS = 3
# Xero's minute limit answers with a wait of up to a minute, which a run can
# sit out; its daily limit answers with hours, which it can't.
MAX_RETRY_AFTER_SECONDS = 60
# Xero forgets an Idempotency-Key six minutes after its first call and would act
# on a later repeat as a new write. This leaves half a minute for the send.
KEY_LIFETIME_SECONDS = 330
# Per send: aiohttp waits five minutes by default, which would hold a run on one
# stalled call and use up the key's lifetime.
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)
# Reconnecting is what fixes a connection that lost its organisation.
NO_TENANT_STATUS = 401
# Two decimal places by default; four keeps unit prices such as 0.1235.
UNIT_DECIMAL_PLACES = "4"

_RETRIED_STATUSES = {500, 502, 503, 504}
# The limits whose 429 carries no Retry-After: calls in flight at once, and the
# app's own per-minute limit across all organisations. Both clear in seconds.
_BRIEF_LIMITS = {"concurrent", "appminute"}
# A request that never got a reply: a dropped connection or a timeout.
_LOST_REPLY = (aiohttp.ClientError, asyncio.TimeoutError)
_MAY_BE_CREATED = (
    "Xero may have created this invoice. Check Find Xero Invoices before "
    "creating it again."
)
# Xero names a time zone as Windows does, in capitals and without spaces or
# punctuation: "W. Europe Standard Time" is WEUROPESTANDARDTIME.
_ZONES = {re.sub(r"\W", "", name).upper(): zone for name, zone in win_tz.items()}
_MS_DATE = re.compile(r"/Date\((-?\d+)([+-]\d{4})?\)/")


class XeroError(HTTPClientError, ValueError):
    """A 4xx from Xero, worded for the user. Keeps the shared HTTP error
    contract (and its status) so a rejected token still gets the reconnect
    card, and is a ValueError so a block run reports it as the user's to fix,
    not as a platform fault."""


def xero_id(value: str, what: str = "A Xero id") -> str:
    """A Xero record id (a GUID) as Xero writes it, or ValueError: ids go
    into URL paths and filters, so anything else is refused before a call."""
    text = value.strip()
    try:
        parsed = uuid.UUID(text)
    except ValueError:
        parsed = None
    if parsed is None or str(parsed) != text.lower():
        raise ValueError(
            f"{what} looks like 'fe61ead1-8afc-4f0b-beda-066620227aad', "
            f"not {value!r}."
        )
    return str(parsed)


def _iso_date(value: Any) -> Any:
    """Xero's JSON dates as YYYY-MM-DD: either '/Date(1518685950940+0000)/'
    (milliseconds since 1970 UTC) or a DateString like '2009-05-27T00:00:00'."""
    if not isinstance(value, str) or not value:
        return value or None
    match = _MS_DATE.fullmatch(value.strip())
    if match:
        try:
            seconds = int(match.group(1)) / 1000
            day = datetime.fromtimestamp(seconds, tz=timezone.utc).date()
        except (OverflowError, OSError):
            raise ValueError("Xero sent a date out of range.") from None
        return day.isoformat()
    return value[:10]


XeroDate = Annotated[str | None, BeforeValidator(_iso_date)]


def _first_phone(value: Any) -> Any:
    """The first phone number on a contact, as one string; the DEFAULT one
    leads Xero's list."""
    if not isinstance(value, list):
        return value or ""
    for phone in value:
        if isinstance(phone, dict) and phone.get("PhoneNumber"):
            parts = (
                phone.get("PhoneCountryCode"),
                phone.get("PhoneAreaCode"),
                phone.get("PhoneNumber"),
            )
            return " ".join(str(part) for part in parts if part)
    return ""


class _Entity(BaseModel):
    """Parses Xero's PascalCase JSON into snake_case fields; built by name in
    code and tests."""

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)


class XeroLine(_Entity):
    description: str = Field(default="", validation_alias=AliasPath("Description"))
    quantity: float | None = Field(default=None, validation_alias=AliasPath("Quantity"))
    unit_price: float | None = Field(
        default=None, validation_alias=AliasPath("UnitAmount")
    )
    amount: float = Field(
        default=0.0,
        description="Quantity times price, less any discount, before or with "
        "tax as the invoice's amounts are entered",
        validation_alias=AliasPath("LineAmount"),
    )
    tax_amount: float = Field(default=0.0, validation_alias=AliasPath("TaxAmount"))
    item_code: str | None = Field(default=None, validation_alias=AliasPath("ItemCode"))
    account_code: str | None = Field(
        default=None,
        description="The account the line is booked to, e.g. '200' for Sales",
        validation_alias=AliasPath("AccountCode"),
    )
    tax_type: str | None = Field(default=None, validation_alias=AliasPath("TaxType"))


class _Billable(_Entity):
    """A sales invoice (ACCREC) or a bill (ACCPAY): Xero keeps both as invoices."""

    id: str = Field(validation_alias=AliasPath("InvoiceID"))
    number: str = Field(default="", validation_alias=AliasPath("InvoiceNumber"))
    reference: str = Field(default="", validation_alias=AliasPath("Reference"))
    status: str = Field(
        default="",
        description="DRAFT, SUBMITTED (awaiting approval), AUTHORISED (approved "
        "and owed), PAID, VOIDED or DELETED",
        validation_alias=AliasPath("Status"),
    )
    date: XeroDate = Field(
        default=None,
        validation_alias=AliasChoices(AliasPath("DateString"), AliasPath("Date")),
    )
    due_date: XeroDate = Field(
        default=None,
        validation_alias=AliasChoices(AliasPath("DueDateString"), AliasPath("DueDate")),
    )
    contact_id: str = Field(
        default="", validation_alias=AliasPath("Contact", "ContactID")
    )
    contact_name: str = Field(default="", validation_alias=AliasPath("Contact", "Name"))
    subtotal: float = Field(default=0.0, validation_alias=AliasPath("SubTotal"))
    total_tax: float = Field(default=0.0, validation_alias=AliasPath("TotalTax"))
    total: float = Field(
        default=0.0,
        description="Total with tax, in the invoice's currency",
        validation_alias=AliasPath("Total"),
    )
    amount_due: float = Field(
        default=0.0,
        description="Amount still owed, in the invoice's currency; 0 when paid",
        validation_alias=AliasPath("AmountDue"),
    )
    amount_paid: float = Field(default=0.0, validation_alias=AliasPath("AmountPaid"))
    currency: str = Field(default="", validation_alias=AliasPath("CurrencyCode"))
    currency_rate: float = Field(
        default=1.0,
        description="Units of this currency per unit of the organisation's base "
        "currency; 1 for the base currency",
        validation_alias=AliasPath("CurrencyRate"),
    )
    lines: list[XeroLine] = Field(
        default_factory=list, validation_alias=AliasPath("LineItems")
    )
    type: str = Field(
        default="",
        description="ACCREC for a sales invoice, ACCPAY for a bill",
        validation_alias=AliasPath("Type"),
    )

    def due_in_base_currency(self) -> float:
        return in_base_currency(self.amount_due, self.currency_rate)


class XeroInvoice(_Billable):
    sent_to_contact: bool = Field(
        default=False,
        description="Whether Xero shows the invoice as sent",
        validation_alias=AliasPath("SentToContact"),
    )


class XeroBill(_Billable):
    pass


class XeroPayment(_Entity):
    id: str = Field(validation_alias=AliasPath("PaymentID"))
    date: XeroDate = Field(default=None, validation_alias=AliasPath("Date"))
    amount: float = Field(
        default=0.0,
        description="Amount paid, in the invoice's currency",
        validation_alias=AliasPath("Amount"),
    )
    currency: str = Field(
        default="",
        description="The invoice's currency, which the amount is in",
        validation_alias=AliasPath("Invoice", "CurrencyCode"),
    )
    currency_rate: float = Field(
        default=1.0,
        description="Units of the foreign currency per unit of the "
        "organisation's base currency: the invoice's currency, or for a "
        "base-currency invoice the currency of the bank account it was paid from",
        validation_alias=AliasPath("CurrencyRate"),
    )
    reference: str = Field(
        default="",
        description="The payment's reference, e.g. a check number",
        validation_alias=AliasPath("Reference"),
    )
    payment_type: str = Field(
        default="",
        description="ACCRECPAYMENT for money received, ACCPAYPAYMENT for money paid",
        validation_alias=AliasPath("PaymentType"),
    )
    status: str = Field(default="", validation_alias=AliasPath("Status"))
    invoice_id: str = Field(
        default="", validation_alias=AliasPath("Invoice", "InvoiceID")
    )
    invoice_number: str = Field(
        default="", validation_alias=AliasPath("Invoice", "InvoiceNumber")
    )
    contact_id: str = Field(
        default="", validation_alias=AliasPath("Invoice", "Contact", "ContactID")
    )
    contact_name: str = Field(
        default="", validation_alias=AliasPath("Invoice", "Contact", "Name")
    )
    account_code: str = Field(
        default="",
        description="The bank account the money went into or came out of",
        validation_alias=AliasPath("Account", "Code"),
    )
    is_reconciled: bool = Field(
        default=False, validation_alias=AliasPath("IsReconciled")
    )

    def in_base_currency(self, base_currency: str) -> float:
        """The amount in the organisation's base currency. A base-currency
        invoice's payment is already in it, whatever its rate: that rate is
        for the bank account the money moved through."""
        if self.currency and self.currency.upper() == base_currency.upper():
            return self.amount
        return in_base_currency(self.amount, self.currency_rate)


class XeroContact(_Entity):
    """A customer, a supplier or both: Xero keeps one list of contacts."""

    id: str = Field(validation_alias=AliasPath("ContactID"))
    name: str = Field(default="", validation_alias=AliasPath("Name"))
    first_name: str = Field(default="", validation_alias=AliasPath("FirstName"))
    last_name: str = Field(default="", validation_alias=AliasPath("LastName"))
    email: str = Field(default="", validation_alias=AliasPath("EmailAddress"))
    phone: Annotated[str, BeforeValidator(_first_phone)] = Field(
        default="", validation_alias=AliasPath("Phones")
    )
    account_number: str = Field(default="", validation_alias=AliasPath("AccountNumber"))
    status: str = Field(
        default="",
        description="ACTIVE or ARCHIVED",
        validation_alias=AliasPath("ContactStatus"),
    )
    is_customer: bool = Field(
        default=False,
        description="Whether it has any sales invoices",
        validation_alias=AliasPath("IsCustomer"),
    )
    is_supplier: bool = Field(
        default=False,
        description="Whether it has any bills",
        validation_alias=AliasPath("IsSupplier"),
    )
    default_currency: str = Field(
        default="",
        description="The currency its invoices are raised in, e.g. 'USD'",
        validation_alias=AliasPath("DefaultCurrency"),
    )
    owed_to_you: float = Field(
        default=0.0,
        description="Unpaid sales invoices, in the organisation's base currency",
        validation_alias=AliasPath("Balances", "AccountsReceivable", "Outstanding"),
    )
    you_owe: float = Field(
        default=0.0,
        description="Unpaid bills, in the organisation's base currency",
        validation_alias=AliasPath("Balances", "AccountsPayable", "Outstanding"),
    )


class XeroItem(_Entity):
    """A product or service, which an invoice or bill line can name by code."""

    id: str = Field(validation_alias=AliasPath("ItemID"))
    code: str = Field(validation_alias=AliasPath("Code"))
    name: str = Field(default="", validation_alias=AliasPath("Name"))
    description: str = Field(default="", validation_alias=AliasPath("Description"))
    sale_price: float | None = Field(
        default=None, validation_alias=AliasPath("SalesDetails", "UnitPrice")
    )
    sales_account_code: str = Field(
        default="", validation_alias=AliasPath("SalesDetails", "AccountCode")
    )
    purchase_price: float | None = Field(
        default=None, validation_alias=AliasPath("PurchaseDetails", "UnitPrice")
    )
    is_sold: bool = Field(default=False, validation_alias=AliasPath("IsSold"))
    is_purchased: bool = Field(default=False, validation_alias=AliasPath("IsPurchased"))
    quantity_on_hand: float | None = Field(
        default=None,
        description="Stock on hand, for an item Xero tracks as inventory",
        validation_alias=AliasPath("QuantityOnHand"),
    )


class XeroAccount(_Entity):
    """An account in the chart of accounts, which a line is booked to by code."""

    id: str = Field(validation_alias=AliasPath("AccountID"))
    code: str = Field(default="", validation_alias=AliasPath("Code"))
    name: str = Field(default="", validation_alias=AliasPath("Name"))
    type: str = Field(
        default="",
        description="REVENUE, SALES, EXPENSE, OVERHEADS, DIRECTCOSTS, BANK, ...",
        validation_alias=AliasPath("Type"),
    )
    account_class: str = Field(
        default="",
        description="REVENUE, EXPENSE, ASSET, LIABILITY or EQUITY",
        validation_alias=AliasPath("Class"),
    )
    status: str = Field(default="", validation_alias=AliasPath("Status"))
    tax_type: str = Field(
        default="",
        description="The tax rate lines booked here get unless they name another",
        validation_alias=AliasPath("TaxType"),
    )
    description: str = Field(default="", validation_alias=AliasPath("Description"))


class XeroTaxRate(_Entity):
    name: str = Field(validation_alias=AliasPath("Name"))
    tax_type: str = Field(
        description="What a line names to use this rate, e.g. 'OUTPUT2'",
        validation_alias=AliasPath("TaxType"),
    )
    rate: float = Field(
        default=0.0,
        description="Percent, e.g. 15.0",
        validation_alias=AliasPath("EffectiveRate"),
    )
    status: str = Field(default="", validation_alias=AliasPath("Status"))
    for_sales: bool = Field(
        default=False, validation_alias=AliasPath("CanApplyToRevenue")
    )
    for_purchases: bool = Field(
        default=False, validation_alias=AliasPath("CanApplyToExpenses")
    )


class XeroOrganisation(_Entity):
    name: str = Field(default="", validation_alias=AliasPath("Name"))
    base_currency: str = Field(
        default="",
        description="The currency the organisation reports in, e.g. 'GBP'",
        validation_alias=AliasPath("BaseCurrency"),
    )
    timezone: str = Field(default="", validation_alias=AliasPath("Timezone"))

    def date_at(self, moment: datetime) -> date:
        """The organisation's date then; the UTC one if its zone is unknown."""
        zone = _ZONES.get(re.sub(r"\W", "", self.timezone).upper(), "UTC")
        return moment.astimezone(ZoneInfo(zone)).date()


class XeroConnection(BaseModel):
    """One organisation (tenant) a Xero user connected to this platform's app."""

    id: str
    tenant_id: str = Field(validation_alias="tenantId")
    tenant_type: str = Field(default="", validation_alias="tenantType")
    tenant_name: str | None = Field(default=None, validation_alias="tenantName")


EntityModel = TypeVar("EntityModel", bound=_Entity)


def in_base_currency(amount: float, currency_rate: float) -> float:
    """An amount in the organisation's base currency. Xero's rate is units of
    the foreign currency per unit of the base one, so the amount is divided."""
    return amount / currency_rate if currency_rate > 0 else amount


def raise_for_xero_error(response: Response) -> None:
    if response.ok:
        return
    message = _error_message(response)
    # The reply itself rides on `body`, where a caller reads a structured error
    # code; only Xero's own validation text goes into the message.
    if response.status >= 500:
        raise HTTPServerError(message, response.status, body=response.content)
    raise XeroError(message, response.status, body=response.content)


class XeroClient:
    def __init__(self, credentials: OAuth2Credentials):
        try:
            tenant = _Tenant.model_validate(credentials.metadata)
        except ValidationError:
            raise XeroError(
                "This Xero connection does not say which organisation it is for. "
                "Connect Xero again.",
                NO_TENANT_STATUS,
            ) from None
        self._headers = {
            "Authorization": f"Bearer {credentials.access_token.get_secret_value()}",
            "Accept": "application/json",
            "xero-tenant-id": tenant.tenant_id,
        }
        self._requests = self.raw_requests()

    @staticmethod
    def raw_requests() -> Requests:
        # One send per call: _call decides what is sent again, by Xero's own
        # Retry-After.
        return Requests(raise_for_status=False, retry_max_attempts=1)

    async def list(
        self,
        model: type[EntityModel],
        collection: str,
        params: dict[str, str] | None = None,
    ) -> list[EntityModel]:
        data = await self._call("GET", f"/{collection}", params=params)
        rows: type[list[EntityModel]] = list[model]
        return TypeAdapter(rows).validate_python(_rows(data, collection))

    async def get_one(
        self, model: type[EntityModel], collection: str, record_id: str
    ) -> EntityModel:
        path = f"/{collection}/{xero_id(record_id)}"
        # Only invoice and bill lines carry unit prices to keep at four places.
        params = (
            {"unitdp": UNIT_DECIMAL_PLACES} if issubclass(model, _Billable) else None
        )
        data = await self._call("GET", path, params=params)
        rows = _rows(data, collection)
        if len(rows) != 1:
            raise XeroError(f"Xero found no record with id {record_id.strip()}.", 404)
        return model.model_validate(rows[0])

    async def organisation(self) -> XeroOrganisation:
        data = await self._call("GET", "/Organisation")
        rows = _rows(data, "Organisations")
        if len(rows) != 1:
            raise HTTPServerError("Xero's reply named no organisation.", 502)
        return XeroOrganisation.model_validate(rows[0])

    async def base_currency(self) -> str:
        return (await self.organisation()).base_currency

    async def today(self) -> date:
        """Today where the organisation is, which is what makes a bill late."""
        return (await self.organisation()).date_at(datetime.now(timezone.utc))

    async def create_invoice(self, invoice: dict[str, Any]) -> XeroInvoice:
        data = await self._call(
            "PUT",
            "/Invoices",
            params={"unitdp": UNIT_DECIMAL_PLACES},
            json={"Invoices": [invoice]},
            unsure_outcome=_MAY_BE_CREATED,
        )
        try:
            [row] = _rows(data, "Invoices")
            created = XeroInvoice.model_validate(row)
            xero_id(created.id)
            return created
        except ValueError:
            raise HTTPServerError(
                f"Xero's reply could not be read. {_MAY_BE_CREATED}", 502
            ) from None

    async def email_invoice(self, invoice_id: str) -> None:
        await self._call(
            "POST",
            f"/Invoices/{xero_id(invoice_id)}/Email",
            json={},
            unsure_outcome=(
                "Xero may have emailed this invoice. Check the invoice's history "
                "in Xero before sending it again."
            ),
        )

    async def _call(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: Any = None,
        unsure_outcome: str | None = None,
    ) -> Any:
        """One API call. A write passes `unsure_outcome`, the message for a
        failure that leaves unknown whether Xero acted on it."""
        headers = dict(self._headers)
        keyed = unsure_outcome is not None
        if keyed:
            # For six minutes Xero answers a repeat of this key with its first
            # reply instead of acting again, so a write whose reply was lost
            # can be sent again with it.
            headers["Idempotency-Key"] = _idempotency_key()
        try:
            response = await send(
                self._requests,
                method,
                f"{API_URL}{path}",
                keyed=keyed,
                headers=headers,
                params=params,
                json=json,
                # A redirect would send the organisation's data somewhere else.
                allow_redirects=False,
                timeout=REQUEST_TIMEOUT,
            )
        except _LOST_REPLY as e:
            if not keyed:
                raise
            raise HTTPServerError(f"Xero did not answer. {unsure_outcome}", 504) from e
        if keyed and response.status >= 500:
            # Xero keeps a keyed write's error as its answer to the key, so
            # whether the write went through can only be checked, not retried.
            raise HTTPServerError(
                f"Xero error {response.status}. {unsure_outcome}",
                response.status,
                body=response.content,
            )
        if 300 <= response.status < 400:
            raise HTTPServerError(
                "Xero answered with a redirect, which is not followed. "
                f"{unsure_outcome or 'Try again later.'}",
                502,
            )
        raise_for_xero_error(response)
        if response.status == 204 or not response.content:
            return None
        try:
            return response.json()
        except ValueError:
            if not keyed:
                raise
            raise HTTPServerError(
                f"Xero's reply could not be read. {unsure_outcome}", 502
            ) from None


async def send(
    transport: Requests, method: str, url: str, *, keyed: bool = False, **kwargs: Any
) -> Response:
    """Send, at most MAX_ATTEMPTS times in all. A 429 is sent again when the
    limit clears within a wait a run can sit out; Xero applies its limits
    before it acts, so this is safe for a write too. A read is sent again
    after a 5xx. A keyed write is sent again, with its key, after a lost
    reply, but not after a 5xx: Xero would only repeat the error it kept for
    the key. No keyed send starts after Xero may have forgotten the key, and a
    429 that ends the retries raises an earlier lost reply, since that send may
    have gone through."""
    started = monotonic()
    lost: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = await transport.request(method, url, **kwargs)
        except _LOST_REPLY as e:
            lost = e
            if not keyed or attempt == MAX_ATTEMPTS or _key_expires(started, attempt):
                raise
            await sleep(attempt)
            continue
        if response.status == 429:
            wait = _rate_limit_wait(response, attempt)
            if (
                attempt == MAX_ATTEMPTS
                or wait is None
                or wait > MAX_RETRY_AFTER_SECONDS
                or (keyed and _key_expires(started, wait))
            ):
                if lost is not None:
                    raise lost
                return response
            await sleep(wait)
        elif attempt == MAX_ATTEMPTS:
            return response
        elif response.status in _RETRIED_STATUSES and not keyed:
            await sleep(attempt)
        else:
            return response
    raise AssertionError("unreachable")


def _key_expires(started: float, wait: int) -> bool:
    return monotonic() - started + wait > KEY_LIFETIME_SECONDS


def _rate_limit_wait(response: Response, attempt: int) -> int | None:
    wait = retry_after(response)
    if wait is None and _rate_limit_problem(response) in _BRIEF_LIMITS:
        return attempt
    return wait


def _rate_limit_problem(response: Response) -> str:
    return str((response.headers or {}).get("X-Rate-Limit-Problem", "")).lower()


def retry_after(response: Response) -> int | None:
    value = str((response.headers or {}).get("Retry-After", "")).strip()
    return int(value) if value.isascii() and value.isdigit() else None


async def list_connections(
    access_token: str, auth_event_id: str | None
) -> list[XeroConnection]:
    """The organisations a Xero sign-in reaches; with an auth event id, only
    those connected by that sign-in."""
    # Once, at sign-in: a failing Xero must not hold up the sign-in's callback.
    response = await XeroClient.raw_requests().request(
        "GET",
        CONNECTIONS_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
        },
        params={"authEventId": auth_event_id} if auth_event_id else None,
        allow_redirects=False,
        timeout=REQUEST_TIMEOUT,
    )
    raise_for_xero_error(response)
    return TypeAdapter(list[XeroConnection]).validate_python(response.json())


async def delete_connection(access_token: str, connection_id: str) -> bool:
    response = await XeroClient.raw_requests().request(
        "DELETE",
        f"{CONNECTIONS_URL}/{xero_id(connection_id, 'A Xero connection id')}",
        headers={"Authorization": f"Bearer {access_token}"},
        allow_redirects=False,
        timeout=REQUEST_TIMEOUT,
    )
    return response.ok


def _idempotency_key() -> str:
    # Four UUIDs, as Xero suggests: 128 characters, its limit.
    return "".join(uuid.uuid4().hex for _ in range(4))


def _rows(data: Any, collection: str) -> list[Any]:
    # Xero answers a read of one record with a list of one.
    rows = data.get(collection) if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else []


def _error_message(response: Response) -> str:
    status = response.status
    if status == 401:
        return (
            "Xero signed this connection out, or the organisation disconnected "
            "this app. Connect Xero again."
        )
    if status == 403:
        return (
            "Xero refused this request. The signed-in user may not have access to "
            "this part of the organisation's books, or the connection may not "
            "allow it; connecting Xero again grants what the blocks need."
        )
    if status == 404:
        return "Xero found no such record in this organisation."
    if status == 429:
        return _rate_limit_message(response)
    if status == 503:
        return (
            "Xero is unavailable, or this organisation is offline for a moment. "
            "Try again in a few minutes."
        )
    detail = _detail(response.content)
    return f"Xero error {status}: {detail}" if detail else f"Xero error {status}"


def _rate_limit_message(response: Response) -> str:
    problem = _rate_limit_problem(response)
    if problem == "invoice-email":
        return (
            "This organisation has sent as many invoice emails today as Xero "
            "allows (1,000 a day on a paid subscription, 20 on a trial, none for "
            "the demo company). Try again tomorrow."
        )
    if problem.startswith("day"):
        wait = retry_after(response)
        hours = f" in about {max(1, round(wait / 3600))} hours" if wait else " tomorrow"
        return (
            "This organisation has used its daily allowance of Xero API calls for "
            f"this app. Try again{hours}."
        )
    if problem in _BRIEF_LIMITS:
        return (
            "Xero is handling too many requests from this app right now. Try "
            "again in a moment, with fewer Xero blocks running at once."
        )
    return (
        "Xero is limiting requests to this organisation. Wait a minute, then try "
        "again."
    )


def _detail(body: bytes) -> str:
    """Xero's own validation messages, or else its own top-level Message; any
    other body is left out, since it is text nobody vetted for what it could
    echo."""
    try:
        reply = _ApiException.model_validate_json(body)
    except ValidationError:
        return ""
    messages = [
        error.message
        for element in reply.elements
        for error in element.validation_errors
        if error.message
    ] or ([reply.message] if reply.message else [])
    return "; ".join(dict.fromkeys(messages))[:300]


class _Tenant(BaseModel):
    tenant_id: Annotated[str, AfterValidator(xero_id)]


class _ValidationErrorMessage(BaseModel):
    message: str = Field(default="", validation_alias="Message")


class _Element(BaseModel):
    validation_errors: list[_ValidationErrorMessage] = Field(
        default_factory=list, validation_alias="ValidationErrors"
    )


class _ApiException(BaseModel):
    message: str = Field(default="", validation_alias="Message")
    elements: list[_Element] = Field(default_factory=list, validation_alias="Elements")
