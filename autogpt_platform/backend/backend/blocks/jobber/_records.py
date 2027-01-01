"""What the Jobber blocks output, and the GraphQL selections they are read from.

Field names follow Jobber's GraphQL schema, which its GraphiQL explorer in the
Developer Center documents.
"""

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field, ValidationError, model_validator

from backend.util.request import HTTPServerError

from ._api import CHECK_BEFORE_RETRY

CLIENT_FIELDS = (
    "id name companyName isLead isArchived balance jobberWebUri "
    "emails { address primary } phones { number primary }"
)
ADDRESS_FIELDS = "address { street1 street2 city province postalCode country }"
PROPERTY_FIELDS = f"id jobberWebUri {ADDRESS_FIELDS}"
JOB_FIELDS = "id jobNumber title jobStatus startAt endAt completedAt total jobberWebUri"
INVOICE_FIELDS = (
    "id invoiceNumber subject invoiceStatus issuedDate dueDate jobberWebUri "
    "amounts { total invoiceBalance }"
)
REQUEST_FIELDS = "id title requestStatus jobberWebUri"
PAGE_INFO = "pageInfo { hasNextPage endCursor }"


class JobberClient(BaseModel):
    id: str = Field(description="Client ID, which the other Jobber blocks take")
    name: str = Field(description="The client's name, or the company's")
    company_name: str = ""
    email: str = Field(default="", description="Primary email, if any")
    phone: str = Field(default="", description="Primary phone number, if any")
    is_lead: bool = Field(
        default=False, description="A lead: no quote, job or invoice yet"
    )
    is_archived: bool = False
    balance: float = Field(
        default=0.0, description="What the client owes, in the account's currency"
    )
    url: str = Field(default="", description="The client's page in Jobber")

    @model_validator(mode="before")
    @classmethod
    def _from_jobber(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "jobberWebUri" not in data:
            return data
        return {
            "id": data.get("id"),
            "name": data.get("name") or "",
            "company_name": data.get("companyName") or "",
            "email": _primary(data.get("emails"), "address"),
            "phone": _primary(data.get("phones"), "number"),
            "is_lead": data.get("isLead") or False,
            "is_archived": data.get("isArchived") or False,
            "balance": data.get("balance") or 0.0,
            "url": data.get("jobberWebUri"),
        }


class JobberProperty(BaseModel):
    id: str = Field(description="Property ID, which Create Jobber Request takes")
    address: str = Field(description="The service address on one line")
    street1: str = ""
    street2: str = ""
    city: str = ""
    province: str = Field(default="", description="State or province")
    postal_code: str = ""
    country: str = ""
    url: str = Field(default="", description="The property's page in Jobber")

    @model_validator(mode="before")
    @classmethod
    def _from_jobber(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "jobberWebUri" not in data:
            return data
        parts = {
            key: (data.get("address") or {}).get(wire) or ""
            for key, wire in (
                ("street1", "street1"),
                ("street2", "street2"),
                ("city", "city"),
                ("province", "province"),
                ("postal_code", "postalCode"),
                ("country", "country"),
            )
        }
        return {
            "id": data.get("id"),
            "address": one_line(**parts),
            "url": data.get("jobberWebUri"),
            **parts,
        }

    def same_place(
        self, street1: str, street2: str, postal_code: str, city: str
    ) -> bool | None:
        """Whether this is the address given, by street, unit and postal code
        (or city, when either has no postal code), ignoring case and spacing.
        None when the street and unit match but there is no postal code or city
        on both sides to tell by.

        A unit on only one side is a different place: a second property is easy
        to spot, while a crew sent to the wrong unit is not."""
        if _norm(self.street1) != _norm(street1):
            return False
        if _norm(self.street2) != _norm(street2):
            return False
        if self.postal_code and postal_code:
            return _norm(self.postal_code) == _norm(postal_code)
        if self.city and city:
            return _norm(self.city) == _norm(city)
        return None


class JobberJob(BaseModel):
    id: str
    job_number: int = Field(description="The job's number in Jobber, e.g. 42")
    title: str = ""
    status: str = Field(
        description="e.g. active, upcoming, today, late, requires_invoicing, archived"
    )
    start_at: str | None = None
    end_at: str | None = None
    completed_at: str | None = None
    total: float = Field(default=0.0, description="The job's total price")
    url: str = Field(default="", description="The job's page in Jobber")

    @model_validator(mode="before")
    @classmethod
    def _from_jobber(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "jobberWebUri" not in data:
            return data
        return {
            "id": data.get("id"),
            "job_number": data.get("jobNumber"),
            "title": data.get("title") or "",
            "status": data.get("jobStatus"),
            "start_at": data.get("startAt"),
            "end_at": data.get("endAt"),
            "completed_at": data.get("completedAt"),
            "total": data.get("total") or 0.0,
            "url": data.get("jobberWebUri"),
        }


class JobberInvoice(BaseModel):
    id: str
    invoice_number: str = Field(description="The invoice's number in Jobber")
    subject: str = ""
    status: str = Field(
        description="e.g. draft, awaiting_payment, sent_not_due, past_due, paid"
    )
    issued_date: str | None = None
    due_date: str | None = None
    total: float = 0.0
    balance: float = Field(default=0.0, description="What is still owed on it")
    url: str = Field(default="", description="The invoice's page in Jobber")

    @model_validator(mode="before")
    @classmethod
    def _from_jobber(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "jobberWebUri" not in data:
            return data
        amounts = data.get("amounts") or {}
        return {
            "id": data.get("id"),
            "invoice_number": data.get("invoiceNumber"),
            "subject": data.get("subject") or "",
            "status": data.get("invoiceStatus"),
            "issued_date": data.get("issuedDate"),
            "due_date": data.get("dueDate"),
            "total": amounts.get("total") or 0.0,
            "balance": amounts.get("invoiceBalance") or 0.0,
            "url": data.get("jobberWebUri"),
        }


class JobberRequest(BaseModel):
    id: str
    title: str = ""
    status: str = Field(description="e.g. new, upcoming, converted, archived")
    url: str = Field(default="", description="The request's page in Jobber")

    @model_validator(mode="before")
    @classmethod
    def _from_jobber(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "jobberWebUri" not in data:
            return data
        return {
            "id": data.get("id"),
            "title": data.get("title") or "",
            "status": data.get("requestStatus"),
            "url": data.get("jobberWebUri"),
        }


Record = TypeVar("Record", bound=BaseModel)


class _PageInfo(BaseModel):
    has_next_page: bool = Field(alias="hasNextPage")
    end_cursor: str | None = Field(default=None, alias="endCursor")


class Page(BaseModel, Generic[Record]):
    nodes: list[Record]
    page_info: _PageInfo = Field(alias="pageInfo")

    @property
    def next_cursor(self) -> str:
        """The cursor for the next page; empty on the last one."""
        return (self.page_info.end_cursor or "") if self.page_info.has_next_page else ""


def last_page(nodes: list[Record]) -> Page[Record]:
    """A result with no further pages."""
    return Page[Any].model_validate(
        {"nodes": nodes, "pageInfo": {"hasNextPage": False}}
    )


def parse(model: type[Record], data: Any, *, write: bool = False) -> Record:
    """Reads a record from a reply; `write` for one a mutation returned, which
    may exist even though its reply is incomplete."""
    try:
        return model.model_validate(data)
    except ValidationError:
        advice = CHECK_BEFORE_RETRY if write else "Try again shortly."
        raise HTTPServerError(
            f"Jobber sent an incomplete reply. {advice}", 502
        ) from None


def one_line(
    street1: str = "",
    street2: str = "",
    city: str = "",
    province: str = "",
    postal_code: str = "",
    country: str = "",
) -> str:
    region = " ".join(part for part in (province, postal_code) if part)
    return ", ".join(part for part in (street1, street2, city, region, country) if part)


def _primary(entries: Any, key: str) -> str:
    if not isinstance(entries, list) or not entries:
        return ""
    chosen = next((e for e in entries if e.get("primary")), entries[0])
    return chosen.get(key) or ""


def _norm(text: str) -> str:
    return " ".join(text.lower().replace(".", "").replace(",", "").split())
